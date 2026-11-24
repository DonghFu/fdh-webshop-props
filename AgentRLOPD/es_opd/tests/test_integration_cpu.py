"""Exercise the actual actor method bodies with a tiny CPU LM.

CUDA/FlashAttention/Ray wrappers are replaced, NOT the modified method bodies.
This verifies alignment and optimization, but is not a distributed GPU test.
"""

import ast
import typing
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from einops import rearrange
from omegaconf import OmegaConf
from tensordict import TensorDict

from es_opd.actor import distribution_from_logits
from es_opd.core import project_topk_tail
from es_opd.teacher import privileged_texts

ROOT = Path(__file__).resolve().parents[2]


def body(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(ROOT / path), "exec"), namespace)
    return namespace[name]


class Proto:
    def __init__(self, batch, non_tensor_batch=None, meta_info=None):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch or {}
        self.meta_info = meta_info or {"temperature": 1., "multi_turn": True, "es_opd_coef": .1}

    def __len__(self):
        return self.batch.batch_size[0]

    def select(self, batch_keys):
        return Proto(self.batch.select(*batch_keys), self.non_tensor_batch, self.meta_info)

    def select_idxs(self, ids):
        return Proto(self.batch[ids], {k: v[ids] for k, v in self.non_tensor_batch.items()}, self.meta_info)

    @staticmethod
    def concat(items):
        return Proto(torch.cat([x.batch for x in items]),
                     {k: np.concatenate([x.non_tensor_batch[k] for x in items]) for k in items[0].non_tensor_batch}, items[0].meta_info)


def unpad(x, mask):
    indices = mask.reshape(-1).nonzero().flatten()
    return x.reshape(-1, x.shape[-1])[indices], indices, None, None


def pad(hidden_states, indices, batch, seqlen):
    result = hidden_states.new_zeros(batch * seqlen, hidden_states.shape[-1])
    result[indices] = hidden_states
    return result.reshape(batch, seqlen, -1)


def logprobs(logits, labels, inplace_backward=True):
    return logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)


def entropy(logits):
    lp = logits.log_softmax(-1)
    return -(lp.exp() * lp).sum(-1)


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(17, 17)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.emb(input_ids))


def actor(micro=1, remove_padding=False):
    def pg(**kwargs):
        loss = -(kwargs["advantages"] * kwargs["log_prob"] * kwargs["response_mask"]).sum() / kwargs["response_mask"].sum().clamp_min(1)
        return loss, loss.detach() * 0, loss.detach() * 0, loss.detach() * 0

    def append(metrics, values):
        for key, val in values.items():
            metrics.setdefault(key, []).append(val)

    ns = dict(torch=torch, Tuple=typing.Tuple, DataProto=Proto, rearrange=rearrange,
              unpad_input=unpad, pad_input=pad, index_first_axis=lambda x, i: x[i],
              logprobs_from_logits=logprobs, verl_F=SimpleNamespace(entropy_from_logits=entropy),
              get_torch_device=lambda: SimpleNamespace(current_device=lambda: "cpu"),
              compute_policy_loss=pg, append_to_dict=append)
    forward = body("verl/workers/actor/dp_actor.py", "_forward_micro_batch", ns)
    update = body("verl/workers/actor/dp_actor.py", "update_policy", ns)

    class Actor:
        _forward_micro_batch = forward
        update_policy = update

        def _optimizer_step(self):
            self.steps += 1
            norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), 1000)
            self.actor_optimizer.step()
            return norm

    obj = Actor()
    torch.manual_seed(42)
    obj.actor_module = TinyLM()
    obj.actor_optimizer = torch.optim.SGD(obj.actor_module.parameters(), lr=.01)
    obj.steps = 0
    obj.device_name = "cpu"
    obj.use_remove_padding = remove_padding
    obj.use_fused_kernels = obj.use_ulysses_sp = False
    obj.compute_entropy_from_logits = entropy
    obj.config = OmegaConf.create(dict(use_es_opd_loss=True, es_opd={"topk": 3}, use_kl_loss=False,
        ppo_mini_batch_size=4, ppo_micro_batch_size_per_gpu=micro, use_dynamic_bsz=False,
        ppo_epochs=1, clip_ratio=.2, clip_ratio_low=None, clip_ratio_high=None, entropy_coeff=0.,
        policy_loss={"loss_mode": "vanilla"}, loss_agg_mode="token-mean", pg_loss_coef=0.))
    return obj


def batch():
    inputs = torch.tensor([[0, 0, 1, 2, 3, 4, 0], [0, 5, 6, 7, 8, 9, 10],
                           [0, 0, 0, 11, 12, 0, 0], [0, 0, 1, 2, 3, 4, 0]])
    mask = (inputs != 0).long()
    result = TensorDict({"input_ids": inputs, "responses": inputs[:, -3:], "attention_mask": mask,
                         "position_ids": (mask.cumsum(-1) - 1).clamp_min(0), "loss_mask": mask.clone()}, batch_size=[4])
    result["loss_mask"][-1] = 0  # copied row, fully ignored
    return result


def training_batch():
    b = batch()
    b["es_support"] = torch.tensor([1, 2, 3]).expand(4, 3, 3).clone()
    b["es_teacher_logp"] = torch.tensor([.6, .1, .1, .2]).log().expand(4, 3, 4).clone()
    b["es_alpha"] = torch.full((4, 3), .3)
    b["es_weights"] = b["loss_mask"][:, -3:].float() * .7
    b["es_weights"][1, 1] = 0
    b["es_zone"] = torch.where(b["es_weights"] > 0, 3, 4).to(torch.int8)
    b["old_log_probs"] = torch.zeros(4, 3)
    b["advantages"] = torch.ones(4, 3)
    return Proto(b)


def test_actual_actor_padded_and_unpadded_predictor_alignment():
    b = batch()
    a, ar = actor(), actor(remove_padding=True)
    ep, lp, dp = a._forward_micro_batch(b, .7, True, {"topk": 3})
    er, lr, dr = ar._forward_micro_batch(b, .7, True, {"topk": 3})
    valid = b["attention_mask"][:, -3:].bool()
    torch.testing.assert_close(lp[valid], lr[valid])
    torch.testing.assert_close(ep[valid], er[valid])
    torch.testing.assert_close(dp["es_logp"][valid], dr["es_logp"][valid])
    expected = a.actor_module.emb(b["input_ids"][:, -4:-1]) / .7
    torch.testing.assert_close(lp[valid], logprobs(expected, b["responses"])[valid])
    torch.testing.assert_close(dp["es_logp"][valid], project_topk_tail(expected[valid], dp["es_support"][valid]))


def test_actual_update_microbatch_invariant_and_one_optimizer_step():
    a, b = actor(micro=1), actor(micro=4)
    a.update_policy(training_batch())
    b.update_policy(training_batch())
    assert a.steps == b.steps == 1
    torch.testing.assert_close(a.actor_module.emb.weight, b.actor_module.emb.weight, atol=1e-7, rtol=1e-6)
    initial = actor().actor_module.emb.weight
    assert (a.actor_module.emb.weight - initial).abs().sum() > 0


def test_zero_auxiliary_matches_grpo_and_joint_step_is_not_second_step():
    a, b = actor(), actor()
    a.config.pg_loss_coef = b.config.pg_loss_coef = 1.
    b.config.use_es_opd_loss = False
    data = training_batch()
    data.meta_info["es_opd_coef"] = 0.
    a.update_policy(data)
    b.update_policy(training_batch())
    torch.testing.assert_close(a.actor_module.emb.weight, b.actor_module.emb.weight)
    assert a.steps == b.steps == 1


def test_all_skipped_projection_has_exact_zero_gradient():
    data = training_batch().batch
    data["es_weights"].zero_()
    logits = torch.randn(4, 3, 17, requires_grad=True)
    result = distribution_from_logits(logits, data, 3)
    result["es_logp"].sum().backward()
    assert logits.grad.abs().sum() == 0


def _distributed_worker(rank, init_path, output_path, v2=False):
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method="file://" + init_path, rank=rank, world_size=2)
    try:
        a = actor(micro=1)
        full = training_batch()
        if v2:
            configure_v2_actor(a)
            full = v2_batch(a)
        a.actor_module = DistributedDataParallel(a.actor_module)
        # Rank 1 has a short response and a fully masked copied row.
        shard = Proto(full.batch[rank * 2:(rank + 1) * 2], meta_info=full.meta_info)
        a.update_policy(shard)
        if rank == 0:
            torch.save(a.actor_module.module.emb.weight.detach(), output_path)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable")
def test_two_process_dp_auxiliary_matches_full_batch(tmp_path):
    import torch.multiprocessing as mp

    output = tmp_path / "weights.pt"
    mp.spawn(_distributed_worker, args=(str(tmp_path / "gloo_init"), str(output)), nprocs=2, join=True)
    single = actor(micro=1)
    single.update_policy(training_batch())
    torch.testing.assert_close(torch.load(output, weights_only=True), single.actor_module.emb.weight.detach(), atol=1e-7, rtol=1e-6)


def configure_v2_actor(a):
    ns = a.update_policy.__func__.__globals__
    ns["verl_F"].masked_mean = lambda values, mask: (values * mask).sum() / (mask.sum() + 1e-8)
    ns["agg_loss"] = body("verl/trainer/ppo/core_algos.py", "agg_loss", ns)
    ns["compute_policy_loss"] = body("verl/trainer/ppo/core_algos.py", "compute_policy_loss", ns)
    ns["kl_penalty"] = body("verl/trainer/ppo/core_algos.py", "kl_penalty", ns)
    a.config.pg_loss_coef = 1.
    a.config.use_kl_loss = True
    a.config.kl_loss_coef = .01
    a.config.kl_loss_type = "low_var_kl"
    a.config.es_opd.policy_global_token_mean = True
    a.config.es_opd.aux_normalization = "weight_sum"


def v2_batch(a):
    data = training_batch()
    with torch.no_grad():
        _, lp = a._forward_micro_batch(data.batch, 1.)
    data.batch["old_log_probs"] = lp.detach()
    data.batch["ref_log_prob"] = lp.detach() + .2
    data.batch["advantages"] = torch.tensor([[1., -.5, 0.], [-.3, 2., .4], [3., 0., 0.], [0., 0., 0.]])
    return data


@pytest.mark.parametrize("micro", [1, 2, 4])
@pytest.mark.parametrize("es_enabled", [False, True])
@pytest.mark.parametrize("divergence", ["ab", "fkl"])
def test_real_clipped_pg_ref_and_aux_invariant_to_microbatch(micro, es_enabled, divergence):
    a, b = actor(micro=micro), actor(micro=4)
    configure_v2_actor(a)
    configure_v2_actor(b)
    a.config.es_opd.divergence = b.config.es_opd.divergence = divergence
    a.config.use_es_opd_loss = b.config.use_es_opd_loss = es_enabled
    a.update_policy(v2_batch(a))
    b.update_policy(v2_batch(b))
    torch.testing.assert_close(a.actor_module.emb.weight, b.actor_module.emb.weight, atol=1e-7, rtol=1e-6)
    assert (a.actor_module.emb.weight - actor().actor_module.emb.weight).abs().sum() > 0


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="CPU Gloo unavailable")
def test_v2_real_pg_ref_and_weight_normalized_aux_two_process(tmp_path):
    import torch.multiprocessing as mp

    output = tmp_path / "v2_weights.pt"
    mp.spawn(_distributed_worker, args=(str(tmp_path / "v2_gloo"), str(output), True), nprocs=2, join=True)
    a = actor(micro=4)
    configure_v2_actor(a)
    a.update_policy(v2_batch(a))
    torch.testing.assert_close(torch.load(output, weights_only=True), a.actor_module.emb.weight.detach(), atol=1e-7, rtol=1e-6)


def test_peer_selection_survives_reordering_and_never_crosses_groups():
    b = batch()
    meta = {"uid": np.array(["a", "a", "a", "b"]), "traj_uid": np.array(["later", "first", "fail", "other"]),
            "turn_step": np.array([0, 0, 0, 0]), "es_original_row": np.array([1, 0, 2, 3]),
            "es_episode_success": np.array([True, True, False, False]), "es_padding": np.zeros(4, dtype=bool)}
    tok = SimpleNamespace(decode=lambda ids, **kwargs: ",".join(map(str, ids.tolist())))
    texts, _ = privileged_texts(Proto(b, meta), tok, None, "peer")
    assert "8,9,10" in texts[2]  # first original successful trajectory, not row zero
    assert "Successful peer" not in texts[3]
    order = np.array([3, 2, 0, 1])
    shuffled, _ = privileged_texts(Proto(b[order], {k: v[order] for k, v in meta.items()}), tok, None, "peer")
    assert shuffled == [texts[i] for i in order]


def test_padding_copies_do_not_change_grpo_group_statistics():
    from es_opd.core import EntropySchedule
    ns = dict(torch=torch, np=np, defaultdict=defaultdict, DataProto=Proto)
    adjust = body("agent_system/multi_turn_rollout/utils.py", "adjust_batch", ns)
    grpo = body("verl/trainer/ppo/core_algos.py", "compute_grpo_outcome_advantage", ns)
    ns.update(adjust_batch=adjust, compute_response_mask=lambda b: b.batch["attention_mask"][:, -3:],
              compute_grpo_outcome_advantage=grpo, EntropySchedule=EntropySchedule)
    prepare = body("es_opd/trainer.py", "_prepare_rollout_batch", ns)
    repair = body("es_opd/trainer.py", "_after_advantages", ns)
    config = OmegaConf.create({"trainer": {"n_gpus_per_node": 8, "nnodes": 1},
                              "algorithm": {"use_kl_in_reward": False}, "actor_rollout_ref": {
        "rollout": {"log_prob_micro_batch_size_per_gpu": 1},
        "actor": {"use_kl_loss": False, "ppo_micro_batch_size_per_gpu": 1}}})
    owner = SimpleNamespace(config=config)
    b = batch()[:2].clone()
    rewards = torch.tensor([[0., 0., 0.], [0., 0., 1.]])
    b["token_level_rewards"] = rewards
    b["advantages"] = b["returns"] = torch.zeros(2, 3)
    proto = Proto(b, {"uid": np.array(["a", "a"]), "traj_uid": np.array(["t0", "t1"])})
    expected, _ = grpo(rewards, b["loss_mask"][:, -3:], proto.non_tensor_batch["uid"], proto.non_tensor_batch["traj_uid"])
    padded = prepare(owner, proto, {})
    assert len(padded) == 8  # 6 copies from just 2 rows; replacement sampling required
    repaired = repair(owner, padded, {})
    torch.testing.assert_close(repaired.batch["advantages"][:2], expected)
    assert repaired.batch["advantages"][2:].abs().sum() == 0
    assert repaired.batch["loss_mask"][2:, -3:].sum() == 0


@pytest.mark.parametrize("environment", ["alfworld", "search", "webshop"])
@pytest.mark.parametrize("preset", ["full", "grpo", "sdar", "sdar_matched", "no_intensity", "no_divergence_axis", "no_gap_gate", "fixed_alpha", "teacher_alpha", "fixed_schedule", "uniform", "soft_or", "fkl", "rkl", "jsd", "turn"])
def test_hydra_launch_presets(preset, environment):
    from hydra import compose, initialize_config_dir

    from es_opd.launch import make_overrides
    from es_opd.validation import validate_config
    args = SimpleNamespace(env=environment, smoke=True, preset=preset, model="/models/Qwen3-1.7B", name="unit", seed=0, resume=False)
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="es_opd", overrides=make_overrides(args, []))
    validate_config(config)
    assert config.trainer.n_gpus_per_node == 8
    assert not config.data.apply_chat_template_kwargs.enable_thinking


def test_privileged_batch_preserves_response_ids_and_hint_after_truncation(monkeypatch):
    import sys
    from types import ModuleType

    from es_opd.teacher import build_privileged_batch

    fake = ModuleType("verl")
    fake.DataProto = SimpleNamespace(from_dict=lambda tensors: Proto(TensorDict(tensors, batch_size=[4])))
    fake_model = ModuleType("verl.utils.model")
    fake_model.compute_position_id_with_mask = lambda mask: (mask.cumsum(-1) - 1).clamp_min(0)
    monkeypatch.setitem(sys.modules, "verl", fake)
    monkeypatch.setitem(sys.modules, "verl.utils.model", fake_model)
    tokenizer = SimpleNamespace(pad_token_id=0, encode=lambda text, **kwargs: [14] * 100)
    original = Proto(batch())
    augmented = build_privileged_batch(original, tokenizer, ["skill"] * 4, 32, 12)
    torch.testing.assert_close(augmented.batch["responses"], original.batch["responses"])
    torch.testing.assert_close(augmented.batch["input_ids"][:, -3:], original.batch["responses"])
    torch.testing.assert_close(augmented.batch["attention_mask"][:, -3:], original.batch["attention_mask"][:, -3:])
    for i in range(4):
        prompt = augmented.batch["input_ids"][i, :-3]
        prompt = prompt[augmented.batch["attention_mask"][i, :-3].bool()]
        assert (prompt[:12] == 14).all()
        original_prompt = original.batch["input_ids"][i, :-3]
        original_prompt = original_prompt[original.batch["attention_mask"][i, :-3].bool()]
        torch.testing.assert_close(prompt[12:], original_prompt)
