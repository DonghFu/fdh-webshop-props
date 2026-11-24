"""Scientific-contract, actual CPU-forward, route timing and portable-report checks."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict

from es_opd.actor import compute_distribution
from es_opd.causal import checkpoint_inventory, digest, normalized_es
from es_opd.core import EntropySchedule, build_routes, divergences
from es_opd.state_audit import StateAudit
from es_opd.state_pilot import ARMS, allow_state_restore, state_config, validate_state_arm, validate_state_source
from es_opd.state_router import episode_labels, fit_scales, state_routes
from es_opd.tests.test_integration_cpu import ROOT, Proto, actor, batch, body, configure_v2_actor, v2_batch
from es_opd.validation import validate_config


def original():
    text = json.loads((ROOT / "analysis/esopd_cases_export.json").read_text())["runs"]["esopd_alfworld_4b_route_s0"]["configs"]["es_opd_resolved.yaml"]
    return OmegaConf.to_container(OmegaConf.create(text), resolve=True)


def source(tmp_path):
    path = tmp_path / "old/global_step_50"
    (path / "actor").mkdir(parents=True)
    (path.parent / "latest_checkpointed_iteration.txt").write_text("150")
    saved = original()
    state = dict(config=saved["algorithm"]["es_opd"], schedule=dict(step=50, ema=.5, coefficient=.001))
    (path / "es_opd_state.json").write_text(json.dumps(state))
    (path / "data.pt").write_bytes(b"fixture-only")
    for kind in ("model", "optim", "extra_state"):
        for rank in range(8):
            (path / "actor" / f"{kind}_world_size_8_rank_{rank}.pt").write_bytes(b"fixture-only")
    OmegaConf.save(OmegaConf.create(saved), path.parent / "es_opd_resolved.yaml")
    return path, saved, state


def metadata(n):
    return dict(es_episode_success=np.array([False, True] * (n//2)),
                uid=np.array(["task"]*n), traj_uid=np.array([f"episode{i}" for i in range(n)]),
                es_original_row=np.arange(n), es_padding=np.zeros(n, dtype=bool))


@pytest.mark.parametrize("thinking", [False, True])
def test_all_arms_inherit_actual_4b_config_no_guessed_parameters(tmp_path, thinking):
    path, saved, state = source(tmp_path)
    saved["data"]["apply_chat_template_kwargs"]["enable_thinking"] = thinking
    validate_state_source(saved, state)
    for arm in ARMS:
        cfg = state_config(saved, path, tmp_path/arm, arm, 80, tmp_path/"shared")
        validate_state_arm(cfg, saved)
        validate_config(OmegaConf.create(cfg))
        for key in ("data", "env", "critic", "reward_model", "custom_reward_function"):
            assert cfg[key] == saved[key]
        for key in ("model", "rollout", "ref"):
            assert cfg["actor_rollout_ref"][key] == saved["actor_rollout_ref"][key]
        actual_actor = copy.deepcopy(cfg["actor_rollout_ref"]["actor"])
        actual_actor["checkpoint"].pop("serial_rank_saves")
        assert actual_actor == saved["actor_rollout_ref"]["actor"]
        assert cfg["trainer"]["total_training_steps"] == 150
        assert cfg["trainer"]["test_freq"] == saved["trainer"]["test_freq"] == 10
        assert cfg["trainer"]["save_freq"] == saved["trainer"]["save_freq"] == 10
        target = cfg["algorithm"]["es_opd"]
        assert allow_state_restore(state["config"], target, "resume_path", str(path))
        assert not allow_state_restore(state["config"], target, "auto", str(path))
        broken = copy.deepcopy(cfg)
        broken["actor_rollout_ref"]["rollout"]["temperature"] = .7
        with pytest.raises(ValueError, match="differs beyond"):
            validate_state_arm(broken, saved)
        target["coef"] = .01
        assert not allow_state_restore(state["config"], target, "resume_path", str(path))
        out = tmp_path/arm
        out.mkdir()
        OmegaConf.save(OmegaConf.create(cfg), out/"es_opd_resolved.yaml")
        with initialize_config_dir(config_dir=str(out), version_base=None):
            composed = compose(config_name="es_opd_resolved")
        assert OmegaConf.to_container(composed, resolve=True) == cfg


@pytest.mark.parametrize("field,value", [("successful_episodes_only", True), ("use_gap_gate", True),
                                         ("divergence", "ab"), ("routing_divergence", "jsd")])
def test_reject_incompatible_source(tmp_path, field, value):
    _, saved, state = source(tmp_path)
    saved["algorithm"]["es_opd"][field] = value
    state["config"][field] = value
    with pytest.raises(ValueError):
        validate_state_source(saved, state)


def fake_verl(monkeypatch):
    fake = ModuleType("verl")
    fake.DataProto = SimpleNamespace(from_dict=lambda tensors, meta_info=None, non_tensors=None:
        Proto(TensorDict(tensors, batch_size=[next(iter(tensors.values())).shape[0]]), non_tensors, meta_info))
    monkeypatch.setitem(sys.modules, "verl", fake)
    model = ModuleType("verl.utils.model")
    model.compute_position_id_with_mask = lambda m: (m.cumsum(-1)-1).clamp_min(0)
    monkeypatch.setitem(sys.modules, "verl.utils.model", model)
    return fake


@pytest.mark.parametrize("remove_padding", [False, True])
def test_exact_compatibility_uses_independent_student_k_and_preserves_loss(monkeypatch, remove_padding):
    fake_verl(monkeypatch)
    a, b = actor(remove_padding=remove_padding), batch()
    teacher_actor = actor(remove_padding=remove_padding)
    # Make q's top-K IDs deliberately different from p's at EVERY predictor.
    with torch.no_grad():
        a.actor_module.emb.weight[:] = torch.arange(17).flip(0)
        teacher_actor.actor_module.emb.weight[:] = torch.arange(17)
    cfg = dict(topk=3, micro_batch_size=1)
    q = compute_distribution(teacher_actor, Proto(b, meta_info=dict(temperature=.7, es_distribution=cfg)))
    b["es_support"] = q.batch["es_support"]
    p = compute_distribution(a, Proto(b, meta_info=dict(temperature=.7, es_distribution={**cfg, "student_topk": True})))
    unchanged = compute_distribution(a, Proto(b, meta_info=dict(temperature=.7, es_distribution=cfg)))
    torch.testing.assert_close(p.batch["es_logp"], unchanged.batch["es_logp"])
    valid = b["attention_mask"][:, -3:].bool()
    assert (p.batch["es_student_support"][valid] != q.batch["es_support"][valid]).all()
    b["es_support"] = p.batch["es_student_support"]
    q_mass = compute_distribution(teacher_actor, Proto(b, meta_info=dict(temperature=.7, es_distribution=cfg)))
    c = q_mass.batch["es_logp"][..., :-1].logsumexp(-1).exp()
    full = (teacher_actor.actor_module.emb(b["input_ids"][:, -4:-1])/.7).softmax(-1)
    expected = full.gather(-1, p.batch["es_student_support"]).sum(-1)
    torch.testing.assert_close(c[valid], expected[valid], atol=1e-7, rtol=1e-5)
    assert c[valid].max() < .001  # not teacher top-K head mass, which is near one
    assert not c.requires_grad


def routing_input():
    torch.manual_seed(13)
    ent = torch.tensor([[.1, .3, .7, 1.], [.2, .4, .8, 1.1], [.1, .2, .3, .4], [0., 0., 0., 0.]])
    p, q = torch.randn(4, 4, 5).log_softmax(-1), torch.randn(4, 4, 5).log_softmax(-1)
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask[-1] = False
    gap = torch.tensor([[-2., -1., 0., 1.]]*4)
    lc = torch.tensor([[.95, .6, .3, .01]]*4).log()
    cfg = normalized_es(original()["algorithm"]["es_opd"])
    scale = fit_scales(ent, divergences(p,q)[0].clamp_min(0), mask)
    return ent,p,q,gap,lc,mask,torch.zeros(4,4),metadata(4),cfg,scale


def test_routes_same_shadow_budget_padding_detachment_and_failed_zero_advantage():
    args = routing_input()
    outcomes = []
    for arm in ARMS:
        args[8]["state_pilot"] = dict(arm=arm)
        w, alpha, z, metrics, features = state_routes(*args, step=51, seed=0)
        assert w[-1].sum() == 0 and z[-1].sum() == 0
        assert not w.requires_grad and not alpha.requires_grad
        assert metrics["es_state/failed_zero_adv_token_ratio"] > 0
        assert (features["success"][:3] == torch.as_tensor(args[7]["es_episode_success"][:3])[:,None]).all()
        assert all(metrics[f"es_state/{a}/active_tokens"] == metrics["es_state/budget_tokens"] for a in ARMS[1:])
        outcomes.append(w)
    torch.testing.assert_close(outcomes[0], build_routes(args[0],args[1],args[2],args[3],args[5],args[8])[0])
    assert not torch.equal(outcomes[2], outcomes[3])  # C actually changes the route
    assert not torch.equal(outcomes[3], outcomes[4])  # outcome gate actually changes it
    # Removing a padded copy cannot change either the budget or selection.
    args[8]["state_pilot"] = dict(arm="B4")
    smaller = [x[:3] if isinstance(x,torch.Tensor) else {k:v[:3] for k,v in x.items()} if i==7 else x for i,x in enumerate(args)]
    torch.testing.assert_close(state_routes(*smaller,step=51,seed=0)[0], outcomes[4][:3])


def test_shuffle_entire_episode_within_task_never_uses_advantage_or_padding():
    meta = dict(uid=np.array(["a","a","a","a","b","b"]),
        traj_uid=np.array(["a0","a0","a1","a1","b0","b1"]),
        es_original_row=np.arange(6), es_episode_success=np.array([False,False,True,True,True,True]))
    mask = torch.ones(6,2,dtype=torch.bool)
    success, fake, changed = episode_labels(meta,mask,0,51)
    assert torch.equal(fake[0],fake[1]) and torch.equal(fake[2],fake[3])
    assert fake[4:].all() and changed > 0
    assert fake[:4,0].sum() == success[:4,0].sum()
    meta["es_episode_success"] = np.array([False,False,None,True,True,True],dtype=object)
    with pytest.raises(ValueError,match="Unknown episode"):
        episode_labels(meta,mask,0,51)


def test_state_routes_finalized_only_after_actual_advantage_padding_repair(monkeypatch, tmp_path):
    fake_verl(monkeypatch)
    from collections import defaultdict
    from es_opd.state_router import state_routes
    ns = dict(torch=torch,np=np,json=json,Path=Path,build_routes=build_routes,EntropySchedule=EntropySchedule,
              defaultdict=defaultdict,DataProto=Proto)
    grpo = body("verl/trainer/ppo/core_algos.py","compute_grpo_outcome_advantage",ns)
    ns["compute_grpo_outcome_advantage"] = grpo
    methods = {name:body("es_opd/trainer.py",name,ns) for name in
               ("_get_training_teacher_log_probs","_after_advantages","_finalize_state_routes")}
    a = routing_input()
    cfg = a[8]
    cfg["state_pilot"] = dict(arm="B4")
    proto = Proto(batch(), metadata(4))
    proto.non_tensor_batch["es_padding"][-1] = True
    for key in ("advantages","returns","old_log_probs"):
        proto.batch[key] = torch.zeros(4,3)
    proto.batch["response_mask"] = proto.batch["loss_mask"][:,-3:]
    proto.batch["token_level_rewards"] = torch.tensor([[0.,0.,0.],[0.,0.,1.],[0.,0.,0.],[0.,0.,1.]])
    p = SimpleNamespace(batch=dict(es_entropy=a[0][:,:3],es_logp=a[1][:,:3],es_compatibility_log=a[4][:,:3]))
    q = SimpleNamespace(batch=dict(es_logp=a[2][:,:3],es_sample_logp=a[3][:,:3]))
    log = []
    audit = SimpleNamespace(calibration=lambda *args:a[9], training_features=lambda b,f,m: log.append(f["advantage"].clone()),write=lambda *args:None)
    owner = SimpleNamespace(es_cfg=cfg, global_steps=51, _es_forward_cache=(q,p,{}), _state_pending=None,
        _state_audit=audit, es_schedule=EntropySchedule(step=50,coefficient=.001),
        config=OmegaConf.create(dict(algorithm=dict(norm_adv_by_std_in_grpo=True),env=dict(seed=0))))
    owner._finalize_state_routes = MethodType(methods["_finalize_state_routes"],owner)
    methods["_get_training_teacher_log_probs"](owner,proto)
    assert "es_weights" not in proto.batch and not log
    metrics = {}
    methods["_after_advantages"](owner,proto,metrics)
    assert log and log[0].abs().sum()>0
    assert log[0][-1].sum()==0 and proto.batch["es_weights"][-1].sum()==0
    assert owner._state_pending is None and owner.es_schedule.step == 51
    with pytest.raises(RuntimeError,match="require frozen"):
        owner._finalize_state_routes(proto,{})


def test_probe_reference_and_support_really_frozen_no_teacher_rescore(monkeypatch,tmp_path):
    fake_verl(monkeypatch)
    lm = actor()
    b = torch.cat([batch(),batch()])
    meta = metadata(8)
    class Tokenizer:
        pad_token_id=0
        def encode(self,text,**kwargs):
            return [{"</think>":1,"<think>":2,"<|im_end|>":3}[text]] if text in ("</think>","<think>","<|im_end|>") else [14]*8
        def decode(self,ids,**kwargs):
            return "prompt"
    # Give copied rows valid responses so the validation probe has 8 real episodes.
    calls = []
    def rpc(data):
        calls.append(data.batch["es_support"].clone() if "es_support" in data.batch else None)
        data.meta_info["temperature"] = 1.
        return compute_distribution(lm,data)
    cfg = normalized_es(original()["algorithm"]["es_opd"])
    cfg.update(topk=3,forward_micro_batch_size=1,max_hint_tokens=16,state_pilot=dict(arm="L",start_step=50,source_es_hash="source",shared=str(tmp_path/"shared")))
    owner = SimpleNamespace(es_cfg=cfg, global_steps=50,tokenizer=Tokenizer(),
        actor_rollout_wg=SimpleNamespace(compute_es_distribution=rpc),
        skill_provider=SimpleNamespace(skill_contents={},get_privileged_info_from_prompt=lambda text:"hint"),
        config=OmegaConf.create(dict(trainer=dict(default_local_dir=str(tmp_path/"L")),data=dict(max_prompt_length=64))))
    audit = StateAudit(owner)
    audit.capture_validation_probe(Proto(b,meta))
    assert len(calls)==1
    audit.probe()
    # Modify current student. Probing must reuse frozen q/support and contexts.
    with torch.no_grad():
        lm.actor_module.emb.weight[:,0] += 2
    owner.global_steps = 60
    audit.probe()
    assert len(calls)==3 and torch.equal(calls[1],calls[2])
    rows = [json.loads(x) for x in (tmp_path/"L/fixed_state_probes.jsonl").read_text().splitlines()]
    assert rows[0]["hashes"]==rows[1]["hashes"]
    assert any(a["h"] != b["h"] for a,b in zip(rows[0]["tokens"],rows[1]["tokens"]))
    assert all(a["watches"]['</think>']["teacher"]==b["watches"]['</think>']["teacher"] for a,b in zip(rows[0]["tokens"],rows[1]["tokens"]))


def test_shared_calibration_training_only_and_rejects_tampering(tmp_path):
    a = routing_input()
    t = SimpleNamespace(global_steps=51,config=OmegaConf.create(dict(trainer=dict(default_local_dir=str(tmp_path/"L")))),
        es_cfg=dict(state_pilot=dict(arm="L",start_step=50,source_es_hash="source",shared=str(tmp_path/"shared"))),
        tokenizer=SimpleNamespace(encode=lambda text,**kwargs:[1]))
    t.config.trainer.default_local_dir = str(tmp_path/"L")
    (tmp_path/"L").mkdir()
    audit = StateAudit(t)
    proto = SimpleNamespace(batch=dict(response_mask=a[5]))
    q,p = SimpleNamespace(batch=dict(es_logp=a[2])),SimpleNamespace(batch=dict(es_logp=a[1],es_entropy=a[0]))
    result = audit.calibration(proto,q,p)
    assert result == a[9]
    t.es_cfg["state_pilot"]["arm"]="B1"
    t.config.trainer.default_local_dir = str(tmp_path/"B1")
    (tmp_path/"B1").mkdir()
    audit2=StateAudit(t)
    assert audit2.calibration(proto,q,p)==result
    record=json.loads((tmp_path/"shared/calibration.json").read_text())
    record["phase"]="validation"
    (tmp_path/"shared/calibration.json").write_text(json.dumps(record))
    with pytest.raises(ValueError,match="calibration differs"):
        StateAudit(t).calibration(proto,q,p)


def test_partial_export_plots_and_only_matched_step_contrasts(tmp_path):
    from analysis.analyze_esopd_state import export,write_report,matched_contrasts
    manifest=dict(source="old/global_step_50",source_config=original(),start_step=50,stop_step=80)
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    for arm,rows in {"L":[dict(step=60,**{"val/success_rate":.6})],
                     "B1":[dict(step=60,**{"val/success_rate":.7}),dict(step=70,**{"val/success_rate":.8})]}.items():
        (tmp_path/arm).mkdir()
        (tmp_path/arm/"iteration_metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n{partial")
    payload=export(tmp_path)
    _,pairs=matched_contrasts(payload)
    assert pairs[0]["points"]==[dict(step=60,delta_pp=pytest.approx(10))]
    lines=write_report(payload,tmp_path/"result",plots=True)
    assert any("暂不输出" in line for line in lines)
    assert (tmp_path/"result_overview.png").is_file()
    assert payload["arms"]["L"]["warnings"]


def test_actual_collect_three_passes_preserves_original_teacher_loss_support(monkeypatch):
    fake_verl(monkeypatch)
    from time import perf_counter
    from es_opd.teacher import build_privileged_batch,privileged_texts
    fn=body("es_opd/trainer.py","_collect_distributions",dict(perf_counter=perf_counter,
        build_privileged_batch=build_privileged_batch,privileged_texts=privileged_texts))
    lm=actor(remove_padding=True)
    results=[]
    def rpc(data):
        data.meta_info["temperature"]=.7
        result=compute_distribution(lm,data)
        results.append(result)
        return result
    owner=SimpleNamespace(_causal_audit=None,
        es_cfg=dict(teacher_source="skills",max_hint_tokens=16,topk=3,forward_micro_batch_size=1,state_pilot={"arm":"B3"}),
        config=OmegaConf.create(dict(data=dict(max_prompt_length=64))),
        tokenizer=SimpleNamespace(pad_token_id=0,encode=lambda text,**kwargs:[14]*8,decode=lambda ids,**kwargs:"prompt"),
        skill_provider=SimpleNamespace(skill_contents={},get_privileged_info_from_prompt=lambda text:"hint"),
        actor_rollout_wg=SimpleNamespace(compute_es_distribution=rpc))
    data=Proto(batch())
    q,p,metrics=fn(owner,data)
    assert len(results)==3
    assert torch.equal(data.batch["es_support"],q.batch["es_support"])
    assert torch.equal(p.batch["es_compatibility_log"],results[2].batch["es_logp"][...,:-1].logsumexp(-1))
    assert "es_state/compatibility_forward_seconds" in metrics
    assert "es_student_support" not in p.batch


@pytest.mark.parametrize("arm",ARMS)
def test_actual_joint_update_accepts_frozen_state_weights_once(arm):
    a=actor(micro=1)
    configure_v2_actor(a)
    data=v2_batch(a)
    with torch.no_grad():
        _,_,p=a._forward_micro_batch(data.batch,1.,True,dict(topk=3))
    entropy=torch.tensor([[.1,.3,.8],[.2,.7,.9],[.3,.8,.9],[0.,0.,0.]])
    mask=data.batch["loss_mask"][:,-3:].bool()
    cfg=normalized_es(original()["algorithm"]["es_opd"])
    cfg["state_pilot"]=dict(arm=arm)
    q=data.batch["es_teacher_logp"]
    scales=fit_scales(entropy,divergences(p["es_logp"],q)[0].clamp_min(0),mask)
    weights,alpha,zone,_,_=state_routes(entropy,p["es_logp"],q,torch.ones(4,3),torch.full((4,3),-.2),
        mask,data.batch["advantages"],metadata(4),cfg,scales,51,0)
    data.batch["es_weights"],data.batch["es_alpha"],data.batch["es_zone"]=weights,alpha,zone
    a.update_policy(data)
    assert a.steps==1
    assert torch.isfinite(a.actor_module.emb.weight).all()


def test_actual_checkpoint_restore_accepts_only_declared_state_fork(tmp_path):
    from es_opd.health import ValidationHealth
    path,saved,_=source(tmp_path)
    tree=ast.parse((ROOT/"es_opd/trainer.py").read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ESOPDRayTrainer")
    load=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_load_checkpoint")
    class Base:
        def _load_checkpoint(self):
            return "loaded-full-training-state"
    synthetic=ast.ClassDef(name="ESOPDRayTrainer",bases=[ast.Name(id="Base",ctx=ast.Load())],keywords=[],body=[load],decorator_list=[])
    ns=dict(Base=Base,Path=Path,json=json,EntropySchedule=EntropySchedule,ValidationHealth=ValidationHealth)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[synthetic],type_ignores=[])),"restore", "exec"),ns)
    cfg=state_config(saved,path,tmp_path/"B4","B4",80,tmp_path/"shared")
    owner=ns["ESOPDRayTrainer"]()
    owner.config=OmegaConf.create(cfg)
    owner.es_cfg=cfg["algorithm"]["es_opd"]
    owner.global_steps=50
    assert owner._load_checkpoint()=="loaded-full-training-state"
    assert owner.es_schedule.step==50 and owner.es_schedule.coefficient==.001
    owner.es_cfg["q1_weight"]=.7
    with pytest.raises(ValueError,match="config differs"):
        owner._load_checkpoint()


def test_real_cli_print_all_configs_without_gpu_or_output_writes(tmp_path):
    import subprocess
    path,_,_=source(tmp_path)
    out=tmp_path/"matrix"
    result=subprocess.run([sys.executable,"-m","es_opd.state_launch","--source",str(path),
                           "--output",str(out),"--print-command"],cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert "think=False" in result.stdout and "lambda=0.001" in result.stdout
    assert "[P]" in result.stdout and "step 50->80" in result.stdout
    assert not out.exists()
