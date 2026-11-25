"""Use the ES-OPD update path with weighted trajectory advantages."""
from pathlib import Path

import math

import numpy as np
import torch
from es_opd.trainer import ESOPDRayTrainer
from es_opd.teacher import build_privileged_batch
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from .collector import OnlineCollector
from .deepseek import DeepSeekBackend


class FixtureBackend:
    def structured(self, prompt, max_tokens):
        return {"skills": [
            "Begin with the product category.", "Remove redundant terms from empty searches.",
            "Inspect a candidate before buying.", "Verify the required color.",
            "Select the required size.", "Check the price cap before purchase.",
        ]}, None


class OnlineWebshopTrainer(ESOPDRayTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.props_cfg = self.config.algorithm.props
        root = Path(self.config.trainer.default_local_dir)
        self.skill_backend = (FixtureBackend() if self.props_cfg.fixture else
                              DeepSeekBackend(root, self.props_cfg.teacher_model, environment="WebShop"))
        self.props_sampling = {}
        self.traj_collector = OnlineCollector(self)
        from .panel import configure_panel
        configure_panel(self.envs.envs, self.val_envs.envs, root.parent, self.config.data.val_batch_size)
        self.envs.envs.close()

    def _after_validation(self, step, val_metrics):
        extra = super()._after_validation(step, val_metrics)
        self._last_panel = (step, val_metrics)
        if step != self.total_training_steps and step % self.config.trainer.save_freq:
            self._save_managed(regular=False, final=False)
        return extra

    def _save_managed(self, *, regular, final):
        from .checkpoint_policy import save_managed
        step, metrics = getattr(self, '_last_panel', (None, None))
        save_managed(self, super()._save_checkpoint, metrics if step == self.global_steps else None,
                     regular=regular, final=final)

    def _save_checkpoint(self):
        self._save_managed(regular=self.global_steps % self.config.trainer.save_freq == 0,
                           final=self.global_steps == self.total_training_steps)

    def _get_training_teacher_log_probs(self,batch):
        mask=batch.batch['response_mask'].float()
        real=torch.as_tensor(~np.asarray(batch.non_tensor_batch['es_padding']),device=mask.device)
        lengths=mask.sum(-1).clamp_min(1)
        total = 1.0
        gate=torch.as_tensor(np.asarray(batch.non_tensor_batch['props_gate'],dtype=float),device=mask.device,dtype=torch.float32)
        weights=mask*(gate*real*total/lengths)[:,None]
        batch.batch['es_weights']=weights
        # Only positive-weight turns contribute to the privileged target. Keep a
        # finite neutral distribution elsewhere for the dense actor loss.
        n, r = mask.shape
        k = int(self.es_cfg["topk"])
        active = torch.nonzero(weights.any(dim=1), as_tuple=True)[0]
        support = torch.zeros((n, r, k), dtype=torch.long, device=mask.device)
        target = torch.full((n, r, k + 1), -math.log(k + 1),
                            dtype=torch.float32, device=mask.device)
        teacher_lp = batch.batch["old_log_probs"].detach().clone()
        if active.numel():
            subset = batch.select(batch_keys=["input_ids", "attention_mask", "responses"],
                                  non_tensor_batch_keys=["props_hint"]).select_idxs(active)
            teacher = build_privileged_batch(
                subset, self.tokenizer, subset.non_tensor_batch["props_hint"],
                int(self.config.data.max_prompt_length), int(self.props_cfg.max_hint_tokens))
            teacher.batch["es_weights"] = weights[active]
            teacher.meta_info["es_distribution"] = {
                "topk": k, "micro_batch_size": int(self.es_cfg["forward_micro_batch_size"]),
                "weighted_targets_only": True,
            }
            padded, padding = pad_dataproto_to_divisor(teacher, self.actor_rollout_wg.world_size)
            scored = unpad_dataproto(self.actor_rollout_wg.compute_es_distribution(padded), padding)
            support[active] = scored.batch["es_support"]
            target[active] = scored.batch["es_logp"]
            teacher_lp[active] = torch.where(weights[active] > 0, scored.batch["es_sample_logp"],
                                             teacher_lp[active])
        batch.batch["es_support"] = support
        batch.batch["es_teacher_logp"] = target
        batch.batch['es_alpha']=torch.ones_like(mask)
        batch.batch['es_zone']=torch.ones_like(mask,dtype=torch.long)
        batch.meta_info['es_opd_coef']=float(self.props_cfg.distill_coef)
        self.es_schedule.step=self.global_steps
        self.es_schedule.coefficient=float(self.props_cfg.distill_coef)
        return teacher_lp,{'props/positive_gain_turns':float((weights.sum(-1)>0).sum()),
                         'props/distill_coef':float(self.props_cfg.distill_coef)}

    def _after_advantages(self,batch,metrics):
        mask=batch.batch['response_mask'].float()
        real=torch.as_tensor(~np.asarray(batch.non_tensor_batch['es_padding']),device=mask.device)
        adv=torch.as_tensor(np.asarray(batch.non_tensor_batch['props_adv'],dtype=float),device=mask.device,dtype=torch.float32)
        factors=torch.as_tensor(np.asarray(batch.non_tensor_batch['props_factor'],dtype=float),device=mask.device,dtype=torch.float32)
        weights=factors/mask.sum(-1).clamp_min(1)*real
        batch.batch['props_policy_weights'] = mask*weights[:,None]
        batch.batch['advantages'] = mask*adv[:,None]
        batch.batch['returns']=batch.batch['advantages'].clone()
        metrics.update({'props/'+k:float(v) for k,v in self.props_sampling.items()})
        return batch
