import torch
from omegaconf import open_dict
from verl.single_controller.base.decorator import register, Dispatch
from verl.workers.fsdp_workers import ActorRolloutRefWorker


class ReplayWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_replay_batching(self, micro, prefetch):
        with open_dict(self.config.actor):
            self.config.actor.ppo_micro_batch_size_per_gpu = micro
            self.config.actor.prefetch_minibatches = prefetch

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def probe_memory(self, reset=False):
        torch.cuda.synchronize()
        if reset:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        return (torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved()/2**30)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def probe_state(self):
        import hashlib
        digest=hashlib.sha256()
        def sample(t):
            flat=t.detach().reshape(-1)
            stride=max(1,flat.numel()//32)
            values=flat[::stride][:32].float().cpu().contiguous().numpy()
            digest.update(values.tobytes())
        for group in self.actor_optimizer.param_groups:
            digest.update(str(group['lr']).encode())
            for p in group['params']:
                sample(p)
                for name,val in sorted(self.actor_optimizer.state[p].items()):
                    digest.update(name.encode())
                    if torch.is_tensor(val):sample(val)
        return digest.hexdigest()
