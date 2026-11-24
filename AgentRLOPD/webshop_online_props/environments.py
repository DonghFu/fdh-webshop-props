"""Persistent isolated WebShop simulator slots."""
import os
import random

import numpy as np

from agent_system.environments.env_manager import WebshopEnvironmentManager
from agent_system.environments.env_package.webshop.envs import WebshopWorker
from agent_system.environments.env_package.webshop.projection import webshop_projection


class SingleSlot:
    def __init__(self, worker, task_id):
        self.worker = worker
        self.task_id = task_id
        self.has_reset = False
        self.random_state = random.getstate(), np.random.get_state()

    def call(self, method, *args):
        previous = random.getstate(), np.random.get_state()
        random.setstate(self.random_state[0])
        np.random.set_state(self.random_state[1])
        try:
            return getattr(self.worker, method)(*args)
        finally:
            self.random_state = random.getstate(), np.random.get_state()
            random.setstate(previous[0])
            np.random.set_state(previous[1])

    def reset(self):
        obs, info = self.call('reset', self.task_id)
        self.has_reset = True
        self.available = info['available_actions']
        return [obs], [info]

    def step(self, actions):
        obs, reward, done, info = self.call('step', actions[0])
        self.available = info['available_actions']
        return [obs], [reward], [done], [info]

    @property
    def get_admissible_commands(self):
        return [WebshopEnvironmentManager.format_avail_actions(self, self.available)]


class WebshopTaskPool:
    def __init__(self, config, games, kwargs):
        self.config = config
        self.games = games
        self.kwargs = kwargs
        self.slots = {}

    def _manager_for(self, spec):
        task_id = spec['game']
        if task_id not in self.games:
            raise ValueError('WebShop task is outside the training split')
        slot_id, seed = spec['slot'], spec['worker_seed']
        existing = self.slots.get(slot_id)
        if existing is None or existing[0] != seed:
            if existing is not None:
                existing[1].worker.close()
            worker = WebshopWorker(seed, dict(self.kwargs))
            self.slots[slot_id] = seed, SingleSlot(worker, task_id)
        _, slot = self.slots[slot_id]
        slot.task_id = task_id
        return WebshopEnvironmentManager(slot, webshop_projection, self.config)

    def start_spec(self, spec):
        manager = self._manager_for(spec)
        obs, infos = manager.reset({})
        return manager, obs, infos

    @staticmethod
    def close(manager):
        # Shard-owned simulator slots are reused with a fresh reset.
        pass


class EnvironmentShard:
    def __init__(self, pool):
        self.pool = pool
        self.managers = {}

    def ready(self):
        return os.getpid()

    def open(self, indexed_specs, history):
        self.close()
        result = []
        for index, spec in indexed_specs:
            manager, obs, _ = self.pool.start_spec(spec)
            self.managers[index] = manager
            result.append((index, {'obs': obs, 'task': manager.tasks[0],
                'commands': list(manager.envs.get_admissible_commands[0]), 'pid': os.getpid()}))
        return result

    def step(self, indexed_actions):
        result = []
        for index, raw in indexed_actions:
            manager = self.managers[index]
            actions, valid = manager.projection_f([raw])
            obs, reward, done, infos = manager.step([raw])
            result.append((index, {'obs': obs, 'action': actions[0],
                'valid': bool(valid[0]), 'reward': float(reward[0]),
                'done': bool(done[0]), 'won': bool(infos[0]['won']),
                'commands': list(manager.envs.get_admissible_commands[0])}))
        return result

    def close(self):
        managers, self.managers = self.managers, {}
        for manager in managers.values():
            self.pool.close(manager)


class ParallelEnvironments:
    def __init__(self, pool, workers=32):
        import ray
        if workers < 1:
            raise ValueError('Environment worker count must be positive')
        actor = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0,
                           max_task_retries=0)(EnvironmentShard)
        self.actors = [actor.remote(pool) for _ in range(workers)]
        self.timeout = 1200
        self.last_replay_steps = self.last_snapshot_count = 0

    def ready(self):
        import ray
        return ray.get([actor.ready.remote() for actor in self.actors], timeout=self.timeout)

    def _dispatch(self, method, indexed, *args):
        import ray
        shards = [[] for _ in self.actors]
        for index, value in indexed:
            shards[index % len(shards)].append((index, value))
        refs = [getattr(actor, method).remote(shard, *args)
                for actor, shard in zip(self.actors, shards) if shard]
        results = ray.get(refs, timeout=self.timeout)
        return {index: state for shard in results for index, state in shard}

    def open(self, specs, history):
        states = self._dispatch('open', list(enumerate(specs)), history)
        return [states[i] for i in range(len(specs))]

    def step(self, indexed_actions):
        return self._dispatch('step', indexed_actions)

    def close_batch(self):
        import ray
        ray.get([actor.close.remote() for actor in self.actors], timeout=self.timeout)

    def shutdown(self):
        import ray
        for actor in self.actors:
            ray.kill(actor, no_restart=True)
        self.actors = []
