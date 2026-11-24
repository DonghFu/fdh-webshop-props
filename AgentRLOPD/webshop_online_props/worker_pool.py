"""Multiplex isolated WebShop environments while sharing process-wide JVM/spaCy."""


class WebshopPoolWorker:
    def __init__(self, slots):
        import random
        import numpy as np
        from agent_system.environments.env_package.webshop.envs import WebshopWorker
        self.slots, self.random_states = [], []
        for seed, kwargs in slots:
            self.slots.append(WebshopWorker(seed, dict(kwargs)))
            self.random_states.append((random.getstate(), np.random.get_state()))

    def call(self, slot, method, *args, **kwargs):
        import random
        import numpy as np
        random.setstate(self.random_states[slot][0])
        np.random.set_state(self.random_states[slot][1])
        try:
            return getattr(self.slots[slot], method)(*args, **kwargs)
        finally:
            self.random_states[slot] = (random.getstate(), np.random.get_state())


class SlotMethod:
    def __init__(self, actor, slot, method):
        self.actor, self.slot, self.method = actor, slot, method

    def remote(self, *args, **kwargs):
        return self.actor.call.remote(self.slot, self.method, *args, **kwargs)


class WebshopSlot:
    def __init__(self, actor, slot):
        self.actor, self.slot = actor, slot

    def __getattr__(self, name):
        return SlotMethod(self.actor, self.slot, name)


def build_slots(ray, resources, count, group_n, seed, kwargs, pool_size):
    pool_size = min(pool_size, count)
    if pool_size < 1:
        raise ValueError('WebShop pool size must be positive')
    resource_options = dict(resources)
    resource_options['num_cpus'] *= (count + pool_size - 1) // pool_size
    cls = ray.remote(**resource_options)(WebshopPoolWorker)
    actors = [cls.remote([(seed + i // group_n, kwargs)
                         for i in range(pool, count, pool_size)]) for pool in range(pool_size)]
    return [WebshopSlot(actors[i % pool_size], i // pool_size) for i in range(count)], actors
