# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from verl-agent (Apache-2.0), 20bd331b.
"""Task-ID-driven vector wrapper over isolated official HTTP environments."""
from concurrent.futures import ThreadPoolExecutor
import uuid

from agent_system.appworld_client import AppWorldClient, read_pool
from agent_system.appworld_protocol import task_ids


class AppWorldEnvs:
    def __init__(
        self,
        dataset_name,
        max_interactions,
        seed,
        env_num,
        group_n,
        start_server_id,
        resources_per_worker=None,
        port_file=None,
        root=None,
        experiment_name="agentrl",
    ):
        self.dataset_name = dataset_name
        self.capacity = env_num * group_n
        self.group_n = group_n
        self.allowed = set(task_ids(root, dataset_name))
        self.expected_ids = task_ids(root, dataset_name)
        urls = read_pool(port_file)[start_server_id : start_server_id + self.capacity]
        if len(urls) != self.capacity:
            raise ValueError("AppWorld pool has insufficient slots")
        self.workers = [
            AppWorldClient(
                url,
                f"{experiment_name}/worker_{start_server_id+i}_{uuid.uuid4().hex[:8]}",
                max_interactions,
                seed,
            )
            for i, url in enumerate(urls)
        ]
        self.active = []
        self.executor = ThreadPoolExecutor(max_workers=min(32, self.capacity))

    def reset(self, kwargs=None):
        if kwargs is None or not 0 < len(kwargs) <= self.capacity:
            raise ValueError("AppWorld requires explicit per-row env_kwargs")
        ids = [str(k["task_id"]) for k in kwargs]
        if any(
            i not in self.allowed or k.get("split") != self.dataset_name
            for i, k in zip(ids, kwargs)
        ):
            raise ValueError("Task ID outside declared AppWorld split")
        if len(ids) % self.group_n or any(
            len(set(ids[i : i + self.group_n])) != 1
            for i in range(0, len(ids), self.group_n)
        ):
            raise ValueError("AppWorld rollout groups must repeat the same task")
        self.active = self.workers[: len(ids)]
        results = list(
            self.executor.map(
                lambda pair: pair[0].reset(pair[1]), zip(self.active, ids)
            )
        )
        obs, infos = zip(*results)
        return list(obs), list(infos)

    def step(self, actions, valids=None):
        if len(actions) != len(self.active):
            raise ValueError("AppWorld action/worker lengths differ")
        valids = valids if valids is not None else [True] * len(actions)
        if len(valids) != len(actions):
            raise ValueError("AppWorld valid mask length differs")
        results = list(
            self.executor.map(
                lambda p: p[0].step(p[1], p[2]), zip(self.active, actions, valids)
            )
        )
        obs, rewards, dones, infos = zip(*results)
        return list(obs), list(rewards), list(dones), list(infos)

    def close(self):
        try:
            list(self.executor.map(lambda worker: worker.close(), self.workers))
        finally:
            self.executor.shutdown(wait=True)


def build_appworld_envs(**kwargs):
    return AppWorldEnvs(**kwargs)
