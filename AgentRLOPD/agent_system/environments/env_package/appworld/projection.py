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
"""Project code without changing Python case; malformed text never executes."""
import re


def appworld_projection(responses):
    actions = []
    valids = []
    for response in responses:
        blocks = re.findall(r"<code>(.*?)</code>", response, re.DOTALL)
        valid = len(blocks) == 1 and bool(blocks[0].strip())
        actions.append(blocks[0].strip() if valid else "")
        valids.append(int(valid))
    return actions, valids
