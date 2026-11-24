"""CPU-only real HTTP simulator checks; train tasks only, no GPU models."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from agent_system.appworld_client import AppWorldClient
from agent_system.appworld_protocol import data_identity, task_ids
from benchmark.scienceworld_io import write_json


def probe(root, urls, experiment="agentrl_preflight"):
    if len(urls) < 2:
        raise ValueError("Isolation probe requires two servers")
    task = task_ids(root, "train")[0]
    clients = [
        AppWorldClient(url, f"{experiment}/{i}", max_steps=3)
        for i, url in enumerate(urls[:2])
    ]
    try:
        for c in clients:
            c.reset(task)
        for c, value in zip(clients, (101, 202)):
            obs, _, done, _ = c.step(
                f"agentrl_audit_marker = {value}\nprint(agentrl_audit_marker)"
            )
            if str(value) not in obs or done:
                raise ValueError("REPL assignment failed")
        for c, value in zip(clients, (101, 202)):
            obs, _, done, _ = c.step("print(agentrl_audit_marker)")
            if str(value) not in obs or done:
                raise ValueError("Worlds shared variable state")
        _, reward, done, info = clients[0].step("apis.supervisor.complete_task()")
        if (
            not done
            or info["termination_reason"] != "complete_task"
            or reward != 10 * info["won"]
        ):
            raise ValueError("Completion/evaluation mismatch")
        _, again, done, _ = clients[0].step("print('MUST_NOT_EXECUTE_AFTER_DONE')")
        if again != 0 or not done:
            raise ValueError("Completed world executed/rewarded again")
        _, reward, done, info = clients[1].step("", False)
        if (
            not done
            or info["termination_reason"] != "horizon"
            or reward != 10 * info["won"]
        ):
            raise ValueError("Invalid-response/horizon accounting failed")
        # An agent may use Python ... as a placeholder API argument. The
        # pinned upstream tracker previously crashed while saving that call.
        # Exercise the actual HTTP boundary, then verify the same REPL survives.
        clients[0].reset(task)
        _, reward, done, _ = clients[0].step("apis.amazon.search_products(query=...)")
        if done or reward != 0:
            raise ValueError("Placeholder-argument probe unexpectedly completed")
        obs, _, done, _ = clients[0].step("print('AGENTRL_AFTER_PLACEHOLDER')")
        if "AGENTRL_AFTER_PLACEHOLDER" not in obs or done:
            raise ValueError("World did not survive placeholder-argument logging")
        return dict(
            real_simulator=True,
            independent_repl_states=True,
            completion_evaluator_checked=True,
            horizon_evaluator_checked=True,
            done_is_absorbing=True,
            malformed_code_not_executed=True,
            placeholder_argument_log_and_next_step=True,
            source_split="train",
            data=data_identity(root),
        )
    finally:
        for c in clients:
            c.close()


def verify_solutions(root, urls):
    """Only this standalone CPU verifier reads train reference solutions.

    Nothing from them is written to logs, prompts, skills, or GPU training.
    """
    from appworld import update_root
    from appworld.task import Task

    update_root(str(root))
    verified = 0
    for i, task_id in enumerate(task_ids(root, "train")[:2]):
        task = Task.load(task_id=task_id, ground_truth_mode="full")
        code = task.ground_truth.compiled_solution_code + "\nsolution(apis, requester)"
        client = AppWorldClient(
            urls[i % len(urls)], f"agentrl_solution_verification/{i}", max_steps=50
        )
        try:
            client.reset(task_id)
            _, reward, done, info = client.step(code)
            if not done or reward != 10.0 or info["won"] is not True:
                raise ValueError(
                    "Official train solution failed: inspect simulator installation"
                )
            verified += 1
        finally:
            client.close()
    return verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.getenv("APPWORLD_ROOT", "/gemini/space/sqs1/datasets/appworld")
        ),
    )
    p.add_argument(
        "--server-python",
        type=Path,
        default=Path(
            os.getenv(
                "APPWORLD_SERVER_PYTHON", "/root/miniconda3/envs/appworld/bin/python"
            )
        ),
    )
    p.add_argument(
        "--output", type=Path, default=Path("analysis/appworld_preflight.json")
    )
    p.add_argument("--base-port", type=int, default=7900)
    p.add_argument(
        "--verify-solutions",
        action="store_true",
        help="Run in the appworld CPU environment; train only",
    )
    a = p.parse_args()
    from benchmark.appworld_servers import ServerPool

    with tempfile.TemporaryDirectory(prefix="appworld-preflight-") as tmp:
        with ServerPool(
            a.server_python, a.root, Path(tmp) / "servers", 2, a.base_port
        ) as pool:
            evidence = probe(a.root, pool.urls)
            evidence["runtime"] = pool.runtime
            if a.verify_solutions:
                evidence["official_train_solutions_passed"] = verify_solutions(
                    a.root, pool.urls
                )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.output, evidence)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
