"""Evaluate one checkpoint on one evaluation file, in episode shards that run side by side.

    python scripts/experiments/evaluate_policy.py --name <policy>__<evaluation> \\
        --task eval/cup_stacking_eval.py --checkpoint <.../pretrained_model> --episodes 100 --workers 4

Every shard runs the unchanged ``scripts/rollout.py`` with one environment (through
``scripts/rollout_traced.py``). The starts depend only on the seed and the number of the episode, so the
shards together evaluate the same episodes as one long run, and two policies evaluated with the same seed
face the same episodes. The joined log is ``outputs/rollout/<name>.jsonl``, which ``store.py compare`` reads;
traces and videos are in ``outputs/traces/<name>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "tools")]
from results import code_sha256, policy_fingerprint, read_records, sha256, with_imports  # noqa: E402
from rollout_logs import merge_logs  # noqa: E402
from run_queue import Gate, Job, run_queue, started_elsewhere  # noqa: E402
from stats import goal_reached, wilson  # noqa: E402


def make_request(task: str, seed: int, checkpoint: str, policy_type: str, action_horizon: int | None) -> dict:
    """What decides the result of an episode, apart from its number. It is written into the header of every log."""
    return {
        "task": task, "task_sha256": sha256(*with_imports(ROOT / task)), "seed": seed, "policy_type": policy_type, "action_horizon": action_horizon,
        "policy_sha256": policy_fingerprint(ROOT / checkpoint),
        # For information, not compared: the version of the simulator code. A changed comment is no reason to repeat an evaluation;
        # tools/compare_policies.py says when two logs were made with different code.
        "code_sha256": code_sha256(ROOT),
    }


def same_request(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k != "code_sha256"} == {k: v for k, v in b.items() if k != "code_sha256"}


def log_problem(log: Path, episodes: range, request: dict, unmarked_ok: bool = False) -> str | None:
    """None when the log holds exactly these episodes, finished, and answers this request.

    The first evaluations (22 December) hold no request. With ``unmarked_ok`` such a log is accepted when the header of
    ``rollout.py`` names the same evaluation file, seed and checkpoint folder.
    """
    records = read_records(log)
    if not records:
        return f"{log} is missing, empty or cut off"
    header = records[0]
    if "request" in header:
        same = same_request(header["request"], request)
    else:
        name = log.stem.split("__")[0]
        same = unmarked_ok and (header.get("eval_sha256"), header.get("seed"), None, Path(header.get("checkpoint", "")).name) == (
            sha256(ROOT / request["task"]), request["seed"], request["action_horizon"], name,
        )
    if not same:
        return f"{log} answers another request"
    done = sorted(r["episode"] for r in records[1:] if r.get("type") == "episode" and r["status"] != "aborted")
    return None if done == list(episodes) else f"{len(done)} of {len(episodes)} episodes in {log}"


def keep_other_horizon(name: str, request: dict) -> str | None:
    """Rename results that differ from ``request`` only in the actions per prediction to ``<name>_h<actions>`` instead of losing them."""
    out = ROOT / "outputs"
    headers = [(read_records(log) or [{}])[0].get("request") or {} for log in sorted((out / "traces" / name).glob("shard_*/rollout.jsonl"))]
    asked = {**request, "action_horizon": None}
    others = {h.get("action_horizon") for h in headers if same_request({**h, "action_horizon": None}, asked)}
    if len(others) != 1 or others == {request["action_horizon"]} or not all(same_request({**h, "action_horizon": None}, asked) for h in headers):
        return None
    other = f"{name}_h{others.pop()}"
    if (out / "traces" / other).exists():
        return None
    (out / "traces" / name).rename(out / "traces" / other)
    for path in [*out.glob(f"rollout/{name}.*"), *out.glob(f"compare/{name}.*")]:
        path.rename(path.with_name(other + path.name.removeprefix(name)))
    joined = out / "rollout" / f"{other}.jsonl"
    if not joined.exists():  # its runner was replaced before it joined them
        merge_logs(sorted((out / "traces" / other).glob("shard_*/rollout.jsonl")), joined)
    print(f"{name}: the results with other settings are now {other}", flush=True)
    return other


def other_horizon_running(folders: list[Path], action_horizon: int | None) -> bool:
    """Whether a process of an earlier runner is still evaluating one of these shards with another number of actions per prediction."""
    asked = set(started_elsewhere("--policy_action_horizon", str(action_horizon)))
    return action_horizon is not None and any(set(started_elsewhere("--trace_dir", str(folder))) - asked for folder in folders)


def evaluate(
    name: str, task: str, checkpoint: str, episodes: int = 100, seed: int = 42, policy_type: str = "lerobot-act", action_horizon: int | None = None,
    first_episode: int = 0, chunk_size: int = 25, workers: int = 3, max_videos: int | None = None, sim: str = "", limit_s: float = 18000.0,
    dry_run: bool = False, gate: Gate | None = None, on_done: Callable[[Path], None] | None = None,
) -> dict | None:
    """Evaluate the missing shards and join the logs. Returns the summary, or None when a shard failed.

    ``on_done`` is called with the folder of every shard that was evaluated.
    """
    jobs, logs = [], []
    request = make_request(task, seed, checkpoint, policy_type, action_horizon)
    if not dry_run:
        traces = ROOT / "outputs" / "traces"
        while other_horizon_running([traces / name / f"shard_{start:03d}" for start in range(first_episode, first_episode + episodes, chunk_size)], action_horizon):
            if gate is not None:
                gate.poll()
            time.sleep(5.0)
        other = keep_other_horizon(name, request)
        if other and on_done is not None:
            on_done(traces / other)
            on_done(ROOT / "outputs" / "rollout" / f"{other}.jsonl")
    for start in range(first_episode, first_episode + episodes, chunk_size):
        n = min(chunk_size, first_episode + episodes - start)
        numbers = range(start, start + n)
        folder = ROOT / "outputs" / "traces" / name / f"shard_{start:03d}"
        logs.append(folder / "rollout.jsonl")
        if log_problem(logs[-1], numbers, request) is None:
            print(f"{name} episodes {start}-{start + n - 1}: already complete")
            continue
        command = [
            *shlex.split(sim), "python", "scripts/rollout_traced.py", "--trace_dir", str(folder), "--episode_offset", str(start),
            "--request", json.dumps(request), *([] if max_videos is None else ["--max_videos", str(max_videos)]), "--",
            "--task", task, "--policy_type", policy_type, "--policy_checkpoint_path", checkpoint, "--seed", str(seed),
            "--eval_rounds", str(n), "--num_envs", "1", "--step_hz", "1000", "--device", "cuda", "--enable_cameras", "--headless",
            *([] if action_horizon is None else ["--policy_action_horizon", str(action_horizon)]),
        ]
        jobs.append(
            Job(
                name=f"{name}__{start:03d}", command=command, log=ROOT / "outputs" / "logs" / f"rollout_{name}__{start:03d}.log",
                check=lambda log=logs[-1], numbers=numbers: log_problem(log, numbers, request), clean=lambda folder=folder: shutil.rmtree(folder, ignore_errors=True),
                limit_s=limit_s, busy=lambda folder=folder: bool(started_elsewhere("--trace_dir", str(folder))),
            )
        )
    if dry_run:
        for job in jobs:
            print(shlex.join(job.command))
        return {}
    folders = {f"{name}__{log.parent.name.removeprefix('shard_')}": log.parent for log in logs}
    result = run_queue(jobs, workers, gate=gate, on_done=None if on_done is None else lambda shard: on_done(folders[shard]))
    failed = {k: v for k, v in result.items() if v != "ok"}
    if failed:
        print(json.dumps({"evaluation": name, "failed_shards": failed}), flush=True)
        return None
    target = ROOT / "outputs" / "rollout" / f"{name}.jsonl"
    merge_logs(logs, target)
    summary = summarize(target)
    print(json.dumps(summary), flush=True)
    return summary


def summarize(log: Path) -> dict:
    """Success rate of the finished episodes with its 95 % interval; for the spill-safe task also the rate of reaching the goal at all."""
    runs = [r for r in read_records(log) or [] if r.get("type") == "episode" and r["status"] != "aborted"]

    def share(k: int) -> dict:
        return {"rate": round(k / len(runs), 4) if runs else None, "wilson95": [round(v, 4) for v in wilson(k, len(runs))]}

    successes = sum(e["status"] == "succeeded" for e in runs)
    summary = {"evaluation": log.stem, "success": successes, "episodes": len(runs), **share(successes)}
    goals = [goal_reached(e) for e in runs]
    if any(g is not None for g in goals):
        summary["goal_reached"] = {"episodes": goals.count(True), **share(goals.count(True))}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of the evaluation, used for the joined log and the traces")
    parser.add_argument("--task", required=True, help="evaluation file or task id")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy_type", default="lerobot-act")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first_episode", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action_horizon", type=int, default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max_videos", type=int, default=None, help="videos per shard (default: all)")
    parser.add_argument("--sim", default=os.environ.get("SIM_PREFIX", ""), help="command that enters the simulator environment")
    parser.add_argument("--limit_s", type=float, default=18000.0)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    return 0 if evaluate(**vars(args)) is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
