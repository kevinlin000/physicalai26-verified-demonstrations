"""Record datasets from their configurations, in chunks that run side by side.

    python scripts/experiments/record_dataset.py configs/datasets/<name>.json [<name>.json ...] --workers 3

Chunk k runs ``scripts/datagen/generate.py`` with one environment and the seed
``seed + k`` of the configuration, so the dataset does not depend on the number of
workers, and a crashed chunk can be recorded again. Every chunk is a dataset of its own,
``datasets/<user>/<name>__<k>``; ``merge_chunks.py`` joins them.

With several configurations the chunks take turns (chunk 0 of each, then chunk 1, ...).
``--first_chunk`` and ``--chunks`` record a part of a dataset, for example to look at the
first 25 attempts before the rest is recorded, or on two machines.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results import code_sha256, read_records  # noqa: E402
from run_queue import Gate, Job, run_queue, started_elsewhere  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHUNK = 25
"""Attempts per chunk. Chunk k has the seed ``seed + k``, so this number is part of what a dataset is."""


def read_attempts(path: Path) -> list[dict]:
    return [r for r in read_records(path) or [] if r.get("type") == "attempt"]


def read_config(path: Path) -> dict:
    """A dataset configuration without its comments."""
    return {k: v for k, v in json.loads(path.read_text()).items() if k != "comment"}


def expected_chunks(path: Path, chunk_size: int = CHUNK) -> list[tuple[dict, int, int]]:
    """(configuration, seed, attempts) of every chunk of a dataset."""
    config = read_config(path)
    attempts, seed = int(config["attempts"]), int(config["seed"])
    return [(config, seed + k, min(chunk_size, attempts - k * chunk_size)) for k in range(-(-attempts // chunk_size))]


def header_problem(header: dict, config: dict, seed: int, attempts: int, unmarked_as: str = "") -> str | None:
    """None when an attempt log was written for this chunk of this configuration.

    The logs of the first recordings (22 December) name the file of their configuration but do not hold its content. They
    are accepted only when ``unmarked_as`` gives the name of the configuration.
    """
    wanted = {"task": config["task"], "seed": seed, "attempts": attempts, "strict": bool(config.get("strict", False)), "config": config}
    if "config" not in header and unmarked_as:
        del wanted["config"]
        header, wanted["data_config"] = {**header, "data_config": Path(header.get("data_config") or "").stem}, unmarked_as
    if "demonstrator" in header:  # who really recorded it: the command line can choose another one than the configuration
        wanted["demonstrator"] = config.get("expert")
    different = [k for k, v in wanted.items() if header.get(k) != v]
    return f"it was recorded with another {', '.join(different)}" if different else None


def chunk_problem(dataset: Path, log: Path, config: dict, seed: int, attempts: int) -> str | None:
    """None when all attempts of this configuration were made and every accepted one is in the dataset."""
    records = read_records(log)
    if not records:
        return f"{log.name} is missing, empty or cut off"
    problem = header_problem(records[0], config, seed, attempts)
    if problem:
        return f"{log.name}: {problem}"
    made = [r for r in records if r.get("type") == "attempt"]
    if len(made) != attempts:
        return f"{len(made)} of {attempts} attempts in {log.name}"
    accepted = sum(r["accepted"] for r in made)
    info = dataset / "meta" / "info.json"
    saved = json.loads(info.read_text())["total_episodes"] if info.is_file() else 0
    if saved != accepted:
        return f"{accepted} attempts were accepted but {dataset.name} has {saved} episodes"
    if saved and not list((dataset / "meta" / "episodes").glob("**/*.parquet")):
        return f"{dataset.name} was not finalized"
    return None


def config_jobs(
    path: Path, user: str = "local", sim: str = "", chunk_size: int = CHUNK, first_chunk: int = 0, chunks: int | None = None, limit_s: float = 18000.0
) -> list[Job]:
    """The chunks of one configuration that are not complete yet."""
    name, wanted = path.stem, expected_chunks(path, chunk_size)
    last = len(wanted) if chunks is None else min(len(wanted), first_chunk + chunks)
    jobs = []
    for k in range(first_chunk, last):
        config, seed, n = wanted[k]
        repo_id = f"{user}/{name}__{k:03d}"
        dataset, log = ROOT / "datasets" / repo_id, ROOT / "outputs" / "attempts" / f"{name}__{k:03d}.jsonl"
        if chunk_problem(dataset, log, config, seed, n) is None:
            print(f"{repo_id}: already complete")
            continue
        command = [
            *shlex.split(sim), "python", "scripts/datagen/generate.py", "--data_config", str(path),
            "--seed", str(seed), "--num_demos", str(n), "--num_envs", "1", "--step_hz", "1000",
            "--device", "cuda", "--enable_cameras", "--headless",
            "--record", "--use_lerobot_recorder", "--lerobot_dataset_repo_id", repo_id, "--attempt_log", str(log),
        ]

        def clean(dataset=dataset, log=log) -> None:
            shutil.rmtree(dataset, ignore_errors=True)
            log.unlink(missing_ok=True)

        jobs.append(
            Job(
                name=f"{name}__{k:03d}",
                command=command,
                log=ROOT / "outputs" / "logs" / f"record_{name}__{k:03d}.log",
                check=lambda args=(dataset, log, config, seed, n): chunk_problem(*args),
                clean=clean,
                limit_s=limit_s,
                env={"CODE_SHA256": code_sha256(ROOT) or ""},  # written into the attempt log, for information
                busy=lambda log=log: bool(started_elsewhere("--attempt_log", str(log))),
            )
        )
    return jobs


def record(paths: list[Path], workers: int, gate: Gate | None = None, on_done: Callable[[str], None] | None = None, **options) -> bool:
    """Record all missing chunks; the configurations take turns. Returns whether every chunk is complete.

    ``on_done`` is called with the name of every chunk that was recorded.
    """
    jobs = [job for turn in zip_longest(*(config_jobs(path, **options) for path in paths)) for job in turn if job is not None]
    result = run_queue(jobs, workers, gate=gate, on_done=on_done)
    for path in paths:
        made = [r for log in sorted((ROOT / "outputs" / "attempts").glob(f"{path.stem}__*.jsonl")) for r in read_attempts(log)]
        failed = {k: v for k, v in result.items() if v != "ok" and k.startswith(f"{path.stem}__")}
        print(json.dumps({"dataset": path.stem, "attempts": len(made), "accepted": sum(r["accepted"] for r in made), "failed_chunks": failed}), flush=True)
    return all(v == "ok" for v in result.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--chunk_size", type=int, default=CHUNK, help="attempts per chunk; another number gives other episodes")
    parser.add_argument("--first_chunk", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=None, help="number of chunks (default: all that are left)")
    parser.add_argument("--user", default=os.environ.get("HF_USER", "local"))
    parser.add_argument("--sim", default=os.environ.get("SIM_PREFIX", ""), help="command that enters the simulator environment")
    parser.add_argument("--limit_s", type=float, default=18000.0, help="time limit of one chunk")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    options = {k: getattr(args, k) for k in ("user", "sim", "chunk_size", "first_chunk", "chunks", "limit_s")}
    if args.dry_run:
        for path in args.configs:
            for job in config_jobs(path, **options):
                print(shlex.join(job.command))
        return 0
    os.chdir(ROOT)
    return 0 if record(args.configs, args.workers, **options) else 1


if __name__ == "__main__":
    raise SystemExit(main())
