"""Run an experiment plan: record datasets, check them, train policies, evaluate them.

    python scripts/experiments/run_plan.py configs/plans/entry.json [--only <policy>,<policy>] [--status]

A plan lists datasets and policies:

    {"specs": "my_specs/cup_stacking",
     "datasets": [{"name": "cup_v2", "from": ["cup_wide_paced", "cup_wide_paced_2"]}],
     "policies": [{"name": "act_cup_v2", "dataset": "cup_v2",
                   "evaluations": [{"name": "official", "task": "eval/cup_stacking_eval.py", "episodes": 100}]}]}

A dataset without ``from`` is recorded from ``configs/datasets/<name>.json``; with ``from`` it joins several of them. A
dataset can name its own ``specs`` folder. With ``"after": {"policy": "act_smoke", "check": "tools/check_desk_smoke.py"}``
it is recorded only when the script accepts the results of that policy. When the policy belongs to the plan, its evaluations
are waited for and have to succeed first. ``"fresh_code": true`` (a dataset or a policy) discards its results when the
simulator's code has changed since; a smoke test of the old code says nothing about the new one.

``{"include": ["entry_2", "advanced"], "order": [<every policy>]}`` joins other plans, so that one machine can work on both.
With ``"partial": true`` the policies that ``order`` does not name are left out; the datasets all stay, or with ``"needed_datasets": true``
only those of the policies. ``"recording_first": true`` holds evaluations back while something is being recorded.

Three lanes run side by side: one records, joins and checks the datasets, one trains each policy as soon as its dataset
is complete, and one evaluates each policy as soon as it is trained and compares the rollouts with the dataset. They
share the GPU memory through a budget.

What is complete is skipped, so a plan that was interrupted goes on where it stopped. A result counts as complete only when
it answers the present request: same configuration, seed, data and checkpoint (``results.py``). A runner can also be
replaced while it works (kill -9 ends only the runner): the new one takes over the recordings, the training and the
evaluations that are still running, if its plan has them, and ends the others. Results:

    datasets/<user>/<name>/               the joined dataset
    stores/<name>/                        its verification store, with verify.txt and verify.json
    outputs/policies/<policy>/            the checkpoint, its loss curve (metrics.csv) and what it was trained on (policy.json)
    outputs/rollout/<policy>__<eval>.jsonl, outputs/traces/<policy>__<eval>/, outputs/compare/<policy>__<eval>.txt
    outputs/plans/<plan>.jsonl            what was done when, and how long it took

``--train_only`` is for a machine whose GPU cannot run the simulator: it joins the recorded chunks and trains the policies,
``--trainings`` at a time. The evaluations follow on another machine with the same command without this option.

``SIM_PREFIX`` and ``GEN_PREFIX`` are the commands that enter the simulator and the general environment.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_policy import evaluate, log_problem, make_request, summarize  # noqa: E402
from record_dataset import config_jobs, expected_chunks, header_problem, read_attempts, record  # noqa: E402
from results import code_sha256, dataset_fingerprint, is_current, mark, read_records, sha256  # noqa: E402
from run_queue import Gate, _stop, started_elsewhere  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Stopped(Exception):
    pass


def alive(process: int) -> bool:
    """Whether a process still runs. One that has ended but that nobody has asked for its exit code (a zombie) holds no memory."""
    try:
        return (Path("/proc") / str(process) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def compared(report: Path) -> bool:
    """Whether this comparison was made. A store that refuses its dataset writes a report too, one that only holds the error."""
    return report.with_suffix(".json").is_file() and not (report.is_file() and "changed after it entered the store" in report.read_text(errors="replace"))


class Budget:
    """GPU memory (MiB) and simulator processes, shared by the recorders, the evaluations and the training."""

    def __init__(self, total: int, sim: int, train: int, rollout: int | None = None, processes: int = 99):
        self.total, self.train, self.processes = total, train, processes
        self.size = {"record": sim, "evaluate": rollout or sim}
        """Memory of one simulator process."""
        self.running = {"record": 0, "evaluate": 0}
        self.training_runs = 0
        self.training_next = False
        """A training runs or is about to: the simulator processes leave ``train`` MiB to it."""
        self.training_waits = False
        """The training waits for memory. It decides how long the plan takes, so no simulator process starts before it."""
        self.data_missing = False
        """The next training waits for its dataset: recording goes first, no new evaluation process starts."""
        self.recording_waits = False
        """The recording itself waits for an evaluation (``after``), so evaluations may start all the same."""
        self.recording_first = False
        """The plan wants this, and something is being recorded: no new evaluation process starts."""
        self.stopped = False
        self.outside: Callable[[], int] = lambda: 0
        """Memory of the processes that an earlier runner started and that are still at work."""
        self.outside_trains: Callable[[], bool] = lambda: False
        """Whether one of them is a training. Its memory is in ``outside``, so nothing has to be kept free for a training meanwhile."""
        self.changed = threading.Condition()

    @property
    def used(self) -> int:
        return sum(self.running[k] * self.size[k] for k in self.size) + self.train * self.training_runs + self.outside()

    def take(self, kind: str) -> bool:
        """Whether one more simulator process may start; if so, its memory is taken."""
        with self.changed:
            if self.stopped:
                raise Stopped
            if self.training_waits or sum(self.running.values()) >= self.processes:
                return False
            if kind == "evaluate" and (self.data_missing or self.recording_first) and not self.recording_waits:
                return False
            reserved = self.train if self.training_next and not self.training_runs and not self.outside_trains() else 0
            if self.used + reserved + self.size[kind] > self.total:
                return False
            self.running[kind] += 1
            return True

    def give(self, kind: str) -> None:
        with self.changed:
            self.running[kind] -= 1
            self.changed.notify_all()

    def gate(self, kind: str) -> Gate:
        budget = self

        class SharedGate(Gate):
            def take(self) -> bool:
                return budget.take(kind)

            def give(self) -> None:
                budget.give(kind)

            def poll(self) -> None:
                if budget.stopped:
                    raise Stopped

        return SharedGate()

    @contextmanager
    def training(self):
        """Waits until the memory for a training is free and holds it."""
        with self.changed:
            self.training_waits = True
            try:
                while self.used + self.train > self.total:
                    if self.stopped:
                        raise Stopped
                    self.changed.wait(timeout=5.0)
            finally:
                self.training_waits = False
            self.training_runs += 1
        try:
            yield
        finally:
            with self.changed:
                self.training_runs -= 1
                self.changed.notify_all()


UNMARKED = "accept_unmarked_results"
"""The runner of 22 December did not write down what a result was made from. Only a plan that says so uses such results."""


def load_plan(path: Path) -> dict:
    """The content of a plan file. One with ``include`` joins the plans next to it; its ``order`` names all their policies."""
    data = json.loads(path.read_text())
    if "include" not in data:
        return data
    parts = [load_plan(path.with_name(f"{name}.json")) for name in data["include"]]
    joined: dict[str, list[dict]] = {}
    for kind in ("datasets", "policies"):  # what a plan says about all its entries goes with the entry: the plans must not change each other
        joined[kind] = [
            {**({"specs": part["specs"]} if kind == "datasets" else {}), UNMARKED: part.get(UNMARKED, False), **entry} for part in parts for entry in part.get(kind, [])
        ]
    names, order = [p["name"] for p in joined["policies"]], data["order"]
    if len(set(names)) != len(names) or len(set(order)) != len(order) or set(order) - set(names) or (len(order) != len(names) and not data.get("partial")):
        raise ValueError(f"{path}: order must name every policy of {data['include']} once")
    policies = [joined["policies"][names.index(n)] for n in order]
    needed = {p["dataset"] for p in policies} if data.get("needed_datasets") else {d["name"] for d in joined["datasets"]}
    return {**data, "specs": None, "datasets": [d for d in joined["datasets"] if d["name"] in needed], "policies": policies}


class Plan:
    poll_s = 5.0
    """Seconds between two looks at whether another machine's policy has arrived."""

    def __init__(self, path: Path, args, budget: Budget):
        self.name, self.args, self.budget = path.stem, args, budget
        self.data = load_plan(path)
        self.events = ROOT / "outputs" / "plans" / f"{self.name}.jsonl"
        self.state: dict[tuple[str, str], str] = {}
        """("dataset", "policy", "evaluation" or "evaluations", name) -> ok, failed or stopped, once a lane has finished with it."""
        self.state_changed = threading.Condition()
        self.writing = threading.Lock()
        self.comparing = threading.Lock()
        self.adopted: set[str] = set()  # trace folders of the evaluations that an earlier runner had started
        if args.only:  # a part of the plan: these policies and the datasets they need
            chosen = args.only.split(",")
            unknown = set(chosen) - {p["name"] for p in self.data.get("policies", [])}
            if unknown:
                raise ValueError(f"{path} has no policy {sorted(unknown)}")
            self.data["policies"] = [p for p in self.data["policies"] if p["name"] in chosen]
            needed = {p["dataset"] for p in self.data["policies"]}
            self.data["datasets"] = [d for d in self.data["datasets"] if d["name"] in needed]
        names = {d["name"] for d in self.data["datasets"]}
        if len(names) != len(self.data["datasets"]):
            raise ValueError(f"{path}: two datasets have the same name")
        for policy in self.data.get("policies", []):
            if policy["dataset"] not in names:
                raise ValueError(f"{path}: policy '{policy['name']}' uses the unknown dataset '{policy['dataset']}'")

    # ---- What an earlier runner left -----------------------------------------------

    def take_over(self) -> None:
        """Find the processes of a runner that this one replaces: end those that the plan does not have, count the memory of the others."""
        traces, kinds = ROOT / "outputs" / "traces", {"train": "--name", "evaluate": "--trace_dir", "record": "--attempt_log"}
        wanted = {
            "train": {p["name"] for p in self.data.get("policies", [])},
            "evaluate": {
                str(traces / f"{p['name']}__{e['name']}" / f"shard_{start:03d}") for p in self.data.get("policies", []) for e in p.get("evaluations", [])
                for start in range(e.get("first_episode", 0), e.get("first_episode", 0) + e.get("episodes", 100), 25)
            },
            "record": {
                str(ROOT / "outputs" / "attempts" / f"{n}__{k:03d}.jsonl") for d in self.data["datasets"] for n in d.get("from", [d["name"]])
                for k in range(len(expected_chunks(ROOT / "configs" / "datasets" / f"{n}.json")))
            },
        }
        scripts = {"train": "train_policy.py", "evaluate": "rollout_traced.py", "record": "generate.py"}
        left: dict[tuple[str, str], list[int]] = {}
        for entry in Path("/proc").glob("[0-9]*"):
            try:
                words = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            except OSError:
                continue
            for kind, option in kinds.items():
                if option in words[:-1] and any(w.endswith(scripts[kind]) for w in words[:4]):
                    value = words[words.index(option) + 1]
                    if int(entry.name) in started_elsewhere(option, value):
                        left.setdefault((kind, value), []).append(int(entry.name))
        for (kind, value), processes in list(left.items()):
            if value in wanted[kind]:
                self.log(Path(value).parent.name + "/" + Path(value).name if kind == "evaluate" else Path(value).stem, "taken over", kind=kind)
                if kind == "evaluate":
                    self.adopted.add(value)
                continue
            for process in processes:
                try:
                    os.killpg(os.getpgid(process), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            self.log(value, "ended: not in this plan", kind=kind)
            del left[kind, value]
        size = {**self.budget.size, "train": self.budget.train}

        def memory() -> int:
            for key, processes in list(left.items()):
                if not any(alive(p) for p in processes):
                    left.pop(key, None)
            return sum(size[kind] for kind, _ in left)

        self.budget.outside = memory
        self.budget.outside_trains = lambda: memory() > 0 and any(kind == "train" for kind, _ in left)

    def drop_outdated(self) -> None:
        """Remove the results of the ``fresh_code`` entries when they were made with other code."""
        code = {"code_sha256": code_sha256(ROOT)}
        out = ROOT / "outputs"
        for entry in [*self.data["datasets"], *self.data.get("policies", [])]:
            name = entry["name"]
            marker = out / "plans" / f"code_{name}.json"
            if not entry.get("fresh_code") or is_current(marker, code):
                continue
            if "dataset" in entry:
                paths = [out / "train" / name, out / "train" / f"{name}.request.json", out / "policies" / name,
                         *out.glob(f"traces/{name}__*"), *out.glob(f"rollout/{name}__*"), *out.glob(f"compare/{name}__*")]
            else:
                parts = entry.get("from", [name])
                paths = [self.dataset_folder(name), out / "attempts" / f"{name}.jsonl", ROOT / "stores" / name,
                         *(p for n in parts for p in (*self.dataset_folder(n).parent.glob(f"{n}__*"), *out.glob(f"attempts/{n}__*.jsonl")))]
            there = [p for p in paths if p.exists()]
            for path in there:
                shutil.rmtree(path) if path.is_dir() else path.unlink()
            if there:
                self.log(name, "discarded: made with other code", files=len(there))
            mark(marker, code)

    # ---- Small helpers --------------------------------------------------------

    def log(self, item: str, state: str, **more) -> None:
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "item": item, "state": state, **more}
        self.events.parent.mkdir(parents=True, exist_ok=True)
        with self.writing, self.events.open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {item}: {state}" + (f" {json.dumps(more)}" if more else ""), flush=True)

    def ready(self, path: Path) -> None:
        """Tell the launcher that this file or folder is complete and can be copied away (``READY_FILE``)."""
        if os.environ.get("READY_FILE"):
            with self.writing, open(os.environ["READY_FILE"], "a") as file:
                file.write(f"{path.relative_to(ROOT)}\n")

    def chunk_ready(self, chunk: str) -> None:
        """Recorded chunks are copied away too: when the machine is lost, or in the next part of the plan, a dataset is joined from them."""
        self.ready(self.dataset_folder(chunk))
        self.ready(ROOT / "outputs" / "attempts" / f"{chunk}.jsonl")

    def general(self, name: str, command: list[str], output: Path | None = None) -> int:
        """Run a command in the general environment; its output goes to ``outputs/logs/<name>.log`` (or ``output``)."""
        log = output or ROOT / "outputs" / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("wb" if output else "ab") as file:
            process = subprocess.Popen(
                [*shlex.split(self.args.gen), *command], stdout=file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
            )
            while process.poll() is None:
                if self.budget.stopped:
                    _stop(process)
                    raise Stopped
                time.sleep(1.0)
        return process.returncode

    # ---- Lane 1: datasets ------------------------------------------------------

    def dataset_folder(self, name: str) -> Path:
        return ROOT / "datasets" / self.args.user / name

    def dataset_complete(self, entry: dict) -> bool:
        """Joined from the chunks of the present configurations, with every accepted attempt."""
        folder, log = self.dataset_folder(entry["name"]), ROOT / "outputs" / "attempts" / f"{entry['name']}.jsonl"
        info, records = folder / "meta" / "info.json", read_records(log)
        if not (info.is_file() and (folder / "meta" / "chunks.json").is_file() and records):
            return False
        wanted = [(n, f"{n}__{k:03d}", *c) for n in entry.get("from", [entry["name"]]) for k, c in enumerate(expected_chunks(ROOT / "configs" / "datasets" / f"{n}.json"))]
        parts: list[tuple[dict, list[dict]]] = []  # the joined log holds the logs of the chunks one after the other, each with its header
        for r in records:
            if r.get("type") == "header":
                parts.append((r, []))
            elif parts:
                parts[-1][1].append(r)
        if len(parts) != len(wanted):
            return False
        for (header, made), (name, _, config, seed, attempts) in zip(parts, wanted):
            if header_problem(header, config, seed, attempts, name if self.unmarked_ok(entry) else "") or sorted(r["attempt"] for r in made) != list(range(attempts)):
                return False
        used = [chunk for (_, chunk, *_), (_, made) in zip(wanted, parts) if any(r["accepted"] for r in made)]
        if json.loads((folder / "meta" / "chunks.json").read_text()) != used:
            return False
        return json.loads(info.read_text())["total_episodes"] == sum(r["accepted"] for _, made in parts for r in made)

    def allow(self, entry: dict) -> None:
        """Let the script of ``after`` judge the results that this dataset depends on; raises when it does not accept them.

        When the policy belongs to this plan, its evaluations are waited for and all of them have to be there. Otherwise the script
        judges what an earlier plan or another machine has left; without results it refuses.
        """
        after = entry.get("after")
        if after is None:
            return
        if after["policy"] in {p["name"] for p in self.data.get("policies", [])}:
            self.budget.recording_waits = True
            try:
                state = self.wait_for("evaluations", after["policy"])
            finally:
                self.budget.recording_waits = False
            if state == "stopped":
                raise Stopped
            if state != "ok":
                raise RuntimeError(f"{after['policy']} was not evaluated completely, so {after['check']} cannot judge it")
        log = ROOT / "outputs" / "logs" / f"{Path(after['check']).stem}.txt"
        code = self.general(log.stem, ["python", after["check"]], output=log)
        self.ready(log)
        if code:
            raise RuntimeError(f"{after['check']} does not accept the results of {after['policy']}; see {log.relative_to(ROOT)}")

    def make_dataset(self, entry: dict) -> None:
        name, sources = entry["name"], entry.get("from", [entry["name"]])
        started, there = time.time(), self.dataset_complete(entry)
        if not there:
            if not self.args.train_only:
                self.allow(entry)
            configs = [ROOT / "configs" / "datasets" / f"{n}.json" for n in sources]
            if self.args.train_only and any(config_jobs(c, user=self.args.user) for c in configs):
                raise RuntimeError("chunks are missing, and --train_only does not record")
            self.log(name, "recording")
            self.budget.recording_first = bool(self.data.get("recording_first"))
            try:
                complete = record(configs, self.args.workers, gate=self.budget.gate("record"), on_done=self.chunk_ready, user=self.args.user, sim=self.args.sim)
            finally:
                self.budget.recording_first = False
            if not complete:
                raise RuntimeError("some chunks failed twice; see outputs/logs/record_*.log")
            code = self.general(f"merge_{name}", ["python", "scripts/experiments/merge_chunks.py", name, *(["--from", *sources] if "from" in entry else [])])
            if code or not self.dataset_complete(entry):
                raise RuntimeError(f"joining the chunks failed (exit code {code}); see outputs/logs/merge_{name}.log")
        try:
            self.check_dataset(name)
        except RuntimeError as error:  # the check can be repeated later; the training need not wait for it
            self.log(name, "check FAILED", problem=str(error))
        accepted = [r["accepted"] for r in read_attempts(ROOT / "outputs" / "attempts" / f"{name}.jsonl")]
        self.log(name, "complete", attempts=len(accepted), episodes=sum(accepted), seconds=round(time.time() - started))
        joined_now = [] if there else [self.dataset_folder(name), ROOT / "outputs" / "attempts" / f"{name}.jsonl"]
        for path in (*joined_now, ROOT / "stores" / name):
            if path.exists():
                self.ready(path)

    def specs(self, dataset: str) -> list[str]:
        folder = next(d for d in self.data["datasets"] if d["name"] == dataset).get("specs", self.data["specs"])
        return sorted(str(p.relative_to(ROOT)) for p in (ROOT / folder).glob("*.ttl"))

    def check_request(self, name: str) -> dict:
        """What a verification or a comparison answers: this dataset and these specs."""
        return {"dataset": dataset_fingerprint(self.dataset_folder(name)), "specs": {s: sha256(ROOT / s) for s in self.specs(name)}}

    def check_complete(self, name: str) -> bool:
        store = ROOT / "stores" / name
        return (store / "verify.json").is_file() and is_current(store / "request.json", self.check_request(name))

    def check_dataset(self, name: str) -> None:
        store, specs = ROOT / "stores" / name, self.specs(name)
        if self.check_complete(name):
            return
        (store / "verify.json").unlink(missing_ok=True)
        code = self.general(f"ingest_{name}", ["python", "scripts/store.py", "ingest", "--dataset", str(self.dataset_folder(name))])
        if code:
            raise RuntimeError(f"ingest failed; see outputs/logs/ingest_{name}.log")
        command = ["python", "scripts/store.py", "verify", "--store", str(store), "--spec", *specs, "--format", "text", "--json", str(store / "verify.json")]
        code = self.general(f"verify_{name}", command, output=store / "verify.txt")  # 1 = a spec is not met: a result, not an error
        if not (store / "verify.json").is_file():
            raise RuntimeError(f"verify wrote no result (exit code {code}); see {store / 'verify.txt'}")
        mark(store / "request.json", self.check_request(name))
        self.log(name, "checked", specs_met=code == 0)

    # ---- Lane 2: training -------------------------------------------------------

    def policy_request(self, policy: dict) -> dict:
        """What a policy is trained from."""
        config = {k: v for k, v in json.loads((ROOT / self.training_config(policy)).read_text()).items() if k != "comment"}
        return {
            "dataset": policy["dataset"], "dataset_fingerprint": dataset_fingerprint(self.dataset_folder(policy["dataset"])), "config": config,
            "steps": self.steps(policy), "seed": policy.get("seed", config["seed"]), "episodes": policy.get("episodes"),
        }

    def policy_complete(self, policy: dict) -> bool:
        folder = ROOT / "outputs" / "policies" / policy["name"]
        if not ((folder / "model.safetensors").is_file() and (folder / "policy.json").is_file()):
            return False
        request = self.policy_request(policy)
        if (folder / "request.json").is_file():
            return is_current(folder / "request.json", request)
        if not self.unmarked_ok(policy) or self.training_config(policy) != "configs/training/act.json":
            return False
        card = json.loads((folder / "policy.json").read_text())  # the first trainings have only this; it names seed and episodes when they are not the usual ones
        return (card["dataset"], card["steps"], card.get("seed", 1000), card.get("episodes")) == tuple(request[k] for k in ("dataset", "steps", "seed", "episodes"))

    def unmarked_ok(self, entry: dict) -> bool:
        return bool(entry.get(UNMARKED, self.data.get(UNMARKED, False)))

    def steps(self, policy: dict) -> int:
        return int(policy.get("steps") or json.loads((ROOT / self.training_config(policy)).read_text())["steps"])

    def training_config(self, policy: dict) -> str:
        return policy.get("config", "configs/training/act.json")

    def train(self, policy: dict) -> None:
        name, started = policy["name"], time.time()
        command = ["python", "scripts/experiments/train_policy.py", "--name", name, "--dataset", policy["dataset"], "--config",
                   self.training_config(policy), "--steps", str(self.steps(policy)), "--user", self.args.user]
        if "seed" in policy:
            command += ["--seed", str(policy["seed"])]
        if self.args.train_only:  # they share the CPU cores, which decode the videos
            command += ["--num_workers", str(max(2, min(10, ((os.cpu_count() or 4) - 1) // self.args.trainings)))]
        if "episodes" in policy:  # train on a part of the dataset
            command += ["--", f"--dataset.episodes={json.dumps(policy['episodes'])}"]
        run, request = ROOT / "outputs" / "train" / name, self.policy_request(policy)
        marker = run.with_name(f"{name}.request.json")
        if run.exists() and not is_current(marker, request):
            raise RuntimeError(f"{run.relative_to(ROOT)} holds a training from another request; move it away or give the policy another name")
        saved = run / "checkpoints" / "last" / "training_state" / "training_step.json"

        def trained() -> int:
            return json.loads(saved.read_text())["step"] if saved.is_file() else 0

        taken_over = False
        while started_elsewhere("--name", name):  # its memory is counted by ``Budget.outside``
            if not taken_over:
                self.log(name, "waiting for the training that another runner started")
            taken_over = True
            if self.budget.stopped:
                raise Stopped
            time.sleep(5.0)
        done = trained() if taken_over else 0
        if done < self.steps(policy):
            mark(marker, request)
            self.log(name, "training", dataset=policy["dataset"], steps=self.steps(policy))
            with self.budget.training():
                for attempt in (1, 2):
                    code = self.general(f"train_{name}", command)
                    done = trained()
                    if done >= self.steps(policy):
                        break
                    self.log(name, f"training stopped at step {done} (exit code {code})", attempt=attempt)
                else:
                    raise RuntimeError(f"training failed twice; see outputs/logs/train_{name}.log")
        seconds = round(time.time() - started)
        if taken_over:  # the clock of this runner started later than the training
            seconds = round(float((run / "metrics.csv").read_text().split()[-1].rsplit(",", 1)[1]))
        target = ROOT / "outputs" / "policies" / name
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(run / "checkpoints" / "last" / "pretrained_model", target)
        # rollout.py removes these training-only fields from the checkpoint it loads. Several processes load this one at the same time,
        # so it is done here, once, in the same way.
        config = json.loads((target / "config.json").read_text())
        config = {k: v for k, v in config.items() if k not in ("use_peft", "resize_shape", "crop_ratio", "compile_model", "compile_mode")}
        (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        shutil.copy(run / "metrics.csv", target / "metrics.csv")
        card = {"policy": name, "dataset": policy["dataset"], "steps": done, "seconds": seconds, "gpu": self.args.gpu, **{k: policy[k] for k in ("seed", "episodes") if k in policy}}
        (target / "policy.json").write_text(json.dumps(card, indent=1) + "\n")
        mark(target / "request.json", request)
        self.log(name, "trained", steps=done, seconds=card["seconds"])
        self.ready(target)

    # ---- Lane 3: evaluation -----------------------------------------------------

    def evaluation_complete(self, policy: dict, evaluation: dict) -> bool:
        checkpoint = str(Path("outputs") / "policies" / policy["name"])
        request = make_request(evaluation["task"], evaluation.get("seed", 42), checkpoint, "lerobot-act", evaluation.get("action_horizon"))
        first = evaluation.get("first_episode", 0)
        log = ROOT / "outputs" / "rollout" / f"{policy['name']}__{evaluation['name']}.jsonl"
        return log_problem(log, range(first, first + evaluation.get("episodes", 100)), request, self.unmarked_ok(policy)) is None

    def comparison(self, policy: dict, name: str) -> tuple[Path, Path, dict]:
        """The report that compares the rollouts ``name`` with the dataset, the file that says what it answers, and what it should answer."""
        report = ROOT / "outputs" / "compare" / f"{name}.txt"
        return report, report.with_name(f"{name}.request.json"), {"log": sha256(ROOT / "outputs" / "rollout" / f"{name}.jsonl"), **self.check_request(policy["dataset"])}

    def evaluate(self, policy: dict, evaluation: dict) -> None:
        name = f"{policy['name']}__{evaluation['name']}"
        log = ROOT / "outputs" / "rollout" / f"{name}.jsonl"
        options = {k: evaluation[k] for k in ("task", "episodes", "seed", "action_horizon", "first_episode", "max_videos") if k in evaluation}
        started = time.time()
        checkpoint = str((ROOT / "outputs" / "policies" / policy["name"]).relative_to(ROOT))
        if self.evaluation_complete(policy, evaluation):
            summary = summarize(log)
        else:
            self.log(name, "evaluating")
            summary = evaluate(
                name=name, checkpoint=checkpoint, workers=self.args.workers, sim=self.args.sim, gate=self.budget.gate("evaluate"), on_done=self.ready, **options
            )
            if summary is None:
                raise RuntimeError(f"evaluation {name} failed; see outputs/logs/rollout_{name}__*.log")
            # A shard that was taken over and ended before its turn was found complete: nobody has announced it yet.
            for folder in sorted(Path(f) for f in self.adopted if Path(f).parent.name == name):
                self.ready(folder)
        report, marker, request = self.comparison(policy, name)
        if not (compared(report) and is_current(marker, request)):
            report.with_suffix(".json").unlink(missing_ok=True)
            command = ["python", "scripts/store.py", "compare", "--store", f"stores/{policy['dataset']}", "--spec", *self.specs(policy["dataset"]), "--rollout-log", str(log),
                       "--format", "text", "--json", str(report.with_suffix(".json"))]
            with self.comparing:
                self.general(f"compare_{name}", command, output=report)
                if not compared(report):
                    # The dataset was downloaded again, so its files have other modification times than the store knows: read it again.
                    (ROOT / "stores" / policy["dataset"] / "request.json").unlink(missing_ok=True)
                    try:
                        self.check_dataset(policy["dataset"])
                        self.general(f"compare_{name}", command, output=report)
                    except RuntimeError as error:  # the rollouts count all the same
                        self.log(name, "dataset not read again", problem=str(error))
            if compared(report):
                mark(marker, request)
            else:
                self.log(name, "comparison FAILED", problem=f"see {report.relative_to(ROOT)}")
        self.log(name, "evaluated", seconds=round(time.time() - started), **{k: v for k, v in summary.items() if k != "evaluation"})
        for path in (log, report, report.with_suffix(".json"), marker):
            if path.exists():
                self.ready(path)

    # ---- Lanes --------------------------------------------------------------------

    def finish(self, kind: str, name: str, work: Callable[[], None]) -> None:
        """Do ``work`` and tell the other lanes how it ended; a failure does not stop the other items."""
        state = "ok"
        try:
            work()
        except Stopped:
            state = "stopped"
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            self.log(name, "FAILED", problem=str(error))
            state = "failed"
        with self.state_changed:
            self.state[kind, name] = state
            self.state_changed.notify_all()

    def wait_for(self, kind: str, name: str) -> str:
        with self.state_changed:
            self.state_changed.wait_for(lambda: (kind, name) in self.state or self.budget.stopped)
            return self.state.get((kind, name), "stopped")

    def record_lane(self) -> None:
        for entry in self.data["datasets"]:
            self.finish("dataset", entry["name"], lambda entry=entry: self.make_dataset(entry))

    def train_side_by_side(self) -> None:
        """``--train_only``: several trainings share a large GPU, in the order of the plan, each as soon as its dataset is there."""

        def work(policy: dict) -> None:
            state = self.wait_for("dataset", policy["dataset"])
            if state != "ok":
                raise RuntimeError(f"dataset {policy['dataset']}: {state}")
            if not self.policy_complete(policy):
                self.train(policy)

        with ThreadPoolExecutor(max_workers=self.args.trainings) as pool:
            for policy in self.data.get("policies", []):
                pool.submit(self.finish, "policy", policy["name"], lambda policy=policy: work(policy))

    def trained_elsewhere(self, name: str) -> bool:
        """Another machine trains this policy as long as ``outputs/train/<name>.elsewhere`` exists. Whoever brings the policy removes the file;
        when it is removed and no policy is there, the training is done here."""
        return (ROOT / "outputs" / "train" / f"{name}.elsewhere").exists()

    def train_lane(self) -> None:
        later = []
        for policy in self.data.get("policies", []):
            known = ("dataset", policy["dataset"]) in self.state
            self.budget.training_next, self.budget.data_missing = known, not known
            state = self.wait_for("dataset", policy["dataset"])
            self.budget.data_missing = False

            def work(policy=policy, state=state) -> None:
                if state != "ok":
                    raise RuntimeError(f"dataset {policy['dataset']}: {state}")
                if not self.policy_complete(policy):
                    self.budget.training_next = True
                    self.train(policy)

            if state == "ok" and self.trained_elsewhere(policy["name"]) and not self.policy_complete(policy):
                self.log(policy["name"], "trained on another machine: waited for at the end")
                later.append((policy["name"], work))
                continue
            self.finish("policy", policy["name"], work)
        self.budget.training_next = False
        while later and not self.budget.stopped:
            for name, work in [item for item in later if not self.trained_elsewhere(item[0])]:
                later.remove((name, work))
                self.finish("policy", name, work)
                self.budget.training_next = False
            time.sleep(self.poll_s)

    def evaluate_lane(self) -> None:
        """The evaluations of a policy run two at a time, so that the last shard of one does not leave the GPU half empty."""
        for policy in self.data.get("policies", []):

            def work(policy=policy) -> None:
                if self.wait_for("policy", policy["name"]) != "ok":
                    return
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for evaluation in policy.get("evaluations", []):
                        name = f"{policy['name']}__{evaluation['name']}"
                        pool.submit(self.finish, "evaluation", name, lambda evaluation=evaluation: self.evaluate(policy, evaluation))
                missing = [e["name"] for e in policy.get("evaluations", []) if self.state["evaluation", f"{policy['name']}__{e['name']}"] == "failed"]
                if missing:
                    raise RuntimeError(f"evaluations without a result: {missing}")

            self.finish("evaluations", policy["name"], work)

    def status(self) -> int:
        """Print what is complete, the reports of the verification included; returns the number of missing items (with ``--train_only`` without the evaluations)."""
        missing = 0

        def line(complete: bool, kind: str, name: str, more: str = "") -> None:
            nonlocal missing
            missing += not complete
            print(f"{'ok     ' if complete else 'missing'}  {kind:8s} {name}{more}")

        for entry in self.data["datasets"]:
            name = entry["name"]
            line(self.dataset_complete(entry), "dataset", name)
            complete = self.check_complete(name)
            checks = json.loads((ROOT / "stores" / name / "verify.json").read_text())["checks"] if complete else []
            line(complete, "verify", name, "".join(f"  {Path(c['spec']).stem}: {'met' if c['passed'] else 'NOT met'}" for c in checks))
        for policy in self.data.get("policies", []):
            line(self.policy_complete(policy), "policy", policy["name"])
            for evaluation in [] if self.args.train_only else policy.get("evaluations", []):
                name = f"{policy['name']}__{evaluation['name']}"
                complete = self.evaluation_complete(policy, evaluation)
                line(complete, "rollout", name, f"  {json.dumps(summarize(ROOT / 'outputs' / 'rollout' / f'{name}.jsonl'))}" if complete else "")
                report, marker, request = self.comparison(policy, name)
                line(compared(report) and is_current(marker, request), "compare", name)
        return missing


def gpu() -> tuple[str, int]:
    """Name and memory (MiB) of the GPU."""
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        name, memory = line.splitlines()[0].rsplit(",", 1)
        return name.strip(), int(memory)
    except (OSError, IndexError, ValueError):
        return "none", 0


def main() -> int:
    name, memory = gpu()
    cores = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--only", default="", help="names of policies, separated by commas: do this part of the plan")
    parser.add_argument("--status", action="store_true", help="only print what is complete")
    parser.add_argument("--workers", type=int, default=max(1, min(memory // 4400, cores // 3 + 1)), help="simulator processes at a time")
    parser.add_argument("--memory", type=int, default=memory - 800, help="GPU memory to use (MiB)")
    parser.add_argument("--sim_memory", type=int, default=4400, help="GPU memory of one recording process (MiB)")
    parser.add_argument("--rollout_memory", type=int, default=4900, help="GPU memory of one evaluation process: simulator and policy (MiB)")
    # ACT with batch size 8 in mixed precision: 4.3 GB on a T4 (measured).
    parser.add_argument("--train_memory", type=int, default=4500, help="GPU memory of a training (MiB); ACT with batch size 8 was measured at 4041")
    parser.add_argument("--train_only", action="store_true", help="join and check the recorded datasets and train; for a machine without a simulator")
    parser.add_argument("--trainings", type=int, default=2, help="with --train_only: trainings at a time")
    parser.add_argument("--user", default=os.environ.get("HF_USER", "local"))
    parser.add_argument("--sim", default=os.environ.get("SIM_PREFIX", ""), help="command that enters the simulator environment")
    parser.add_argument("--gen", default=os.environ.get("GEN_PREFIX", ""), help="command that enters the general environment")
    args = parser.parse_args()
    args.gpu = name
    if not args.status and args.memory < max(args.sim_memory, args.rollout_memory, args.train_memory):
        raise SystemExit(f"GPU '{name}': {args.memory} MiB are not enough for a simulator process or a training (see --memory)")
    args.plan = args.plan.resolve()
    os.chdir(ROOT)
    budget = Budget(args.memory, args.sim_memory, args.train_memory, args.rollout_memory, args.workers)
    plan = Plan(args.plan, args, budget)
    if args.status:
        return 1 if plan.status() else 0

    def stop(signum, frame):
        budget.stopped = True
        with plan.state_changed:
            plan.state_changed.notify_all()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    plan.take_over()
    plan.drop_outdated()
    work = (plan.record_lane, plan.train_side_by_side) if args.train_only else (plan.record_lane, plan.train_lane, plan.evaluate_lane)
    lanes = [threading.Thread(target=lane) for lane in work]
    for lane in lanes:
        lane.start()
    while any(lane.is_alive() for lane in lanes):
        time.sleep(1.0)
    print()
    return 1 if plan.status() else 0


if __name__ == "__main__":
    raise SystemExit(main())
