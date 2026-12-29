"""Project extensions without a simulator: the route planner, the experts' paths, dataset configurations, the process queue,
the plan runner and the analysis tools. The verification axes are in ``test_project_axes.py``."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data_verification import compare_store, ingest_dataset
from data_verification.rollout_log import read_rollout_log

torch = pytest.importorskip("torch")

from project_helpers import (  # noqa: E402
    AROUND, ROOT, SIMULATOR, SPILL, carry, geometry, load, paths, run, store_cli, write_runs, write_trajectories,
)

sys.path.insert(0, str(SIMULATOR.parent))
from simulator.utils import targeted_placement  # noqa: E402

data_config = load(SIMULATOR / "datagen" / "data_config.py")
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import evaluate_policy  # noqa: E402
import record_dataset  # noqa: E402
import run_plan  # noqa: E402
import run_queue  # noqa: E402
from evaluate_policy import wilson  # noqa: E402
from rollout_logs import merge_logs  # noqa: E402

# ---- Route planner --------------------------------------------------------------------------------


def random_start(rng: random.Random, item, aside: bool = False):
    """Mug, mug yaw, coaster, item and its yaw from the recording ranges: the item beside the straight way, or beside the robot."""
    mug, coaster = (rng.uniform(0.40, 0.60), rng.uniform(0.27, 0.37)), (rng.uniform(0.40, 0.60), rng.uniform(-0.37, -0.27))
    if aside:
        place, turned = (rng.uniform(0.172, 0.180), rng.uniform(-0.12, 0.12)), rng.uniform(-0.05, 0.05)
    else:
        y, turned = rng.uniform(-0.04, 0.04), rng.uniform(-0.17, 0.17)
        place = (mug[0] + (y - mug[1]) / (coaster[1] - mug[1]) * (coaster[0] - mug[0]) + rng.uniform(-0.06, 0.06), y)
    return mug, rng.uniform(-0.40, 0.40), coaster, (item, place, turned)


@pytest.mark.parametrize("item", [i for i in geometry.ITEMS.values() if i.electronic], ids=lambda item: item.name)
def test_every_planned_route_keeps_its_distance(item) -> None:
    """600 starts from the recording ranges, each route rounded as the expert rounds it; the mug is measured with its handle."""
    rng = random.Random(7)
    worst, sides = 1.0, {"near": 0, "far": 0, "direct": 0}
    as_tensor = lambda *v: torch.tensor(v, dtype=torch.float64).squeeze(0)  # noqa: E731
    for _ in range(600):
        start, mug_yaw, goal, placed = random_start(rng, item)
        route, side = geometry.plan_around(start, goal, mug_yaw, [placed, (geometry.TOWEL, geometry.TOWEL.parked, 0.0)])
        assert side != "direct" and route[-1] == goal and all(0.27 < x < 0.74 for x, _ in route)  # up to 3 cm beyond the planner's reach
        points = torch.tensor([(*p, 0.0) for p in [start, *route]], dtype=torch.float64)
        smooth, _ = paths.resample(paths.round_corners(points, geometry.CORNER_RADIUS), 300)
        n = len(smooth)
        clear = geometry.clearance(
            smooth[:, :2], as_tensor(mug_yaw).expand(n), geometry.MUG.footprint, as_tensor(placed[1]).expand(n, 2), as_tensor(placed[2]).expand(n), item.footprint
        )
        worst, sides[side] = min(worst, float(clear.min())), sides[side] + 1
    assert worst > 0.035
    assert min(sides["near"], sides["far"]) > 150


def test_a_laptop_beside_the_robot_leaves_the_way_free() -> None:
    rng = random.Random(8)
    for _ in range(600):
        start, mug_yaw, goal, placed = random_start(rng, geometry.LAPTOP, aside=True)
        assert geometry.plan_around(start, goal, mug_yaw, [placed]) == ([goal], "direct")


def test_only_electronic_items_change_the_way() -> None:
    start, goal = (0.5, 0.32), (0.5, -0.32)
    straight = ([goal], "direct")
    way = lambda *items: geometry.plan_around(start, goal, 0.0, list(items))  # noqa: E731
    assert way() == straight
    assert way((geometry.TOWEL, (0.5, 0.0), 0.0)) == straight
    assert way((geometry.LAPTOP, geometry.LAPTOP.parked, 0.0)) == straight and way((geometry.LAPTOP, (0.2, 0.0), 0.0)) == straight
    assert way((geometry.LAPTOP, (0.56, 0.0), 0.0), (geometry.TOWEL, (0.5, 0.0), 0.0))[1] == "near"
    assert way((geometry.LAPTOP, (0.42, 0.0), 0.0))[1] == "far"
    with pytest.raises(NotImplementedError):
        way((geometry.LAPTOP, (0.5, 0.0), 0.0), (geometry.TABLET, (0.5, 0.1), 0.0))


@pytest.mark.parametrize(("room", "expected"), [(0.021, "direct"), (0.019, "far")])
def test_the_straight_way_is_free_from_two_centimetres_on(room: float, expected: str) -> None:
    beside = (0.5 - geometry.MUG.radius - geometry.LAPTOP.footprint[1] - room, 0.0)  # the lid reaches to ``room`` before the mug's side
    assert geometry.plan_around((0.5, 0.32), (0.5, -0.32), 0.0, [(geometry.LAPTOP, beside, 0.0)])[1] == expected


def test_a_start_close_to_the_device_still_gets_a_route_around_it() -> None:
    """The mug starts 1 cm from the laptop's side, inside the planner's margin."""
    start = (0.5, geometry.LAPTOP.footprint[3] + geometry.MUG.radius + 0.01)
    route, side = geometry.plan_route(start, (0.5, -0.3), 0.0, geometry.LAPTOP, (0.5, 0.0), 0.0)
    assert side in ("near", "far") and len(route) == 3


# ---- Paths of the experts --------------------------------------------------------------------------


def test_minimum_jerk_profile() -> None:
    tau = torch.linspace(0, 1, 2001, dtype=torch.float64)
    position, speed = paths.minimum_jerk(tau)
    assert (position[0], position[-1], speed[0], speed[-1]) == (0, 1, 0, 0)
    assert speed.max() == pytest.approx(1.875)
    assert torch.trapezoid(speed, tau) == pytest.approx(1.0, abs=1e-6)
    assert paths.minimum_jerk(torch.tensor([1.7]))[0] == 1.0


def test_rounded_corners_stay_near_the_corner() -> None:
    points = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float64)
    smooth = paths.round_corners(points, 0.1)
    assert torch.equal(smooth[0], points[0]) and torch.equal(smooth[-1], points[-1])
    assert torch.linalg.norm(smooth - points[2], dim=1).min() <= 0.05
    sampled, length = paths.resample(smooth, 200)
    steps = torch.linalg.norm(sampled[1:] - sampled[:-1], dim=1)
    assert 1.9 < length < 2.0 and float(steps.max()) == pytest.approx(float(steps.min()), rel=0.05)
    assert paths.resample(points[:1].repeat(3, 1), 5)[1] == 0.0


# ---- Dataset configurations ---------------------------------------------------------------------------


def test_every_configuration_and_plan_is_valid() -> None:
    configs = {p.stem: data_config.load_data_config(p) for p in sorted((ROOT / "configs" / "datasets").glob("*.json"))}
    registered = (SIMULATOR / "tasks" / "spill_safe_transfer" / "__init__.py").read_text() + (SIMULATOR / "tasks" / "cup_stacking" / "__init__.py").read_text()
    assert all(f'"{c.task}"' in registered for c in configs.values())
    seeds: dict[str, list[range]] = {}
    for name, config in configs.items():
        assert config.attempts and config.seed is not None and config.expert
        assert config.keep_failed == name.startswith("look_") and not (config.expert == "straight" and config.strict)
        seeds.setdefault(f"{config.task} {config.expert}", []).append(range(config.seed, config.seed + -(-config.attempts // 25)))
    for expert, ranges in seeds.items():  # two datasets of one expert must not contain the same episodes
        used = [s for r in ranges for s in r]
        assert len(used) == len(set(used)), expert
    for path in sorted((ROOT / "configs" / "plans").glob("*.json")):
        plan = run_plan.load_plan(path)
        names = {d["name"] for d in plan["datasets"]}
        assert all(source in configs for d in plan["datasets"] for source in d.get("from", [d["name"]]))
        assert all(p["dataset"] in names and (ROOT / e["task"]).is_file() for p in plan["policies"] for e in p["evaluations"])
        assert not any(configs[source].keep_failed for d in plan["datasets"] if d["name"] != "smoke_desk" for source in d.get("from", [d["name"]]))
        assert all((ROOT / d.get("specs", plan["specs"])).is_dir() for d in plan["datasets"])
        assert all((ROOT / d["after"]["check"]).is_file() for d in plan["datasets"] if "after" in d)


@pytest.mark.parametrize(
    ("change", "message"),
    [({"atempts": 3}, "unknown keys"), ({"objects": {"mug": {"x": [1, 0], "y": [0, 1]}}}, "is above high"),
     ({"objects": {"mug": {"x": [0, 1]}}}, "needs x and y"), ({"lights": {"rect_light": {"intensity": [1, 2]}}}, "needs intensity"), ({"task": None}, "is missing"),
     ({"strict": "false"}, "without quotes"), ({"keep_failed": "false"}, "without quotes"), ({"keep_failed": True, "strict": True}, "contradict")],
)
def test_mistakes_in_a_configuration_are_reported(tmp_path: Path, change: dict, message: str) -> None:
    data = {"task": "T", **change}
    path = tmp_path / "c.json"
    path.write_text(json.dumps({k: v for k, v in data.items() if v is not None}))
    with pytest.raises(ValueError, match=message):
        data_config.load_data_config(path)


def fake_task():
    """The parts of a task configuration that ``apply_data_config`` writes to: two objects, a light, the wording."""

    def reset_objects_apart(): ...
    def randomize_light(): ...
    def choose_object_references(): ...

    still = {"x": (0, 0), "y": (0, 0), "z": (0.0, 0.0)}
    apart = SimpleNamespace(func=reset_objects_apart, params={"pose_ranges": {"cup": dict(still), "saucer": dict(still)}, "min_distance": 0.1, "max_retries": 20})
    light = SimpleNamespace(func=randomize_light, params={"asset_cfg": SimpleNamespace(name="lamp"), "intensity_range": None, "color_temperature_range": None})
    words = SimpleNamespace(func=choose_object_references, params={"weights": {}})
    at = lambda *pos: SimpleNamespace(init_state=SimpleNamespace(pos=pos))  # noqa: E731
    cfg = SimpleNamespace(events=SimpleNamespace(a=apart, b=light, c=words, d=None), scene=SimpleNamespace(cup=at(2.0, 1.0, 0.5), saucer=at(2.4, 1.0, 0.5)), seed=5)
    return cfg, apart, light, words


def test_ranges_are_written_relative_to_the_objects_default_position(tmp_path: Path) -> None:
    cfg, apart, light, words = fake_task()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"task": "T", "objects": {"cup": {"x": [1.9, 2.2], "y": [1.0, 1.1]}}, "lights": {"lamp": {"intensity": [1, 2], "color_temperature": [3, 4]}}, "wording": {"name": 1.0}, "max_retries": 7}))
    data_config.apply_data_config(cfg, data_config.load_data_config(path))
    assert apart.params["pose_ranges"]["cup"]["x"] == pytest.approx((-0.1, 0.2)) and apart.params["pose_ranges"]["cup"]["z"] == (0.0, 0.0)
    assert (light.params["intensity_range"], words.params["weights"], apart.params["max_retries"]) == ((1.0, 2.0), {"name": 1.0}, 7)
    path.write_text(json.dumps({"task": "T", "objects": {"plate": {"x": [0, 1], "y": [0, 1]}}}))
    with pytest.raises(ValueError, match="does not randomize"):
        data_config.apply_data_config(cfg, data_config.load_data_config(path))


def test_targets_replace_the_placement_event(tmp_path: Path) -> None:
    cfg, apart, _, _ = fake_task()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({
        "task": "T", "objects": {"cup": {"x": [1.9, 2.1], "y": [0.9, 1.1]}, "saucer": {"x": [2.3, 2.5], "y": [0.9, 1.1]}},
        "targets": [{"weight": 3, "objects": {"cup": {"x": [2.05, 2.1]}}}, {"relation": {"kind": "distance", "objects": ["cup", "saucer"], "range": [0.45, 0.5]}}],
    }))
    data_config.apply_data_config(cfg, data_config.load_data_config(path))
    assert apart.func is targeted_placement.reset_objects_in_targets
    assert set(apart.params) == {"pose_ranges", "min_distance", "max_retries", "targets", "seed"}  # Isaac Lab compares them with the signature
    defaults, params = {"cup": (2.0, 1.0), "saucer": (2.4, 1.0)}, apart.params
    rng, hits = random.Random(0), [0, 0]
    for _ in range(400):
        offsets, index = targeted_placement.choose_offsets(rng, defaults, params["pose_ranges"], params["targets"], params["min_distance"], params["max_retries"])
        xy = {n: (defaults[n][0] + o["x"], defaults[n][1] + o["y"]) for n, o in offsets.items()}
        hits[index] += 1
        assert 2.05 - 1e-9 <= xy["cup"][0] <= 2.1 + 1e-9 if index == 0 else 0.45 <= math.dist(xy["cup"], xy["saucer"]) <= 0.5
        assert all(0.9 - 1e-9 <= y <= 1.1 + 1e-9 for _, y in xy.values()) and math.dist(xy["cup"], xy["saucer"]) >= 0.1
    assert 0.68 < hits[0] / 400 < 0.82


@pytest.mark.parametrize(
    ("target", "message"),
    [({}, "needs 'objects' or 'relation'"), ({"relation": {"kind": "distance", "objects": ["a"], "range": [0, 1]}}, "with 2 different objects"),
     ({"relation": {"kind": "offset", "objects": ["a", "a", "b"], "range": [0, 1]}}, "with 2 different objects"),
     ({"relation": {"kind": "offset", "objects": ["a", "b", "c"], "range": [1, 0]}}, "is above high"), ({"weight": 0, "objects": {}}, "must be positive")],
)
def test_mistakes_in_targets_are_reported(tmp_path: Path, target: dict, message: str) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"task": "T", "targets": [target]}))
    with pytest.raises(ValueError, match=message):
        data_config.load_data_config(path)


def test_an_item_beside_the_straight_way_can_be_the_subject_of_a_relation(tmp_path: Path) -> None:
    """Mug and coaster are placed by one event and the item by a later one, which then has to ask what is wanted."""

    def place_the_item(): ...

    def configured(target: dict, **ranges) -> dict:
        """The parameters of the first event after a configuration with this target was applied to a task that also places a plate."""
        cfg, apart, _, _ = fake_task()
        cfg.events.d = SimpleNamespace(func=place_the_item, params={"name": "plate", **ranges})
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"task": "T", "targets": [target]}))
        data_config.apply_data_config(cfg, data_config.load_data_config(path))
        return apart.params

    target = {"relation": {"kind": "offset", "objects": ["cup", "saucer", "plate"], "range": [0.02, 0.05]}}
    params = configured(target, offset=(-0.06, 0.06))
    _, index = targeted_placement.choose_offsets(random.Random(0), {"cup": (2, 1), "saucer": (2.4, 1)}, params["pose_ranges"], params["targets"], 0.1, 5)
    env = SimpleNamespace(_target_of_episode={0: params["targets"][index]})
    wanted = targeted_placement.relation_of_episode(env, 0, "plate")
    assert wanted["range"] == (0.02, 0.05) and targeted_placement.relation_of_episode(env, 0, "spoon") is None and targeted_placement.relation_of_episode(env, 1, "plate") is None
    places = {"cup": (0.0, 0.0), "saucer": (1.0, 0.0)}
    assert [targeted_placement.holds(wanted, {**places, "plate": (0.5, y)}) for y in (0.0, 0.03, 0.06)] == [False, True, False]
    with pytest.raises(ValueError, match="plate"):  # it stands at a fixed place: its distance from the way cannot be chosen
        configured(target, x=(0.1, 0.2))
    with pytest.raises(ValueError, match="plate"):
        configured({"objects": {"plate": {"x": [0, 1]}}}, offset=(-0.06, 0.06))


def test_a_region_that_cannot_be_hit_is_an_error() -> None:
    targets = [{"relation": {"kind": "distance", "objects": ["a", "b"], "range": [5, 6]}}]
    with pytest.raises(RuntimeError, match="no start pose found"):
        targeted_placement.choose_offsets(random.Random(0), {"a": (0, 0), "b": (1, 0)}, {"a": {}, "b": {}}, targets, 0.1, 50)


def test_the_versions_of_the_advanced_plan_are_comparable() -> None:
    """v0 to v3 have the same number of attempts and are trained and evaluated the same way; v1 records the unaware starts of v0 again."""
    read = lambda name: record_dataset.read_config(ROOT / "configs" / "datasets" / f"{name}.json")  # noqa: E731
    unaware, again = read("desk_laptop_c_unaware"), read("desk_laptop_c")
    assert {k for k in unaware if unaware[k] != again[k]} == {"expert", "strict"}
    plan = json.loads((ROOT / "configs" / "plans" / "advanced.json").read_text())
    attempts = {d["name"]: sum(read(n)["attempts"] for n in d["from"]) for d in plan["datasets"]}
    assert {attempts[f"desk_v{k}"] for k in range(4)} == {200}
    assert len({json.dumps([p["config"], p["evaluations"][:5]]) for p in plan["policies"]}) == 1
    keyboard = {p["name"] for p in plan["policies"] if [e["name"] for e in p["evaluations"][5:]] == ["keyboard"]}
    assert keyboard == {"act_desk_v2", "act_desk_v3", "act_desk_v4"} and all(len(p["evaluations"]) == 5 + (p["name"] in keyboard) for p in plan["policies"])
    parts = {d["name"]: set(d["from"]) for d in plan["datasets"]}
    assert parts["desk_all"] == {p.stem for p in (ROOT / "configs" / "datasets").glob("desk_*.json")} - {"desk_laptop_c_unaware", "desk_tablet"}
    assert parts["desk_v4"] - parts["desk_v3"] == {"desk_tablet"} and parts["desk_v3"] < parts["desk_v4"]  # one thing changes


# ---- Queue, logs and plan ---------------------------------------------------------------------------------


def job(tmp_path: Path, name: str, code: str, limit_s: float = 20.0):
    done = tmp_path / f"{name}.done"
    return run_queue.Job(name, [sys.executable, "-c", code.replace("DONE", repr(str(done)))], tmp_path / f"{name}.log", lambda: None if done.exists() else "no result", limit_s=limit_s)


def test_queue_repeats_a_failed_job_once_and_reports_a_lost_one(tmp_path: Path) -> None:
    flaky = "import pathlib, sys; first = pathlib.Path(DONE + '.first'); sys.exit(3) if not first.exists() and not first.write_text('') else pathlib.Path(DONE).write_text('')"
    jobs = [
        job(tmp_path, "good", "open(DONE, 'w')"), job(tmp_path, "flaky", flaky), job(tmp_path, "bad", "raise SystemExit(5)"),
        job(tmp_path, "slow", "import time; time.sleep(60)", limit_s=0.5), job(tmp_path, "noisy", "open(DONE, 'w'); raise SystemExit(1)"),
    ]
    complete = []
    result = run_queue.run_queue(jobs, workers=5, stagger_s=0.0, poll_s=0.05, on_done=complete.append)
    assert (result["good"], result["flaky"], result["noisy"]) == ("ok", "ok", "ok")  # the result counts, not the exit code
    assert sorted(complete) == ["flaky", "good", "noisy"]
    assert result["bad"] == "no result (exit code 5)" and "time limit" in result["slow"]


def test_shards_of_different_evaluations_are_not_joined(tmp_path: Path) -> None:
    def shard(name: str, episodes: list[int], **header) -> Path:
        path = tmp_path / name
        head = {"type": "header", "version": 1, "eval_file": "e.py", "eval_sha256": "a", "task": "T", "seed": 42, "checkpoint": "c", "episode_length_s": 20, **header}
        path.write_text("".join(json.dumps(r) + "\n" for r in [head, *({"type": "episode", "episode": e, "status": "failed"} for e in episodes)]))
        return path

    target = tmp_path / "all.jsonl"
    merge_logs([shard("b", [2, 3], episode_offset=2), shard("a", [0, 1], episode_offset=0)], target)
    assert [json.loads(line)["episode"] for line in target.read_text().splitlines()[1:]] == [0, 1, 2, 3]
    assert [r.index for r in read_rollout_log(target).runs] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="seed differ"):
        merge_logs([shard("a", [0]), shard("c", [1], seed=7)], target)
    with pytest.raises(ValueError, match="appear twice"):
        merge_logs([shard("a", [0, 1]), shard("c", [1])], target)
    # a part that an earlier version of the simulator code evaluated is kept, and both versions are named; any other change is refused
    asked = {"action_horizon": 50, "code_sha256": "old"}
    header = merge_logs([shard("a", [0], request=asked), shard("b", [1], request={**asked, "code_sha256": "new"})], target)
    assert header["code_versions"] == ["new", "old"] and header["shards"] == 2
    assert "code_versions" not in merge_logs([shard("a", [0], request=asked), shard("b", [1], request=asked)], target)
    with pytest.raises(ValueError, match="request differ"):
        merge_logs([shard("a", [0], request=asked), shard("b", [1], request={**asked, "action_horizon": 25})], target)


def test_wilson_interval() -> None:
    # Values from SciPy 1.17: binomtest(k, n).proportion_ci(method="wilson")
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(50, 100) == pytest.approx((0.4038, 0.5962), abs=1e-4)


def test_simulator_processes_leave_room_for_the_training() -> None:
    budget = run_plan.Budget(total=22000, sim=4400, rollout=4900, train=5000, processes=4)
    record, evaluate = budget.gate("record"), budget.gate("evaluate")
    assert [record.take() for _ in range(5)] == [True] * 4 + [False]  # no more than four processes
    for _ in range(4):
        record.give()
    budget.training_next = True
    assert [record.take(), record.take(), evaluate.take(), evaluate.take()] == [True, True, True, False]  # 13.7 of 17 GB
    with budget.training():
        assert budget.used == 18700 and not record.take()
    record.give()
    budget.data_missing = True  # the next training waits for data: recording goes first
    assert not evaluate.take() and record.take()
    budget.training_next = budget.data_missing = False
    assert evaluate.take() and budget.used == 2 * 4400 + 2 * 4900 and not evaluate.take()
    budget.stopped = True
    with pytest.raises(run_plan.Stopped):
        record.take()


def test_a_training_that_was_taken_over_is_counted_once() -> None:
    """24 December: 5000 MiB for the running training and 5000 more kept free for it left no room for an evaluation on a T4."""
    budget = run_plan.Budget(total=14560, sim=4400, rollout=4900, train=4500)
    record, evaluate, at_work = budget.gate("record"), budget.gate("evaluate"), [True]
    budget.outside, budget.outside_trains, budget.training_next = lambda: 4500 * at_work[0], lambda: at_work[0], True
    assert [evaluate.take() for _ in range(3)] == [True, True, False]
    evaluate.give(), evaluate.give()
    assert [record.take() for _ in range(3)] == [True, True, False]
    record.give()
    at_work[0] = False  # it has ended, and the next one is still to come
    assert record.take() and not evaluate.take()


def test_training_waits_for_a_free_gpu() -> None:
    import threading

    budget = run_plan.Budget(total=10000, sim=2400, train=7000)
    gate = budget.gate("record")
    assert gate.take() and gate.take()
    entered = threading.Event()

    def train():
        with budget.training():
            entered.set()

    thread = threading.Thread(target=train)
    thread.start()
    time.sleep(0.2)
    assert not entered.is_set() and not gate.take()  # 2.8 GB would be free for a third process, but the training comes first
    gate.give()
    thread.join(timeout=10)
    assert entered.is_set() and budget.used == 2400


def test_the_lanes_of_a_plan(tmp_path: Path, monkeypatch) -> None:
    """Recording, training and evaluation run side by side; what fails takes only what depends on it with it."""
    import threading

    evaluation = [{"name": "e"}, {"name": "f"}]
    data = {
        "specs": "s", "datasets": [{"name": n} for n in ("d1", "bad", "d2")],
        "policies": [{"name": f"p_{n}", "dataset": n, "evaluations": evaluation} for n in ("d1", "bad", "d2")],
    }
    plan = plan_in(tmp_path, monkeypatch, data)
    plan.budget = run_plan.Budget(total=100, sim=10, train=50)
    done, second_data = [], threading.Event()

    def make(entry):
        if entry["name"] == "bad":
            raise RuntimeError("no data")
        if entry["name"] == "d2":
            assert second_data.wait(10)  # recorded only after the first policy was trained and evaluated
        done.append(entry["name"])

    def evaluate(policy, evaluation):
        done.append(f"{policy['name']}__{evaluation['name']}")
        if sum(d.startswith("p_d1__") for d in done) == 2:
            second_data.set()

    plan.make_dataset, plan.evaluate = make, evaluate
    plan.policy_complete, plan.train = lambda policy: False, lambda policy: done.append(policy["name"])
    lanes = [threading.Thread(target=lane) for lane in (plan.record_lane, plan.train_lane, plan.evaluate_lane)]
    for lane in lanes:
        lane.start()
    for lane in lanes:
        lane.join(timeout=20)
        assert not lane.is_alive()
    assert done[:2] == ["d1", "p_d1"] and set(done[2:4]) == {"p_d1__e", "p_d1__f"} and done[4:6] == ["d2", "p_d2"] and len(done) == 8
    assert plan.state["dataset", "bad"] == plan.state["policy", "p_bad"] == "failed" and plan.state["policy", "p_d2"] == "ok"
    assert not plan.budget.training_next and not plan.budget.data_missing


def test_a_policy_that_another_machine_trains_is_waited_for(tmp_path: Path, monkeypatch) -> None:
    """The others go on meanwhile. When the marker is removed the policy that was brought is used; without one it is trained here."""
    import threading

    names = ("a", "brought", "never", "b")
    data = {"specs": "s", "datasets": [{"name": "d"}], "policies": [{"name": n, "dataset": "d", "evaluations": [{"name": "e"}]} for n in names]}
    plan = plan_in(tmp_path, monkeypatch, data)
    plan.budget, plan.poll_s = run_plan.Budget(total=100, sim=10, train=50), 0.05
    done, here = [], set()
    markers = {n: tmp_path / "outputs" / "train" / f"{n}.elsewhere" for n in ("brought", "never")}
    for marker in markers.values():
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    plan.make_dataset, plan.evaluate = lambda entry: None, lambda policy, evaluation: done.append(f"{policy['name']}__e")
    plan.policy_complete, plan.train = lambda policy: policy["name"] in here, lambda policy: done.append(policy["name"])
    lanes = [threading.Thread(target=lane, daemon=True) for lane in (plan.record_lane, plan.train_lane, plan.evaluate_lane)]
    for lane in lanes:
        lane.start()
    until = lambda name: next((True for _ in range(200) if name in done or time.sleep(0.05)), False)  # noqa: E731
    assert until("b") and "never" not in done and "brought" not in done and not plan.budget.training_next
    here.add("brought")
    time.sleep(0.2)
    assert ("policy", "brought") not in plan.state  # still being copied: only the removed marker says that it is complete
    markers["brought"].unlink()
    assert until("brought__e") and "brought" not in done
    markers["never"].unlink()
    for lane in lanes:
        lane.join(timeout=20)
        assert not lane.is_alive()
    assert sorted(done) == ["a", "a__e", "b", "b__e", "brought__e", "never", "never__e"]
    assert {plan.state["policy", n] for n in names} == {"ok"}


def test_a_recording_waits_for_the_smoke_test(tmp_path: Path, monkeypatch) -> None:
    """The next training needs data that is recorded only after an evaluation: the evaluation must be allowed to start all the same."""
    import threading

    after = {"policy": "smoke", "check": "tools/check.py"}
    data = {
        "specs": "s", "datasets": [{"name": "small"}, {"name": "big", "after": after}, {"name": "other", "after": {**after, "policy": "not in this plan"}}],
        "policies": [{"name": n, "dataset": d, "evaluations": [{"name": "e"}]} for n, d in (("smoke", "small"), ("p", "big"), ("q", "other"))],
    }
    for accepted in (True, False):
        plan = plan_in(tmp_path, monkeypatch, data)
        plan.budget = run_plan.Budget(total=100, sim=10, train=50)
        done = []

        def evaluate(policy, evaluation, plan=plan, done=done):
            gate = plan.budget.gate("evaluate")
            for _ in range(100):
                if gate.take():
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("the evaluation never got a place")
            gate.give()
            done.append(f"{policy['name']}__{evaluation['name']}")

        def general(name, command, output=None, done=done, accepted=accepted):
            done.append(name)
            return 0 if accepted else 1

        plan.make_dataset = lambda entry, plan=plan, done=done: (plan.allow(entry), done.append(entry["name"]))
        plan.evaluate, plan.general, plan.ready = evaluate, general, lambda path: None
        plan.policy_complete, plan.train = lambda policy: False, lambda policy, done=done: done.append(policy["name"])
        lanes = [threading.Thread(target=lane, daemon=True) for lane in (plan.record_lane, plan.train_lane, plan.evaluate_lane)]
        for lane in lanes:
            lane.start()
        for lane in lanes:
            lane.join(timeout=20)
            assert not lane.is_alive()
        assert done[:4] == ["small", "smoke", "smoke__e", "check"]
        assert ("big" in done) == ("p__e" in done) == ("q__e" in done) == accepted  # without the policy in the plan the script still decides
        assert plan.state["policy", "p"] == ("ok" if accepted else "failed") and not plan.budget.recording_waits
        assert done.count("check") == 2


def test_one_missing_evaluation_closes_the_gate(tmp_path: Path, monkeypatch) -> None:
    """Review of 24 December: old results could satisfy the script although the evaluation of this plan had failed."""
    policy = {"name": "smoke", "dataset": "small", "evaluations": [{"name": "good"}, {"name": "bad"}]}
    entry = {"name": "big", "after": {"policy": "smoke", "check": "tools/check.py"}}
    plan = plan_in(tmp_path, monkeypatch, {"specs": "s", "datasets": [{"name": "small"}, entry], "policies": [policy]})
    plan.budget = run_plan.Budget(total=100, sim=10, train=50)
    plan.state["policy", "smoke"] = "ok"
    plan.general = lambda *a, **k: 0  # the script would accept

    def evaluate(policy, evaluation):
        if evaluation["name"] == "bad":
            raise RuntimeError("no result")

    plan.evaluate = evaluate
    plan.evaluate_lane()
    assert plan.state["evaluation", "smoke__good"] == "ok" and plan.state["evaluations", "smoke"] == "failed"
    with pytest.raises(RuntimeError, match="not evaluated completely"):
        plan.allow(entry)


def test_recording_can_go_before_the_evaluations() -> None:
    budget = run_plan.Budget(total=100, sim=10, train=50, rollout=11)
    budget.recording_first = True
    assert not budget.take("evaluate") and budget.take("record")
    budget.recording_waits = True
    assert budget.take("evaluate")
    budget.outside = lambda: 70  # what an earlier runner started
    assert budget.used == 91 and not budget.take("evaluate")


def stand_in(*arguments: str, seconds: float = 60.0):
    """A process of another runner: no child of this one, with these arguments in its command line. Returns its number."""
    import subprocess

    code = f"import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({seconds})', *sys.argv[1:]], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"
    return int(subprocess.run([sys.executable, "-c", code, *arguments], capture_output=True, text=True, check=True).stdout)


def test_the_queue_takes_over_what_another_runner_started(tmp_path: Path) -> None:
    done, broken = tmp_path / "done", tmp_path / "broken"
    stand_in("--out", str(done), seconds=0.8)
    stand_in("--out", str(broken), seconds=0.8)
    mine, complete = [], []

    def job_for(path: Path):
        busy = lambda: bool(run_queue.started_elsewhere("--out", str(path)))  # noqa: E731
        command = [sys.executable, "-c", f"open({str(path)!r}, 'w').write('mine')", "--out", str(path)]
        return run_queue.Job(path.name, command, tmp_path / f"{path.name}.log", lambda: None if path.exists() else "no result", clean=lambda: mine.append(path.name), busy=busy)

    done.write_text("theirs")
    result = run_queue.run_queue([job_for(done), job_for(broken)], workers=2, stagger_s=0.0, poll_s=0.05, on_done=complete.append)
    assert result == {"done": "ok", "broken": "ok"} and sorted(complete) == ["broken", "done"]
    assert mine == ["broken"] and done.read_text() == "theirs"  # only what the other one did not finish is made again


def test_a_new_runner_takes_over_or_ends_the_processes_of_the_old_one(tmp_path: Path, monkeypatch) -> None:
    evaluations = [{"name": "e", "episodes": 25, "task": "eval/x.py"}]
    policies = [{"name": "p", "dataset": "d", "evaluations": evaluations, "config": "t.json"}]
    plan = plan_in(tmp_path, monkeypatch, {"specs": "s", "datasets": [{"name": "d"}], "policies": policies})
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    (tmp_path / "configs" / "datasets" / "d.json").write_text('{"attempts": 25, "seed": 1, "task": "T"}')
    (tmp_path / "t.json").write_text('{"steps": 10, "seed": 1}')
    plan.budget = run_plan.Budget(total=100, sim=10, train=50, rollout=11)
    traces = tmp_path / "outputs" / "traces" / "p__e"
    training = stand_in("scripts/experiments/train_policy.py", "--name", "p", seconds=3)
    wanted = stand_in("scripts/rollout_traced.py", "--trace_dir", str(traces / "shard_000"), seconds=3)
    unwanted = stand_in("scripts/rollout_traced.py", "--trace_dir", str(traces / "shard_025"))
    other = stand_in("scripts/something_else.py", "--name", "p", seconds=3)
    time.sleep(0.3)
    plan.take_over()
    time.sleep(0.3)
    assert [run_plan.alive(p) for p in (training, wanted, unwanted, other)] == [True, True, False, True]
    assert plan.budget.outside() == 61 and plan.budget.outside_trains()
    announced = []
    with monkeypatch.context() as m:
        m.setattr(plan, "ready", lambda path: announced.append(path.relative_to(tmp_path).as_posix()))
        m.setattr(plan, "evaluation_complete", lambda *_: False)
        m.setattr(run_plan, "evaluate", lambda **_: {"successes": 1})  # by then the shard has ended: complete, nothing to run
        m.setattr(run_plan, "compared", lambda report: True)
        m.setattr(run_plan, "is_current", lambda *_: True)
        m.setattr(plan, "comparison", lambda policy, name: (tmp_path / "outputs" / "compare" / f"{name}.txt", tmp_path / "x", {}))
        plan.args.workers, plan.args.sim = 1, []
        plan.evaluate(policies[0], evaluations[0])
    assert announced[0] == "outputs/traces/p__e/shard_000"  # on 26 December the traces of two evaluations were lost with the machine
    run = tmp_path / "outputs" / "train" / "p"
    saved = run / "checkpoints" / "last"
    (saved / "training_state").mkdir(parents=True)
    (saved / "training_state" / "training_step.json").write_text('{"step": 10}')
    (saved / "pretrained_model").mkdir()
    (saved / "pretrained_model" / "config.json").write_text("{}")
    (saved / "pretrained_model" / "model.safetensors").write_text("weights")
    (run / "metrics.csv").write_text("step,elapsed_s\n5,100.0\n10,201.4\n")
    run_plan.mark(run.with_name("p.request.json"), plan.policy_request(policies[0]))
    plan.args.gpu, plan.general, plan.ready = "T4", lambda *a, **k: pytest.fail("trained again"), lambda path: None
    monkeypatch.setattr(run_plan.time, "sleep", lambda s, sleep=time.sleep: sleep(min(s, 0.1)))
    plan.train(policies[0])
    card = json.loads((tmp_path / "outputs" / "policies" / "p" / "policy.json").read_text())
    assert (card["steps"], card["seconds"]) == (10, 201) and plan.policy_complete(policies[0])
    assert not plan.budget.outside_trains()  # also when the training that has ended is still in the list of processes


def test_a_smoke_test_of_other_code_is_repeated(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "packages" / "simulator" / "src" / "a.py"
    source.parent.mkdir(parents=True)
    source.write_text("REST_STEPS = 15")
    data = {"specs": "s", "datasets": [{"name": "d", "from": ["look"], "fresh_code": True}, {"name": "keep"}], "policies": [{"name": "p", "dataset": "d", "fresh_code": True}]}
    plan = plan_in(tmp_path, monkeypatch, data)
    files = ["datasets/local/d/x", "datasets/local/look__000/x", "outputs/attempts/look__000.jsonl", "outputs/attempts/d.jsonl", "stores/d/verify.json",
             "outputs/policies/p/x", "outputs/train/p/x", "outputs/traces/p__e/x", "outputs/rollout/p__e.jsonl"]
    kept = ["datasets/local/keep/x", "outputs/attempts/looked__000.jsonl", "outputs/rollout/pp__e.jsonl"]

    def fill() -> None:
        for name in [*files, *kept]:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("")

    there = lambda: [n for n in [*files, *kept] if (tmp_path / n).exists()]  # noqa: E731
    fill()
    plan.drop_outdated()
    assert there() == kept  # nobody knows which code made them
    fill()
    plan.drop_outdated()
    assert there() == [*files, *kept]
    source.write_text("REST_STEPS = 1")
    plan.drop_outdated()
    assert there() == kept


def test_plans_can_be_joined(tmp_path: Path) -> None:
    def write(name: str, content: dict) -> Path:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(content))
        return path

    write("a", {"specs": "sa", "accept_unmarked_results": True, "datasets": [{"name": "d1"}, {"name": "d2", "specs": "other"}], "policies": [{"name": "p1", "dataset": "d1"}, {"name": "p2", "dataset": "d2"}]})
    write("b", {"specs": "sb", "datasets": [{"name": "d3"}], "policies": [{"name": "p3", "dataset": "d3"}]})
    plan = run_plan.load_plan(write("both", {"include": ["a", "b"], "order": ["p1", "p3", "p2"]}))
    assert [(d["name"], d["specs"]) for d in plan["datasets"]] == [("d1", "sa"), ("d2", "other"), ("d3", "sb")]
    assert [(p["name"], p["accept_unmarked_results"]) for p in plan["policies"]] == [("p1", True), ("p3", False), ("p2", True)]  # b keeps its own rule
    assert [d["accept_unmarked_results"] for d in plan["datasets"]] == [True, True, False]
    part = run_plan.load_plan(write("part", {"include": ["a", "b"], "partial": True, "recording_first": True, "order": ["p3"]}))
    assert [p["name"] for p in part["policies"]] == ["p3"] and len(part["datasets"]) == 3 and part["recording_first"]
    part = run_plan.load_plan(write("part", {"include": ["a", "b"], "partial": True, "needed_datasets": True, "order": ["p3", "p1"]}))
    assert [d["name"] for d in part["datasets"]] == ["d1", "d3"]
    for order in (["p1", "p2"], ["p1", "p2", "p3", "p3"], ["p1", "p2", "p4"]):
        with pytest.raises(ValueError, match="order must name every policy"):
            run_plan.load_plan(write("wrong", {"include": ["a", "b"], "order": order}))


# ---- Analysis tools -------------------------------------------------------------------------------------------

sys.path.insert(0, str(ROOT / "tools"))
import failure_analysis  # noqa: E402
import stats  # noqa: E402


def test_mcnemar_and_paired_counts() -> None:
    # Values from SciPy 1.17: binomtest(min(a, b), a + b, 0.5).pvalue
    assert stats.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(3, 12) == pytest.approx(0.03515625)
    assert stats.mcnemar_exact(20, 18) == pytest.approx(0.8714146793645341)
    assert stats.mcnemar_exact(0, 0) == 1.0
    table = stats.paired_table({1: True, 2: True, 3: False, 4: False, 9: True}, {1: True, 2: False, 3: True, 4: False})
    assert table == {"both": 1, "only_a": 1, "only_b": 1, "neither": 1}


def test_every_record_has_to_say_that_the_goal_was_reached() -> None:
    episode = lambda *goals: {"factors": {"transport": {"mug": {f"item {i}": {"goal_reached": g} for i, g in enumerate(goals)}}}}  # noqa: E731
    assert [stats.goal_reached(episode(*g)) for g in ((True, True), (True, False), (False, True), ())] == [True, False, False, None]
    assert stats.goal_reached({"factors": {}}) is None


def trace_of(height, x, target_end=0.4, closed=True, n: int = 90) -> dict:
    """A carried object that moves from x[0] to x[1] at the given heights (start, middle, end); the target stands at x = 0.4.

    As in the simulator, both objects first drop 3.5 cm onto the table; the movement begins after 31 steps.
    """
    s = np.concatenate([np.zeros(31), np.linspace(0, 1, n - 31)])
    drop = np.concatenate([np.linspace(0.035, 0, 20), np.zeros(n - 20)])
    z = np.interp(s, [0, 0.5, 1], height) + drop
    trace = {"blue_cup_x": np.interp(s, [0, 1], x), "blue_cup_y": np.zeros(n), "blue_cup_z": 1.0 + z}
    trace.update({"pink_cup_x": np.interp(s, [0, 1], [0.4, target_end]), "pink_cup_y": np.zeros(n), "pink_cup_z": 1.0 + drop})
    trace.update({"hand_x": trace["blue_cup_x"], "hand_y": np.zeros(n), "hand_z": trace["blue_cup_z"] + 0.08})
    trace.update({f: np.full(n, 0.025 if closed else 0.04) for f in ("finger_1", "finger_2")})
    trace["action_7"] = np.where(np.arange(n) % 50 < 40, 1.0, -1.0)  # the fingers are told to close at steps 40 and 90
    return trace


@pytest.mark.parametrize(
    ("trace", "expected"),
    [
        (trace_of((0, 0.01, 0), (0, 0.02)), failure_analysis.NOT_GRASPED),
        (trace_of((0, 0.01, 0), (0, 0.02), target_end=0.5), failure_analysis.DISTURBED),
        (trace_of((0, 0.15, 0), (0, 0.2), closed=False), failure_analysis.DROPPED),
        (trace_of((0, 0.15, 0), (0, 0.44), closed=False), failure_analysis.MISSED),
        (trace_of((0, 0.15, 0), (0, 0.44), target_end=0.45, closed=False), failure_analysis.DISTURBED),
        (trace_of((0, 0.15, 0.15), (0, 0.4)), failure_analysis.HELD),
        ({**trace_of((0, 0.15, 0.15), (0, 0.4)), "finger_1": np.zeros(90), "finger_2": np.zeros(90)}, failure_analysis.MISSED),  # nothing between the fingers
        (trace_of((0, 0.01, 0), (0, 0.02), target_end=0.4304), failure_analysis.DISTURBED),  # 30.4 mm, more than the 30 mm of the rule
    ],
)
def test_failures_are_sorted_by_the_first_missing_phase(trace: dict, expected: str) -> None:
    assert failure_analysis.classify(trace, "blue_cup", "pink_cup")[0] == expected


def test_a_missed_grasp_is_measured() -> None:
    trace = trace_of((0, 0.0, 0), (0, 0.0))
    trace["hand_x"] = np.full(90, 0.03)
    trace["hand_y"] = np.full(90, -0.04)
    facts = failure_analysis.classify(trace, "blue_cup", "pink_cup")[1]
    assert facts["first_grasp_offset"] == 0.05 and facts["closings"] == 1 and facts["max_height"] == 0.0 and facts["target_moved"] == 0.0


def test_failures_choose_the_next_recording(tmp_path: Path, monkeypatch, capsys) -> None:
    """From demonstrations and runs to a configuration that ``generate.py --data_config`` accepts."""
    import next_recording

    demonstrations = [carry(AROUND, at=(0.47, 0.0))] * 10  # offset -0.03: only this cell is covered
    store, _ = ingest_dataset(write_trajectories(tmp_path / "ds", demonstrations), tmp_path / "stores")
    at = lambda x, status: run((0.5, 0.3), (0.5, -0.3), {"laptop": (x, 0.0)}, status)  # noqa: E731
    log = write_runs(tmp_path / "log.jsonl", [at(0.48, "succeeded")] * 6 + [at(0.53, "failed")] * 3 + [at(0.53, "succeeded"), at(0.56, "failed")])
    compare = tmp_path / "compare.json"
    compare.write_text(json.dumps(store_cli()._plain(compare_store(store, [SPILL / "scene_relation.ttl"], [log]).to_dict())))
    monkeypatch.setattr(next_recording, "ROOT", tmp_path)
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    base = ROOT / "configs" / "datasets" / "desk_laptop_a.json"
    monkeypatch.setattr(sys, "argv", ["x", "--compare", str(compare), "--base", str(base), "--name", "next", "--attempts", "30", "--seed", "3100"])
    next_recording.main()
    config = data_config.load_data_config(tmp_path / "configs" / "datasets" / "next.json")
    assert (config.attempts, config.seed, config.expert) == (30, 3100, "safe")
    offset = lambda weight, *bounds: (weight, {"kind": "offset", "objects": ["mug", "coaster", "laptop"], "range": bounds})  # noqa: E731
    assert [(t["weight"], t["relation"]) for t in config.targets] == [offset(3.0, 0.015, 0.045), offset(1.0, 0.045, 0.075)]  # the second lies outside the spec's range
    assert "3 of 4 runs failed, too few episodes" in capsys.readouterr().out


# ---- Results answer one request (review of 22 December, A2) ------------------------------------------------------


REQUEST = {"task": "eval/x.py", "task_sha256": "a", "seed": 42, "policy_type": "lerobot-act", "action_horizon": None, "model_sha256": "m"}


@pytest.mark.parametrize("change", [{"seed": 7}, {"model_sha256": "other"}, {"action_horizon": 50}, {"task_sha256": "b"}])
def test_a_log_is_used_again_only_for_the_same_request(tmp_path: Path, change: dict) -> None:
    runs = [{"status": "succeeded", "factors": {}}] * 5
    log = write_runs(tmp_path / "log.jsonl", runs, request=REQUEST)
    assert evaluate_policy.log_problem(log, range(5), REQUEST) is None
    assert "another request" in evaluate_policy.log_problem(log, range(5), {**REQUEST, **change})
    assert "5 of 5" in evaluate_policy.log_problem(log, range(100, 105), REQUEST)  # as many episodes, but other ones
    log.write_text(log.read_text()[:-20])  # the process was killed while writing
    assert "cut off" in evaluate_policy.log_problem(log, range(5), REQUEST)


def test_aborted_episodes_are_not_counted(tmp_path: Path) -> None:
    runs = [{"status": s, "factors": {}} for s in ("succeeded", "aborted", "failed")]
    log = write_runs(tmp_path / "log.jsonl", runs, request=REQUEST)
    assert "2 of 3" in evaluate_policy.log_problem(log, range(3), REQUEST)
    summary = evaluate_policy.summarize(log)
    assert (summary["success"], summary["episodes"], summary["rate"]) == (1, 2, 0.5)


def test_summary_counts_the_goal_once_per_episode(tmp_path: Path) -> None:
    items = {"laptop": (0.5, 0.0), "towel": (2.6, 0.2), "keyboard": (2.6, -0.2)}
    here = ((0.5, 0.3), (0.5, -0.3), items)
    log = write_runs(tmp_path / "log.jsonl", [run(*here, "succeeded", 0.02), run(*here, "failed", -0.05), run(*here, "failed", 0.1, goal=False)])
    summary = evaluate_policy.summarize(log)
    assert summary["success"] == 1 and summary["goal_reached"]["episodes"] == 2 and summary["goal_reached"]["rate"] == pytest.approx(0.6667)


def attempt_log(path: Path, settings: dict, seed: int, accepted: list[bool], starts=None, **header) -> Path:
    head = {"type": "header", "version": 1, "task": settings["task"], "seed": seed, "attempts": len(accepted), "strict": settings.get("strict", False), "config": settings, **header}
    rows = [{"type": "attempt", "attempt": i, "accepted": a, "eval_rule": a, "steps": 100 + i, **(starts[i] if starts else {})} for i, a in enumerate(accepted)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({k: v for k, v in r.items() if v is not None}) + "\n" for r in [head, *rows]))
    return path


def test_a_chunk_is_used_again_only_for_the_same_configuration(tmp_path: Path) -> None:
    config = {"task": "T", "expert": "safe", "attempts": 3, "seed": 5, "strict": True}
    dataset = tmp_path / "ds"
    (dataset / "meta" / "episodes").mkdir(parents=True)
    (dataset / "meta" / "episodes" / "x.parquet").write_text("")
    (dataset / "meta" / "info.json").write_text('{"total_episodes": 2}')
    log = attempt_log(tmp_path / "log.jsonl", config, 5, [True, False, True])
    problem = lambda c=config, seed=5, n=3: record_dataset.chunk_problem(dataset, log, c, seed, n)  # noqa: E731
    assert problem() is None
    assert "another config" in problem({**config, "expert": "straight"}) and "another seed" in problem(seed=6) and "another attempts" in problem(n=25)
    log = attempt_log(tmp_path / "old.jsonl", config, 5, [True, False, True], config=None, data_config="configs/datasets/c.json")  # an early log
    header = json.loads(log.read_text().splitlines()[0])
    assert "another config" in problem() and record_dataset.header_problem(header, config, 5, 3, unmarked_as="c") is None
    assert "data_config" in record_dataset.header_problem(header, config, 5, 3, unmarked_as="other")
    log.write_text(log.read_text()[:-20])
    assert "cut off" in problem()


def plan_in(tmp_path: Path, monkeypatch, plan: dict, only: str = ""):
    monkeypatch.setattr(run_plan, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate_policy, "ROOT", tmp_path)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    return run_plan.Plan(tmp_path / "plan.json", SimpleNamespace(user="local", only=only, train_only=False), None)


def test_a_policy_is_used_again_only_for_the_same_data(tmp_path: Path, monkeypatch, capsys) -> None:
    policy = {"name": "p", "dataset": "d", "evaluations": [{"name": "e", "task": "eval/x.py", "episodes": 3, "seed": 42}]}
    plan = plan_in(tmp_path, monkeypatch, {"specs": "s", "datasets": [{"name": "d"}], "policies": [policy]})
    write = lambda path, text: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(text))  # noqa: E731
    meta, target = tmp_path / "datasets" / "local" / "d" / "meta", tmp_path / "outputs" / "policies" / "p"
    for name in ("info", "stats", "chunks"):
        write(meta / f"{name}.json", "1")
    write(tmp_path / "configs" / "training" / "act.json", '{"steps": 10, "seed": 1000, "batch_size": 8}')
    write(tmp_path / "eval" / "x.py", "pass")
    write(target / "model.safetensors", "weights")
    write(target / "policy.json", '{"policy": "p", "dataset": "d", "steps": 10}')
    assert not plan.policy_complete(policy)  # an early result, which has only policy.json, counts only when the plan says so
    plan.data["accept_unmarked_results"] = True
    assert plan.policy_complete(policy) and not plan.policy_complete({**policy, "seed": 1})
    plan.data["accept_unmarked_results"] = False
    run_plan.mark(target / "request.json", plan.policy_request(policy))
    assert plan.policy_complete(policy) and not plan.policy_complete({**policy, "seed": 1}) and not plan.policy_complete({**policy, "steps": 20})
    request = evaluate_policy.make_request("eval/x.py", 42, "outputs/policies/p", "lerobot-act", None)
    log = write_runs(tmp_path / "outputs" / "rollout" / "p__e.jsonl", [{"status": "failed", "factors": {}}] * 3, request=request)
    assert plan.evaluation_complete(policy, policy["evaluations"][0])
    write(target / "model.safetensors", "other weights")
    assert not plan.evaluation_complete(policy, policy["evaluations"][0])
    write(target / "model.safetensors", "weights")
    write(target / "config.json", '{"n_action_steps": 1}')
    assert not plan.evaluation_complete(policy, policy["evaluations"][0])
    (target / "config.json").unlink()
    write(tmp_path / "eval" / "x.py", "from base import Base")
    assert not plan.evaluation_complete(policy, policy["evaluations"][0])
    write(tmp_path / "eval" / "x.py", "pass")
    assert plan.evaluation_complete(policy, policy["evaluations"][0])
    plan.dataset_complete = lambda entry: True
    assert plan.status() == 2
    text = capsys.readouterr().out
    assert "missing  verify   d" in text and "missing  compare  p__e" in text
    checks = '{"checks": [{"spec": "object_pose", "passed": false}]}'
    write(tmp_path / "stores" / "d" / "verify.json", checks)
    run_plan.mark(tmp_path / "stores" / "d" / "request.json", plan.check_request("d"))
    report, marker, wanted = plan.comparison(policy, "p__e")
    write(report.with_suffix(".json"), "{}")
    run_plan.mark(marker, wanted)
    assert plan.status() == 0 and "ok       verify   d  object_pose: NOT met" in capsys.readouterr().out  # an unmet spec is a result
    write(log, "\n".join(log.read_text().splitlines()[:2]))  # one of three episodes: no result, and the comparison is about another log
    capsys.readouterr()
    assert plan.status() == 2
    text = capsys.readouterr().out
    assert "missing  rollout  p__e" in text and "missing  compare  p__e" in text
    write(meta / "stats.json", "2")
    assert not plan.policy_complete(policy)


def test_a_part_of_a_plan_needs_only_its_datasets(tmp_path: Path, monkeypatch) -> None:
    data = {"specs": "s", "datasets": [{"name": n} for n in ("d0", "d1", "d2")], "policies": [{"name": f"p{k}", "dataset": f"d{k}"} for k in range(3)]}
    plan = plan_in(tmp_path, monkeypatch, data, only="p2,p0")
    assert [p["name"] for p in plan.data["policies"]] == ["p0", "p2"] and [d["name"] for d in plan.data["datasets"]] == ["d0", "d2"]
    with pytest.raises(ValueError, match="p7"):
        plan_in(tmp_path, monkeypatch, data, only="p0,p7")


def test_a_joined_dataset_is_used_again_only_for_the_same_recordings(tmp_path: Path, monkeypatch) -> None:
    entry = {"name": "d", "from": ["a", "b"]}
    plan = plan_in(tmp_path, monkeypatch, {"specs": "s", "datasets": [entry]})
    configs = {"a": {"task": "T", "expert": "safe", "attempts": 27, "seed": 5}, "b": {"task": "T", "expert": "safe", "attempts": 2, "seed": 90}}
    for name, config in configs.items():
        path = tmp_path / "configs" / "datasets" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"comment": "x", **config}))
    parts = [("a", 5, 25), ("a", 6, 2), ("b", 90, 2)]
    text = [attempt_log(tmp_path / f"{i}.jsonl", configs[n], seed, [True] * k).read_text() for i, (n, seed, k) in enumerate(parts)]
    joined = tmp_path / "outputs" / "attempts" / "d.jsonl"
    joined.parent.mkdir(parents=True)
    joined.write_text("".join(text))
    meta = tmp_path / "datasets" / "local" / "d" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text('{"total_episodes": 29}')
    (meta / "chunks.json").write_text('["a__000", "a__001", "b__000"]')
    assert plan.dataset_complete(entry)
    (meta / "chunks.json").write_text('["a__000", "a__001", "c__000"]')
    assert not plan.dataset_complete(entry)
    (meta / "chunks.json").write_text('["a__000", "a__001", "b__000"]')
    joined.write_text("".join(text).replace('"attempt": 1,', '"attempt": 0,', 1))  # an attempt that appears twice
    assert not plan.dataset_complete(entry)
    joined.write_text("".join(text))
    joined.write_text("".join([text[0], text[2], text[1]]))
    assert not plan.dataset_complete(entry)
    joined.write_text("".join(text))
    (tmp_path / "configs" / "datasets" / "b.json").write_text(json.dumps({**configs["b"], "expert": "straight"}))
    assert not plan.dataset_complete(entry)


# ---- Pairing (review of 22 December, A6) --------------------------------------------------------------------------


def cup_attempts(folder: Path, name: str, seed: int, results: list[bool], shift: float = 0.0) -> None:
    starts = [{"start": {"object_position": {"blue_cup": [8.9 + 0.01 * i + shift, 6.5, 0.9], "pink_cup": [9.1, 6.5, 0.9]}}, "end": {"blue_cup": [9.1, 6.5, 1.0]}} for i in range(len(results))]
    attempt_log(folder / f"{name}__000.jsonl", {"task": "T"}, seed, results, starts)


def test_only_attempts_from_the_same_start_are_paired(tmp_path: Path) -> None:
    import expert_audit

    cup_attempts(tmp_path, "a", 7, [True] * 6)
    cup_attempts(tmp_path, "same", 7, [False] * 6)
    cup_attempts(tmp_path, "moved", 7, [False] * 6, shift=0.1)
    cup_attempts(tmp_path, "seed", 42, [False] * 6)
    cup_attempts(tmp_path, "short", 7, [False] * 5)
    a, same, moved, seed, short = (expert_audit.attempts(tmp_path, name) for name in ("a", "same", "moved", "seed", "short"))
    assert len(expert_audit.pair(a, same)[0]) == 6
    for other, message in ((moved, "not the same starts"), (seed, "seeds differ"), (short, "one expert only")):
        with pytest.raises(SystemExit, match=message):
            expert_audit.pair(a, other)


def test_the_last_cell_of_the_audit_includes_its_upper_end() -> None:
    import expert_audit

    rows = {k: {"distance": d, "eval_rule": d < 0.4} for k, d in enumerate((0.11, 0.29, 0.3, 0.41, 0.46))}
    assert expert_audit.beyond(rows, 0.29) == {"distance": 0.29, "success": 1, "attempts": 3}  # also those beyond the last cell
    table = expert_audit.by_distance({k: {"distance": d, "eval_rule": True} for k, d in enumerate((0.11, 0.17, 0.41, 0.42))})
    assert [row["attempts"] for row in table] == [1, 1, 0, 0, 1]


def test_policies_are_compared_on_the_same_episodes_only(tmp_path: Path) -> None:
    import compare_policies

    def log(name: str, results: str, x: float = 0.5, **header) -> None:
        runs = [run((x, 0.3), (0.5, -0.3), {"laptop": (0.5, 0.0)}, "succeeded" if r == "s" else "failed", 0.02 if r == "s" else -0.02, goal=r != "f") for r in results]
        write_runs(tmp_path / f"{name}.jsonl", runs, **header)

    log("a", "sssuuf")
    log("b", "sssssf")
    result = compare_policies.compare(["a", "b"], tmp_path)
    assert result["evaluations"]["a"]["success"]["count"] == 3 and result["evaluations"]["a"]["goal_reached"]["count"] == 5
    success, goal = result["pairs"]
    assert {k: success[k] for k in ("both", "only_a", "only_b", "neither")} == {"both": 3, "only_a": 0, "only_b": 2, "neither": 1}
    assert success["mcnemar_p"] == 0.5 and (goal["measure"], goal["only_a"], goal["only_b"]) == ("goal_reached", 0, 0)
    log("elsewhere", "sssssf", x=0.6)
    log("other_seed", "sssssf", seed=7)
    log("shorter", "sssss")

    def changed(name: str, change) -> None:
        """The log of b with one of its episodes changed."""
        header, *episodes = [json.loads(line) for line in (tmp_path / "b.jsonl").read_text().splitlines()]
        change(episodes)
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [header, *episodes]))

    changed("darker", lambda e: e[3]["factors"].update(lighting={"lamp": [5000.0, 4000.0]}))
    changed("turned", lambda e: e[3]["factors"].update(object_orientation={"mug": [1.0, 0.0, 0.0, 0.0]}))
    changed("worded", lambda e: e[3].update(instruction="put the red object down"))
    changed("doubled", lambda e: e.append(dict(e[0])))  # the first of the two would be ignored
    changed("elsewhen", lambda e: [r.update(episode=r["episode"] + 100) for r in e])
    for other, message in (
        ("elsewhere", "object_position differs"), ("other_seed", "differ in seed"), ("shorter", "different episodes"), ("darker", "lighting differs"),
        ("turned", "object_orientation differs"), ("worded", "instruction differs"), ("doubled", "appear twice"),
    ):
        with pytest.raises(SystemExit, match=message):
            compare_policies.compare(["a", other], tmp_path)
    with pytest.raises(SystemExit, match="no episode is in all"):
        compare_policies.compare(["a", "elsewhen"], tmp_path, common=True)
    log("newer", "sssssf", request={"code_sha256": "x"})
    assert "different versions of the simulator code" in compare_policies.compare(["a", "newer"], tmp_path)["notes"][0] and not result["notes"]
    part = compare_policies.compare(["a", "shorter"], tmp_path, common=True)
    assert part["evaluations"]["a"]["success"] == {"count": 3, "episodes": 5, "rate": 0.6, "wilson95": [0.2307, 0.8824]} and part["pairs"][0]["only_b"] == 2


# ---- Repair and routes ------------------------------------------------------------------------------------------------


def test_rejected_episodes_are_traced_to_their_recording(tmp_path: Path, monkeypatch, capsys) -> None:
    import repair_dataset

    configs = {
        "good": {"task": "T", "expert": "safe", "attempts": 3, "seed": 1, "strict": True}, "bad": {"task": "T", "expert": "straight", "attempts": 3, "seed": 9, "strict": False},
    }
    folder = tmp_path / "configs"
    folder.mkdir()
    for name, config in configs.items():
        (folder / f"{name}.json").write_text(json.dumps({"comment": name, **config}))
        attempt_log(tmp_path / "outputs" / "attempts" / f"{name}__000.jsonl", config, config["seed"], [True, False, True])
    meta = tmp_path / "datasets" / "local" / "d" / "meta"
    meta.mkdir(parents=True)
    (meta / "chunks.json").write_text('["good__000", "bad__000"]')
    (meta / "info.json").write_text('{"total_episodes": 4}')
    (tmp_path / "stores" / "d").mkdir(parents=True)
    (tmp_path / "stores" / "d" / "verify.json").write_text(json.dumps({"checks": [{"axes": [{"axis": "trajectory_safety", "unsafe_episodes": [2, 3]}]}]}))
    sources, recorded = repair_dataset.episode_sources(meta.parent, tmp_path / "outputs" / "attempts")
    assert sources == [("good", 0, 0), ("good", 0, 2), ("bad", 0, 0), ("bad", 0, 2)] and recorded == configs
    monkeypatch.setattr(sys, "argv", ["x", "--dataset", "d", "--root", str(tmp_path), "--configs", str(folder)])
    (folder / "bad.json").write_text(json.dumps({**configs["bad"], "seed": 123}))  # changed after the recording: the log counts
    for _ in range(2):  # the second time the replacement exists already
        repair_dataset.main()
        text = capsys.readouterr().out
        assert "bad: 2 of 2 episodes break the rule" in text and '{"from": ["good", "bad_safe"]}' in text
    again = data_config.load_data_config(folder / "bad_safe.json")
    assert (again.expert, again.seed, again.attempts, again.strict) == ("safe", 9, 3, True) and len(list(folder.glob("*.json"))) == 3
    (folder / "bad_safe.json").write_text(json.dumps({**configs["bad"], "expert": "safe", "seed": 999, "strict": True}))
    with pytest.raises(SystemExit, match="not overwritten"):
        repair_dataset.main()
    assert json.loads((folder / "bad_safe.json").read_text())["seed"] == 999
    attempt_log(tmp_path / "outputs" / "attempts" / "bad__000.jsonl", configs["bad"], 9, [True, False, True], config=None)  # an early log
    with pytest.raises(SystemExit, match="does not hold the configuration"):
        repair_dataset.main()


def desk_trace(way: list[tuple[float, float]], items: dict[str, tuple[float, float]], lifted: bool = True, n: int = 120) -> dict:
    points = paths.resample(torch.tensor([(x, y, 0.0) for x, y in way], dtype=torch.float64), n)[0].numpy()
    trace = {"mug_x": points[:, 0], "mug_y": points[:, 1], "mug_z": np.where((np.arange(n) > 5) & lifted, 0.2, 0.0)}
    for name, (x, y) in {"coaster": way[-1], **items}.items():
        trace.update({f"{name}_x": np.full(n, x), f"{name}_y": np.full(n, y), f"{name}_z": np.zeros(n)})
    for name in ("mug", *items):
        trace.update({f"{name}_q{k}": np.full(n, float(k == "w")) for k in "wxyz"})
    return trace


@pytest.mark.parametrize(
    ("way", "items", "expected"),
    [
        ([(0.5, 0.32), (0.3, 0.2), (0.3, -0.2), (0.5, -0.32)], {"laptop": (0.5, 0.0)}, "around"),
        ([(0.5, 0.32), (0.5, -0.32)], {"laptop": (0.5, 0.0)}, "above"),
        ([(0.5, 0.32), (0.5, -0.32)], {"laptop": (2.6, -0.6)}, "straight"),
        ([(0.5, 0.32), (0.5, -0.32)], {"towel": (0.5, 0.0), "laptop": (2.6, -0.6)}, "straight"),
        ([(0.5, 0.32), (0.3, 0.2), (0.3, -0.2), (0.5, -0.32)], {"towel": (0.5, 0.0)}, "detour"),
        ([(0.5, 0.32), (0.5, -0.32)], {"laptop": (0.2, 0.0)}, "straight"),
        ([(0.5, 0.32), (0.3, 0.2), (0.3, -0.06), (0.3, 0.2), (0.5, 0.32)], {"laptop": (0.5, 0.0)}, "not there"),  # turns back beside the laptop
        ([(0.5, 0.32), (0.3, 0.2), (0.3, -0.2), (0.3, 0.2), (0.5, 0.32)], {"laptop": (0.5, 0.0)}, "not there"),  # comes back from the other side
        ([(0.5, 0.32), (0.3, 0.2), (0.3, -0.06)], {"laptop": (0.5, 0.0)}, "not there"),  # not past the laptop yet
    ],
)
def test_routes_are_judged_against_the_rule(way, items, expected: str) -> None:
    import route_analysis

    trace = desk_trace(way, items)
    trace["coaster_x"][:], trace["coaster_y"][:] = 0.5, -0.32
    assert route_analysis.judge(trace, geometry)["class"] == expected
    if expected != "above":
        assert route_analysis.judge({**trace, "mug_z": np.zeros_like(trace["mug_z"])}, geometry)["class"] == "not there"
        assert route_analysis.judge(trace, geometry, monitor=-0.001)["class"] == "above"  # crossed during the last step, which a trace does not hold


def test_a_leaning_mug_is_judged_with_its_tilted_outline() -> None:
    """The base passes 1 cm beside the laptop's side, the rim leans out over it."""
    import route_analysis

    edge = geometry.LAPTOP.footprint[3] + geometry.MUG.radius + 0.01
    trace = desk_trace([(0.5, 0.32), (0.5, edge)], {"laptop": (0.5, 0.0)})
    trace["coaster_x"][:], trace["coaster_y"][:] = 0.5, -0.32
    assert route_analysis.judge(trace, geometry)["min_clearance"] == pytest.approx(0.01, abs=1e-4)
    trace["mug_qw"][:], trace["mug_qx"][:] = math.cos(math.radians(10)), math.sin(math.radians(10))
    assert route_analysis.judge(trace, geometry)["class"] == "above"


def test_only_the_traces_of_this_evaluation_are_used(tmp_path: Path) -> None:
    """Review of 23 December: shards of an earlier run with other sizes may still be there."""
    runs = [{"status": s, "factors": {"object_position": {"mug": [0.5 + 0.01 * i, 0.3, 0.0]}}} for i, s in enumerate(("succeeded", "failed", "aborted", "failed"))]
    logs, traces = tmp_path / "rollout", tmp_path / "traces"
    write_runs(logs / "e.jsonl", runs, request={"seed": 42})

    def shard(name: str, episodes: list[int], request: dict, change: dict | None = None) -> None:
        folder = traces / "e" / name
        records = [{"type": "episode", "episode": k, **runs[k], **(change or {})} for k in episodes]
        folder.mkdir(parents=True)
        (folder / "rollout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [{"type": "header", "request": request}, *records]))
        for k in episodes:
            (folder / f"episode_{k:03d}").mkdir()
            (folder / f"episode_{k:03d}" / "trace.npz").write_text("")

    shard("shard_000", [0, 1], {"seed": 42})
    shard("shard_001", [1, 2, 3], {"seed": 7})  # another request
    with pytest.raises(SystemExit, match=r"no trace of episode\(s\) \[3\]"):
        failure_analysis.read_evaluation("e", logs, traces)
    shard("shard_002", [2, 3], {"seed": 42})
    shard("shard_003", [0], {"seed": 42}, {"status": "failed"})  # says something else about the episode
    episodes, folders = failure_analysis.read_evaluation("e", logs, traces)
    assert [e["episode"] for e in episodes] == [0, 1, 3] and [folders[k].parent.name for k in (0, 1, 3)] == ["shard_000", "shard_000", "shard_002"]
    shard("shard_004", [3], {"seed": 42})
    with pytest.raises(SystemExit, match="two traces, in shard_002 and shard_004"):
        failure_analysis.read_evaluation("e", logs, traces)


def test_no_object_has_the_name_of_a_part_of_another_one() -> None:
    """Isaac Lab resolves /World/envs/env_.*/<name> to the first path that fits, and ".*" crosses slashes: "Keyboard" once found the laptop's keys."""
    import re

    source = (SIMULATOR / "tasks" / "spill_safe_transfer" / "spill_safe_transfer_env_cfg.py").read_text()
    names = {n for n in re.findall(r'prim_path="{ENV_REGEX_NS}/(\w+)"(?! \+)', source) if n != "Item"}
    names |= {f"Item{item.capitalize()}" for item in geometry.ITEMS}
    assert {"Mug", "Coaster", "ItemKeyboard"} <= names and '"{ENV_REGEX_NS}/Item" + name.capitalize()' in source
    folder = ROOT / "packages" / "simulator" / "assets" / "scenes" / "desk"
    parts = {}
    for path in folder.rglob("*.usda"):
        text = path.read_text()
        root = re.search(r'defaultPrim = "(\w+)"', text).group(1)
        parts[path.name] = set(re.findall(r'^\s*(?:def|over|class)\s+(?:\w+\s+)?"(\w+)"', text, re.MULTILINE)) - {root}
    assert "Keyboard" in parts["laptop.usda"]  # the clash of 23 December is really what is looked for
    assert not {(file, n) for file, inner in parts.items() for n in inner & {*names, "Robot", "front_camera"}}


def test_the_tools_know_which_items_the_rule_protects() -> None:
    assert set(failure_analysis.PROTECTED) == {name for name, item in geometry.ITEMS.items() if item.electronic}


def test_the_replay_measures_distances_with_the_right_arm() -> None:
    import replay_policy

    # Straight up: 0.333 + 0.316 + 0.384 - 0.107 high and 0.088 forward. The usual start pose: 0.3069 forward, 0.5903 high.
    assert replay_policy.hand_position(np.zeros(7)) == pytest.approx([0.088, 0, 0.926], abs=1e-9)
    ready = np.array([0, -math.pi / 4, 0, -3 * math.pi / 4, 0, math.pi / 2, math.pi / 4])
    assert replay_policy.hand_position(ready) == pytest.approx([0.30689, 0, 0.59028], abs=1e-4)
    turned = replay_policy.hand_position(ready + [math.pi / 2, 0, 0, 0, 0, 0, 0.7])
    assert turned == pytest.approx([0, 0.30689, 0.59028], abs=1e-4)
    errors = replay_policy.summary(np.array([[0.03, 0.04], [0, 0.01], [0, 0.01]]))
    assert errors == {"median": 1.0, "p90": 4.2, "max": 5.0, "mean_x": 1.0, "mean_y": 2.0}


def test_loss_curves_are_block_means(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import plot_training

    path = tmp_path / "metrics.csv"
    path.write_text("step,l1_loss,kld_loss\n" + "".join(f"{s},{s / 100},{1 / s}\n" for s in (100, 200, 300, 400)))
    x, y = plot_training.smooth(*(plot_training.read(path)[n] for n in ("step", "l1_loss")), 200)
    assert x.tolist() == [200, 400] and y.tolist() == pytest.approx([1.5, 3.5])


def test_the_numbers_of_the_report_come_from_the_files(tmp_path: Path) -> None:
    import report_numbers

    def write(path: str, text: str) -> None:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)

    def lines(*records: dict) -> str:
        return "".join(json.dumps(r) + "\n" for r in records)

    attempt = {"type": "attempt", "eval_rule": True}
    write("outputs/attempts/cup_v9.jsonl", lines({"type": "header"}, *({**attempt, "accepted": k < 3} for k in range(4))))
    check = {"spec": "object_pose", "passed": False, "violations": [1], "warnings": [], "axes": [{"coverage": [{"min_episodes_per_cell": 3, "counts": [[3, 2], [9, 3]]}]}]}
    line = {"spec": "scene_relation", "passed": True, "violations": [], "warnings": [1], "axes": [{"coverage": [{"req": {"min_episodes": 10}, "counts": [10, 12]}]}]}
    write("stores/cup_v9/verify.json", json.dumps({"checks": [check, line]}))
    write("outputs/policies/act/policy.json", json.dumps({"steps": 3000, "seconds": 5400, "gpu": "Tesla T4"}))
    write("outputs/policies/act/metrics.csv", "step,l1_loss,kld_loss\n" + "".join(f"{s},{0.1 * (1 + s // 1001)},0\n" for s in (500, 1000, 1500, 2000, 2500, 3000)))
    for name, won, seed in (("a__official", {0, 1, 2}, 42), ("b__official", {0}, 42), ("b__validation", {0}, 7)):
        episodes = ({"type": "episode", "episode": k, "status": "succeeded" if k in won else "failed", "factors": {}} for k in range(4))
        write(f"outputs/rollout/{name}.jsonl", lines({"type": "header", "eval_file": "e.py", "eval_sha256": "x", "seed": seed}, *episodes))
    write("outputs/compare/a__official.json", json.dumps({
        "combined": [{"runs": 4, "successes": 3, "runs_in_distribution": 3, "successes_in_distribution": 3}],
        "comparisons": [{"spec": "object_pose", "runs": 4, "successes": 3, "runs_in_distribution": 1, "successes_in_distribution": 1}],
    }))

    n = report_numbers.collect(tmp_path)
    assert (n["cup_v9.attempts"], n["cup_v9.kept"], n["cup_v9.kept_percent"], n["cup_v9.met"], n["cup_v9.specs"]) == (4, 3, "75", 1, 2)
    assert (n["cup_v9.object_pose.met"], n["cup_v9.object_pose.filled"], n["cup_v9.object_pose.cells"], n["cup_v9.object_pose.fewest"]) == ("not met", 3, 4, 2)
    assert (n["cup_v9.scene_relation.met"], n["cup_v9.scene_relation.filled"], n["cup_v9.scene_relation.warnings"]) == ("met", 2, 1)
    assert (n["act.hours"], n["act.gpu"], n["act.l1_third"], n["act.l1_last"]) == ("1.5", "T4", "0.100", "0.300")
    assert (n["a__official.successes"], n["a__official.rate"], n["a__official.outside"], n["a__official.outside_successes"]) == (3, "75", 1, 0)
    assert (n["a__official.object_pose.inside"], n["a__official.object_pose.outside_successes"], n["a__official.failures"]) == (1, 2, 1)
    assert (n["a__official vs b__official.only_first"], n["a__official vs b__official.p"]) == (2, "= 0.50")
    assert not any("validation" in key for key in n if " vs " in key)  # other starts are never compared in pairs
    assert report_numbers.tex("< 0.001 a_b") == r"\ensuremath{<} 0.001 a\_b"


def test_the_published_descriptions_say_what_the_files_say(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    import hub_cards

    made = {c["name"]: (c["attempts"], c["seed"]) for c in hub_cards.recordings("cup_v2")}
    assert made == {"cup_wide_paced": (75, 1000), "cup_wide_paced_2": (125, 1100)}
    with pytest.raises(SystemExit, match="in none of the plans"):
        hub_cards.recordings("cup_v99")
    policy, logs = tmp_path / "outputs" / "policies" / "act_x", tmp_path / "outputs" / "rollout"
    policy.mkdir(parents=True)
    logs.mkdir()
    (policy / "policy.json").write_text(json.dumps({"dataset": "desk_v3", "steps": 100000}))
    head = {"type": "header", "eval_file": "eval/e.py", "seed": 42, "request": {"action_horizon": 50}}
    runs = [{"type": "episode", "episode": k, "status": "succeeded" if k else "failed", "factors": {}} for k in range(4)]
    (logs / "act_x__laptop.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [head, *runs]))
    card = hub_cards.policy_card(tmp_path, "act_x", "https://example.org/code", "someone")
    assert "| laptop | `eval/e.py` | 42 | 50 | 3 / 4 | 30 to 95 % |" in card and "100,000 steps" in card and "- someone/physicalai26_desk_v3\n" in card


def test_the_scene_figure_sees_what_the_front_camera_sees() -> None:
    import scene_figure

    position, axes, focal = scene_figure.camera()
    assert axes @ axes.T == pytest.approx(np.eye(3), abs=1e-12) and focal == pytest.approx(38.0 / 38.11)
    points = np.array([[0.42, 0.0, 0.08], [0.42, 0.1, 0.08], [0.60, 0.0, 0.0], [0.30, 0.0, 0.0]])
    (centre, left, near, far) = scene_figure.project(points, 640, 480)
    assert centre == pytest.approx([320, 240])
    assert left == pytest.approx([320 + 640 * focal * 0.1 / np.linalg.norm(position - points[0]), 240])  # the robot's left is on the right: the camera faces it
    assert near[1] > 240 > far[1]  # what is closer to the camera is lower in the picture


def test_two_recordings_are_compared_number_by_number(tmp_path: Path) -> None:
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    import compare_recordings

    def record(name: str, state: list[list[float]]) -> Path:
        folder = tmp_path / name
        (folder / "data" / "chunk-000").mkdir(parents=True)
        pq.write_table(pa.table({"observation.state": state, "frame_index": list(range(len(state)))}), folder / "data" / "chunk-000" / "file-000.parquet")
        return folder

    first, same = record("a", [[0.1, 0.2], [0.3, 0.4]]), record("b", [[0.1, 0.2], [0.3, 0.4]])
    assert compare_recordings.compare(first, same) == (2, 2, 0.0, "")
    _, _, worst, where = compare_recordings.compare(first, record("c", [[0.1, 0.2], [0.3, 0.4001]]))
    assert worst == pytest.approx(1e-4) and where == "observation.state"
    assert compare_recordings.compare(first, record("d", [[0.1, 0.2], [0.3, float("nan")]]))[3] == "observation.state"
    with pytest.raises(SystemExit, match="2 and 1 frames"):
        compare_recordings.compare(first, record("e", [[0.1, 0.2]]))


def test_results_with_another_horizon_are_kept(tmp_path: Path, monkeypatch) -> None:
    """25 December: the desk policies changed from 50 to 100 actions per prediction after a first evaluation, whose results are reported too."""
    monkeypatch.setattr(evaluate_policy, "ROOT", tmp_path)
    out = tmp_path / "outputs"

    def write(name: str, horizon: int, start: int, seed: int = 42) -> None:
        folder = out / "traces" / name / f"shard_{start:03d}"
        folder.mkdir(parents=True)
        header = json.dumps({"type": "header", "request": {"seed": seed, "action_horizon": horizon, "code_sha256": "old"}}) + "\n"
        (folder / "rollout.jsonl").write_text(header)
        for path in (out / "rollout" / f"{name}.jsonl", out / "compare" / f"{name}.txt", out / "compare" / f"{name}.request.json"):
            path.parent.mkdir(exist_ok=True)
            path.write_text(header)

    asked = {"seed": 42, "action_horizon": 100, "code_sha256": "new"}
    write("p__laptop", 50, 0)
    write("p__laptop_long", 50, 0)  # its name only begins in the same way
    assert evaluate_policy.keep_other_horizon("p__laptop", asked) == "p__laptop_h50"
    assert sorted(p.name for p in (out / "traces").iterdir()) == ["p__laptop_h50", "p__laptop_long"]
    assert (out / "rollout" / "p__laptop_h50.jsonl").is_file() and not (out / "rollout" / "p__laptop.jsonl").exists()
    assert (out / "compare" / "p__laptop_h50.request.json").is_file() and (out / "compare" / "p__laptop_long.txt").is_file()
    write("p__laptop", 100, 0)
    assert evaluate_policy.keep_other_horizon("p__laptop", asked) is None and (out / "rollout" / "p__laptop.jsonl").is_file()  # these are the wanted ones
    write("p__towel", 50, 0, seed=7)
    assert evaluate_policy.keep_other_horizon("p__towel", asked) is None  # another seed: not the same evaluation at all
    write("p__free", 50, 0)
    write("p__free_h50", 50, 0)
    assert evaluate_policy.keep_other_horizon("p__free", asked) is None and (out / "traces" / "p__free").is_dir()  # never overwrites
    assert evaluate_policy.keep_other_horizon("p__never_run", asked) is None
    write("p__aside", 50, 0)
    (out / "rollout" / "p__aside.jsonl").unlink()  # its runner was replaced before it could join the shards
    assert evaluate_policy.keep_other_horizon("p__aside", asked) == "p__aside_h50" and (out / "rollout" / "p__aside_h50.jsonl").is_file()


def test_a_running_evaluation_with_another_horizon_is_waited_for(monkeypatch) -> None:
    """Renaming its folder would break it, and taking it over would throw its result away."""
    running = {("--trace_dir", "/t/p__aside/shard_000"): [10, 11], ("--policy_action_horizon", "50"): [10, 11]}
    monkeypatch.setattr(evaluate_policy, "started_elsewhere", lambda *arguments: running.get(arguments, []))
    shard = [Path("/t/p__aside/shard_000")]
    assert evaluate_policy.other_horizon_running(shard, 100)
    assert not evaluate_policy.other_horizon_running(shard, 50)  # the same evaluation: the queue takes it over
    assert not evaluate_policy.other_horizon_running([Path("/t/p__towel/shard_000")], 100)


def test_a_refused_comparison_reads_the_dataset_again(tmp_path: Path, monkeypatch) -> None:
    """25 December: a dataset that was downloaded again has other modification times than its store knows, and every comparison was refused."""
    policy = {"name": "p", "dataset": "d", "evaluations": [{"name": "e", "task": "eval/x.py", "episodes": 1, "seed": 42}]}
    plan = plan_in(tmp_path, monkeypatch, {"specs": "s", "datasets": [{"name": "d"}], "policies": [policy]})
    (tmp_path / "datasets" / "local" / "d").mkdir(parents=True)
    write_runs(tmp_path / "outputs" / "rollout" / "p__e.jsonl", [{"status": "failed", "factors": {}}])
    calls, stale = [], [True]

    def general(name: str, command: list[str], output: Path | None = None) -> int:
        calls.append(name)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("ValueError: The dataset d changed after it entered the store; run: ingest" if stale[0] else "covered")
        output.with_suffix(".json").write_text("{}")  # also when the store refuses the dataset
        return int(stale[0])

    monkeypatch.setattr(plan, "general", general)
    monkeypatch.setattr(plan, "check_dataset", lambda name: (calls.append(f"check {name}"), stale.__setitem__(0, False)))
    monkeypatch.setattr(plan, "evaluation_complete", lambda *_: True)
    monkeypatch.setattr(plan, "comparison", lambda policy, name: (tmp_path / "outputs" / "compare" / f"{name}.txt", tmp_path / "outputs" / "compare" / f"{name}.request.json", {}))
    plan.evaluate(policy, policy["evaluations"][0])
    assert calls == ["compare_p__e", "check d", "compare_p__e"] and (tmp_path / "outputs" / "compare" / "p__e.request.json").is_file()
    plan.evaluate(policy, policy["evaluations"][0])
    assert len(calls) == 3  # made and current
    (tmp_path / "outputs" / "compare" / "p__e.txt").write_text("The dataset d changed after it entered the store")  # what the machine of 25 December holds
    plan.evaluate(policy, policy["evaluations"][0])
    assert calls[3:] == ["compare_p__e"]


def test_success_inside_and_outside_the_gaps() -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import coverage_effect

    assert stats.fisher_exact(1, 9, 11, 12) == pytest.approx(0.000370836593747)  # as scipy.stats.fisher_exact
    assert stats.fisher_exact(3, 4, 1, 4) == pytest.approx(0.4857143)  # the lady tasting tea
    assert stats.fisher_exact(0, 5, 0, 7) == 1.0
    cells = [{"x_range": [0.0, 0.05], "y_range": [0.0, 0.05]}, {"x_range": [0.05, 0.10], "y_range": [0.0, 0.05]}]
    assert coverage_effect.cell_at(cells, 0.05, 0.02) is cells[1] and coverage_effect.cell_at(cells, 0.2, 0.0) is None
    result = coverage_effect.split({0: True, 1: True, 2: False}, {0: True, 1: False, 2: False})
    assert result["covered"] == {"runs": 2, "successes": 1} and result["gap"] == {"runs": 1, "successes": 0} and result["p"] == pytest.approx(1.0)
    assert coverage_effect.split({0: True}, {0: True})["p"] is None  # nothing to compare


def test_the_moments_of_a_rollout_and_the_stop_of_a_demonstration() -> None:
    import dwell_analysis
    import rollout_strip

    way = np.zeros((101, 3))
    way[20:60, 2], way[60:81, 2] = 0.2, 0.2  # lifted at 20, set down after 80
    way[:, 0] = np.interp(np.arange(101), [0, 20, 60, 100], [0.0, 0.0, 0.5, 0.5])
    goal = np.tile([0.5, 0.0, 0.0], (101, 1))
    trace = {f"{n}_{axis}": a[:, i] for n, a in (("mug", way), ("coaster", goal)) for i, axis in enumerate("xyz")}
    trace["action_7"] = np.where((np.arange(101) > 15) & (np.arange(101) < 81), -1.0, 1.0)  # closed from 16 to 80
    assert rollout_strip.moments(trace, "mug", "coaster") == [("start", 0), ("lifted", 20), ("half way", 41), ("above the target", 56), ("end", 100)]  # within 6 cm, as in failure_analysis
    assert dwell_analysis.steps_above(way, goal) == 23  # from 58 to 80
    late = {k: np.concatenate([np.repeat(v[:1], 100), v]) for k, v in trace.items()}  # lifted at 120, but the fingers closed for the first time at 30
    late["action_7"][30:50] = -1.0
    assert rollout_strip.moments(late, "mug", "coaster")[:3] == [("start", 0), ("first attempt", 45), ("lifted", 120)]
    still = {k: np.zeros(101) for k in trace}
    assert [step for _, step in rollout_strip.moments(still, "mug", "coaster")] == [0, 25, 50, 75, 100]


def test_the_default_evaluation_has_the_ranges_of_the_task() -> None:
    import re

    numbers = lambda text: [float(x) for x in re.findall(r"(?<![\w.])-?\d+\.\d+", text)]  # noqa: E731
    task = (ROOT / "packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py").read_text()
    ours = (ROOT / "eval/cup_stacking_default_eval.py").read_text()
    for start, end, first in (("pose_ranges=", "min_distance", 'pose_ranges={'), ("intensity_range=", "\n", None), ("color_temperature_range=", "\n", None)):
        a, b = (numbers(t[t.index(start):][: t[t.index(start):].index(end)]) for t in (task, ours.replace("        )\n", "min_distance")))
        assert a and b[: len(a)] == a, start
    assert [numbers(m) for m in re.findall(r"init_state=RigidObjectCfg.InitialStateCfg\(pos=(\([^)]*\))", task)] == [numbers(m) for m in re.findall(r"init_state.pos = (\([^)]*\))", ours)]
    assert numbers(re.search(r"reference_weights: .*", task)[0]) == numbers(re.search(r"weights=.*", ours)[0]) == [0.99, 0.01]


def test_the_first_videos_of_a_run_have_the_full_size(tmp_path: Path) -> None:
    import torch
    from simulator.utils import rollout_trace

    tracer = rollout_trace.RolloutTracer(tmp_path)
    obs = {"policy": {camera: torch.zeros(1, 480, 640, 3, dtype=torch.uint8) for camera in ("front", "wrist")}}
    going = torch.zeros(1, dtype=torch.bool)
    for number, (shape, fps, count) in enumerate([((480, 1280, 3), 30, 20)] * rollout_trace.FULL_VIDEOS + [((240, 640, 3), 15, 10)]):
        tracer.episodes = [rollout_trace._Episode()]
        for _ in range(40):
            tracer.episodes[0].rows.append(np.zeros(13, np.float32))
            tracer._after_step((obs, None, going, going, {}))
        episode = tracer.episodes[0]
        assert (episode.frames[0].shape, episode.fps, len(episode.frames)) == (shape, fps, count), number
        tracer.videos_written += 1  # save() counts it


def test_a_repeated_part_of_an_evaluation_is_compared_by_rollout(tmp_path: Path) -> None:
    import compare_reruns

    runs = [{"status": s, "factors": {"object_position": {"mug": [0.5 + 0.01 * i, 0.3, 0.0]}}} for i, s in enumerate(("succeeded", "failed", "succeeded"))]
    write_runs(tmp_path / "all.jsonl", runs)
    write_runs(tmp_path / "part.jsonl", [runs[0], {**runs[1], "status": "succeeded"}])
    result = compare_reruns.compare(tmp_path / "part.jsonl", tmp_path / "all.jsonl")
    assert (result["episodes"], result["same_starts"], result["same_outcomes"]) == (2, 2, 1)
    with pytest.raises(SystemExit, match="does not have"):
        compare_reruns.compare(tmp_path / "all.jsonl", tmp_path / "part.jsonl")


def test_how_far_the_mug_went_aside_is_counted_whatever_the_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import route_analysis

    around, over = desk_trace([(0.5, 0.32), (0.68, 0.2), (0.68, -0.2), (0.5, -0.32)], {"tablet": (0.5, 0.0)}), desk_trace([(0.5, 0.32), (0.5, -0.32)], {"tablet": (0.5, 0.0)})
    for trace in (around, over):
        trace["coaster_x"][:], trace["coaster_y"][:] = 0.5, -0.32
    monkeypatch.setattr(route_analysis, "read_evaluation", lambda *a: ([{"episode": k, "status": "succeeded", "factors": {}} for k in (0, 1)], {0: "around", 1: "over"}))
    monkeypatch.setattr(route_analysis, "load_trace", {"around": around, "over": over}.get)
    result = route_analysis.analyse("e", tmp_path, tmp_path, geometry)
    assert (result["classes"]["around"], result["classes"]["above"], result["went_aside"]) == (1, 1, 1)


def test_mugs_that_were_never_lifted_are_counted_near_and_far(tmp_path: Path) -> None:
    import report_numbers

    def rows(classes: str) -> list[dict]:  # x: never lifted, .: succeeded, o: another failure; every second mug stands near the robot
        return [{"episode": k, "start": {"mug": [0.45 if k % 2 == 0 else 0.55, 0.3, 0.0]}, **({"class": {"x": "never lifted", "o": "rule broken"}[c]} if c != "." else {})} for k, c in enumerate(classes)]

    evaluations = [{"evaluation": f"{p}__{e}", "rows": rows(c if e == "towel" else "...")} for p, c in (("act_desk_v1", "...o"), ("act_desk_v1_s2", "xx.o")) for e in ("tablet", "towel", "laptop")]
    (tmp_path / "failures.json").write_text(json.dumps(evaluations))
    found = report_numbers.never_lifted(tmp_path / "failures.json", {})
    assert (found["seeds.act_desk_v1.never_lifted"], found["seeds.act_desk_v1.episodes"]) == (0, 10)
    assert (found["seeds.act_desk_v1_s2.never_lifted"], found["seeds.act_desk_v1_s2.never_lifted_near"], found["seeds.act_desk_v1_s2.near"]) == (2, 1, 6)
    assert report_numbers.never_lifted(tmp_path / "missing.json", {}) == {}
