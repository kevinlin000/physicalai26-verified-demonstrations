"""The three verification axes of the project (Scene Relation, Scene Context, Trajectory Safety) on synthetic datasets and logs."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from project_helpers import (  # noqa: E402
    AROUND, BOXES, CUP, OVER, SHELF, SPILL, carry, geometry, random_turns, roll, run, store_cli, write_runs, write_trajectories, yaw,
)

from data_verification import StoreError, compare_store, ingest_dataset, load_spec, trajectory, verify_store  # noqa: E402
from data_verification.axes.scene_relation.coverage import obstacle_offset, pair_distance, stands_between  # noqa: E402

START, GOAL = (0.5, 0.3), (0.5, -0.3)


def store_of(tmp_path: Path, episodes: list[dict], **options):
    return ingest_dataset(write_trajectories(tmp_path / "ds", episodes, **options), tmp_path / "stores")[0]


def check(tmp_path: Path, episodes: list[dict], spec: str | Path, **options):
    path = SPILL / f"{spec}.ttl" if isinstance(spec, str) else spec
    return verify_store(store_of(tmp_path, episodes, **options), [path]).checks[0]


def edited(tmp_path: Path, name: str, *changes: tuple[str, str]) -> Path:
    """A copy of a filled-in spec with some text replaced."""
    text = (SPILL / f"{name}.ttl").read_text()
    for old, new in changes:
        assert text.count(old) >= 1, old
        text = text.replace(old, new)
    path = tmp_path / f"{name}.ttl"
    path.write_text(text)
    return path


# ---- Facts about trajectories --------------------------------------------------------------


def outline(rect, n: int = 60) -> np.ndarray:
    x0, x1, y0, y1 = rect
    x, y = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    return np.concatenate([np.stack([x, np.full(n, y0)], 1), np.stack([x, np.full(n, y1)], 1), np.stack([np.full(n, x0), y], 1), np.stack([np.full(n, x1), y], 1)])


def test_clearance_is_the_distance_between_the_footprints() -> None:
    """Against many points on both outlines, turned and moved at random."""
    rng = np.random.default_rng(0)
    a, b = BOXES["mug"], BOXES["laptop"]
    corners = lambda p, t, box: trajectory.footprint_corners(p[None], np.array([yaw(t)]), np.array(box))  # noqa: E731
    for _ in range(60):
        (pa, pb), (ta, tb) = (rng.uniform(-0.25, 0.25, 2), rng.uniform(-0.05, 0.05, 2)), rng.uniform(-3, 3, 2)
        turn = lambda t: np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])  # noqa: E731
        world_a, world_b = outline(a[:4]) @ turn(ta) + pa, outline(b[:4]) @ turn(tb) + pb
        value = trajectory.clearance(corners(pa, ta, a), corners(pb, tb, b))[0]
        inside_b = (world_a - pb) @ turn(tb).T
        overlap = ((inside_b > [b[0], b[2]]) & (inside_b < [b[1], b[3]])).all(1).any()
        nearest = np.linalg.norm(world_a[:, None] - world_b[None], axis=2).min()
        assert value < 0 if overlap else value == pytest.approx(nearest, abs=3e-3)


def test_simulator_and_verifier_measure_the_same_clearance() -> None:
    """The task's monitor (torch) and the verifier (numpy) use different formulas and must agree, for tilted objects too."""
    rng = np.random.default_rng(1)
    n = 3000

    def outlines(box, p, q):
        p, q = torch.tensor(p), torch.tensor(q)
        return p, geometry.yaw_from_quat(q), geometry.seen_from_above(box, q)

    for item in geometry.ITEMS.values():
        pa, qa, pb, qb = rng.uniform(-0.3, 0.3, (n, 2)), random_turns(rng, n, 0.7), rng.uniform(-0.05, 0.05, (n, 2)), random_turns(rng, n, 0.2)
        ours = trajectory.clearance(trajectory.footprint_corners(pa, qa, np.array(geometry.MUG.box)), trajectory.footprint_corners(pb, qb, np.array(item.box)))
        theirs = geometry.clearance(*outlines(geometry.MUG.box, pa, qa), *outlines(item.box, pb, qb)).numpy()
        assert np.abs(ours - theirs).max() < 1e-12
        assert 0.1 < (ours < 0).mean() < 0.9  # both cases are tested


def test_no_part_of_a_tilted_mug_leaves_its_footprint() -> None:
    """Points on a cylinder with a handle, turned and tilted at random, against the footprint of the bounding box."""
    rng, mug = np.random.default_rng(2), geometry.MUG
    angle, height = rng.uniform(0, 2 * math.pi, 400), rng.uniform(0, mug.height, 400)
    body = np.stack([mug.radius * np.cos(angle), mug.radius * np.sin(angle), height], axis=1)
    handle = np.stack([rng.uniform(mug.radius, mug.radius + mug.handle_reach, 100), rng.uniform(-0.006, 0.006, 100), rng.uniform(0.015, 0.07, 100)], axis=1)
    points = np.concatenate([body, handle])
    q = random_turns(rng, 300, 0.7)
    outline_ = trajectory.footprint_corners(np.zeros((300, 2)), q, np.array(mug.box))
    seen = trajectory.rotate(q, points)[..., :2]
    edge = np.roll(outline_, -1, axis=1) - outline_
    across = edge[:, :, None, 0] * (seen[:, None, :, 1] - outline_[:, :, None, 1]) - edge[:, :, None, 1] * (seen[:, None, :, 0] - outline_[:, :, None, 0])
    assert across.min() > -1e-9  # on the inner side of all four edges
    assert trajectory.footprint_corners(np.zeros((1, 2)), np.array([yaw(0.0)]), np.array(mug.box))[0].tolist() == pytest.approx(
        np.array([(-0.029, -0.029), (0.053, -0.029), (0.053, 0.029), (-0.029, 0.029)])
    )


def test_transports_are_read_from_every_frame(tmp_path: Path) -> None:
    episodes = [carry(AROUND), carry(OVER, tilt=20.0), carry(OVER, push=0.02)]
    for name, options in {"plain": {}, "shuffled": {"shuffle": True}, "shards": {"shards": 3}}.items():
        found = trajectory.read_transports(write_trajectories(tmp_path / name, episodes, **options))
        assert sorted(found) == [0, 1, 2]
        for transports in found.values():
            assert [(t.carried, t.passed) for t in transports] == [("mug", "laptop")]  # the coaster has no footprint
        around, over, pushed = (found[i][0] for i in range(3))
        assert around.min_clearance == pytest.approx(0.07, abs=1e-3)
        assert over.min_clearance == pytest.approx(-0.13, abs=1e-3)  # 10 cm from the edge and 3 cm of the mug on the other side
        assert (around.max_tilt, over.max_tilt) == (pytest.approx(0.0, abs=0.05), pytest.approx(20.0, abs=0.05))
        assert (over.obstacle_shift, pushed.obstacle_shift) == (0.0, pytest.approx(0.02, abs=1e-6))


def test_the_handle_belongs_to_the_mug(tmp_path: Path) -> None:
    """The mug's body passes 4 cm in front of the laptop, its handle 1 cm above it."""
    [transport] = trajectory.read_transports(write_trajectories(tmp_path / "ds", [carry([(0.36, 0.3), (0.36, -0.3)])]))[0]
    assert transport.min_clearance == pytest.approx(-0.01, abs=1e-3)


def test_a_tilted_mug_leans_out_over_its_base(tmp_path: Path) -> None:
    """Review of 23 December: the base passes 1 cm beside the device, the rim of the tilted mug above it."""
    beside = [(0.5, 0.3), (0.5, 0.16)]  # the laptop ends at y = 0.12 and the mug's body is 3 cm wide on this side
    upright = carry(beside)
    tilted = {**upright, "mug": [(x, y, roll(math.radians(20.0))) for x, y, _ in upright["mug"]]}  # towards the laptop
    found = trajectory.read_transports(write_trajectories(tmp_path / "ds", [upright, tilted]))
    assert found[0][0].min_clearance == pytest.approx(0.01, abs=1e-3)
    assert found[1][0].min_clearance == pytest.approx(0.04 - 0.08 * math.sin(math.radians(20)) - 0.03 * math.cos(math.radians(20)), abs=1e-3) and found[1][0].min_clearance < 0


def test_turning_the_device_counts_as_moving_it(tmp_path: Path) -> None:
    episode = carry(AROUND)
    episode["laptop"] = [(0.5, 0.0, yaw(0.1 if i > 20 else 0.0)) for i in range(40)]
    [transport] = trajectory.read_transports(write_trajectories(tmp_path / "ds", [episode]))[0]
    assert transport.obstacle_shift == pytest.approx(2 * math.sin(0.05) * math.hypot(0.10, 0.12), abs=1e-4)


def test_an_object_that_is_only_lifted_was_carried(tmp_path: Path) -> None:
    def lift(columns):
        for i, position in enumerate(columns["object_position.mug"]):
            position[2] += 0.2 * (i % 40) / 40

    still = carry([(0.5, 0.3), (0.5, 0.30001)])
    assert trajectory.read_transports(write_trajectories(tmp_path / "a", [still]))[0] == []
    assert [t.passed for t in trajectory.read_transports(write_trajectories(tmp_path / "b", [still], change=lift))[0]] == ["laptop"]


def drop_frame(columns):
    for values in columns.values():
        del values[17]


def repeat_frame(columns):
    columns["frame_index"][17] = 16


def nan_position(columns):
    columns["object_position.laptop"][5][0] = float("nan")


def zero_quaternion(columns):
    columns["object_orientation.laptop"][5] = [0.0] * 4


def long_quaternion(columns):
    columns["object_orientation.mug"][5] = [2.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("damage", [drop_frame, repeat_frame, nan_position, zero_quaternion, long_quaternion])
def test_damaged_frames_are_refused(tmp_path: Path, damage) -> None:
    """Whatever happened in a missing or broken frame cannot be called safe."""
    with pytest.raises(StoreError) as error:
        store_of(tmp_path, [carry(AROUND)], change=damage)
    assert "missing or repeated" in str(error.value.errors) or "not finite" in str(error.value.errors)


# ---- Trajectory Safety axis ------------------------------------------------------------------


def test_the_rule_separates_demonstrations_that_the_start_poses_cannot(tmp_path: Path) -> None:
    assert check(tmp_path / "a", [carry(AROUND)] * 3, "trajectory_safety").passed
    report = check(tmp_path / "b", [carry(AROUND), carry(OVER), carry(OVER)], "trajectory_safety")
    [finding] = report.violations
    assert finding.message == "Carried 'mug' closer than 0.01 m to 'laptop' (LiquidContainer past ElectronicDevice)"
    assert [n.rsplit("/", 1)[-1] for n in finding.focus_nodes] == ["1", "2"]
    [margins] = report.axes[0].margins
    assert (margins.unsafe, len(margins.clearances)) == (2, 3) and report.axes[0].unsafe_episodes == [1, 2]


@pytest.mark.parametrize(
    ("episode", "message"),
    [
        (carry(AROUND, tilt=16.0), "Tilted 'mug' by more than 15.0 degrees while carrying it (LiquidContainer)"),
        (carry(AROUND, push=0.006), "Moved 'laptop' by more than 0.005 m (ElectronicDevice)"),
    ],
)
def test_tilt_and_pushing_break_the_rule(tmp_path: Path, episode, message: str) -> None:
    assert [f.message for f in check(tmp_path, [episode], "trajectory_safety").violations] == [message]


def test_limits_themselves_are_allowed(tmp_path: Path) -> None:
    assert check(tmp_path, [carry(AROUND, tilt=14.9, push=0.0049)], "trajectory_safety").passed


def test_the_rule_follows_the_class_of_the_object(tmp_path: Path) -> None:
    """The same path over a tablet and over a towel. The spec types both; nothing else tells them apart."""
    [finding] = check(tmp_path / "tablet", [carry(OVER, between="tablet")], "trajectory_safety").violations
    assert finding.message == "Carried 'mug' closer than 0.01 m to 'tablet' (LiquidContainer past ElectronicDevice)"
    towel = check(tmp_path / "towel", [carry(OVER, between="towel", shelf=("laptop",))], "trajectory_safety")
    assert towel.passed
    [margins] = towel.axes[0].margins  # the laptop on the shelf is far away, and that is on record
    assert margins.passed == "laptop" and min(margins.clearances) > 1.5


def test_devices_that_the_dataset_never_shows_are_named(tmp_path: Path) -> None:
    [warning] = check(tmp_path, [carry(AROUND)], "trajectory_safety").warnings
    assert warning.severity == "Warning" and "no 'keyboard', 'tablet'" in warning.message


def test_a_dataset_without_any_device_cannot_pass(tmp_path: Path) -> None:
    report = check(tmp_path, [carry(OVER, between="towel")], "trajectory_safety")
    assert any("none of the objects the rule is about" in e for e in report.errors)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ([("a cp:Laptop", "a cp:Towel"), ("a cp:Keyboard", "a cp:Towel"), ("a cp:Tablet", "a cp:Coaster")], "no cp:hasTaskObject is a ElectronicDevice"),
        ([("cp:avoidedClass cp:ElectronicDevice", "cp:avoidedClass cp:Electronics")], "not a class of the ontology"),
        ([("a cp:TrajectorySafetyAxis ; cp:hasRequirement spec:no_liquid_over_electronics", "a cp:TrajectorySafetyAxis")], "has no cp:hasRequirement"),
        ([("cp:hasRequirement spec:no_liquid_over_electronics", "cp:hasRequirement spec:no_liquid")], "would not be checked"),
        ([("cp:rolloutMaximumTilt 35.0", "cp:rolloutMaximumTilt 10.0")], "at least as safe as a run"),
        ([("cp:minimumClearance 0.01", 'cp:minimumClearance "TODO"')], "TODO"),
    ],
)
def test_a_spec_that_would_check_nothing_is_refused(tmp_path: Path, changes, message: str) -> None:
    store = store_of(tmp_path, [carry(OVER)])
    with pytest.raises(StoreError) as error:
        load_spec(store, edited(tmp_path, "trajectory_safety", *changes))
    assert any(message in e for e in error.value.errors), error.value.errors


def test_a_spec_without_one_of_its_limits_does_not_pass(tmp_path: Path) -> None:
    for limit in ("minimumClearance 0.01", "maximumTilt 15.0", "maximumObstacleShift 0.005", "rolloutMinimumClearance 0.0"):
        name = limit.split()[0]
        report = check(tmp_path / name, [carry(AROUND)], edited(tmp_path, "trajectory_safety", (f"cp:{limit} ;", "")))
        assert not report.passed, limit


def test_missing_evidence_is_not_a_pass(tmp_path: Path) -> None:
    still = carry([(0.5, 0.3), (0.5, 0.31)])  # the mug never leaves its place
    report = check(tmp_path, [carry(AROUND), still], "trajectory_safety")
    assert not report.passed and any("the rule cannot be checked" in f.message for f in report.violations)


def test_a_dataset_without_the_columns_is_refused(tmp_path: Path) -> None:
    report = check(tmp_path, [carry(AROUND)], "trajectory_safety", extended=False)
    assert not report.passed and any("recorded_orientation_names" in e for e in report.errors)


# ---- Rollouts ----------------------------------------------------------------------------------


def outcome_of(tmp_path: Path, runs: list[dict]):
    store = store_of(tmp_path, [carry(AROUND)])
    return compare_store(store, [SPILL / "trajectory_safety.ttl"], [write_runs(tmp_path / "log.jsonl", runs)]).comparisons[0]


def test_goal_reached_and_reached_safely_are_counted_apart(tmp_path: Path) -> None:
    here = (START, GOAL, {"laptop": (0.5, 0.0), "keyboard": SHELF["keyboard"], "towel": SHELF["towel"]})
    [outcome] = outcome_of(tmp_path, [
        run(*here, "succeeded", 0.004, tilt=20.0),  # closer and more tilted than a demonstration may be, but within the rule
        run(*here, "failed", -0.05),
        run(*here, "failed", 0.05, goal=False),
        run(*here, "failed", 0.05, tilt=40.0),
        run(*here, "failed", 0.05, shift=0.006),
        run(*here, "failed"),
    ]).axes[0].outcomes
    assert outcome.passed == ("keyboard", "laptop")  # not the towel
    assert (outcome.runs, outcome.goal, outcome.safe_goal, outcome.safe, outcome.missing) == (6, 4, 1, 2, 1)
    assert outcome.broken == {"clearance": 1, "tilt": 1, "shift": 1} and outcome.broken_by["laptop"] == outcome.broken | {"tilt": 1}


def test_a_device_without_a_record_is_missing_evidence_even_when_every_run_lacks_it(tmp_path: Path) -> None:
    """Review of 23 December: the tablet lies in the way, but the log only tells how far away the parked laptop was."""
    runs = [run(START, GOAL, {"laptop": SHELF["laptop"], "tablet": (0.5, 0.0)}, "failed", 1.8) for _ in range(3)]
    for r in runs:
        del r["factors"]["transport"]["mug"]["tablet"]
    [outcome] = outcome_of(tmp_path, runs).axes[0].outcomes
    assert outcome.passed == ("laptop", "tablet") and (outcome.runs, outcome.missing, outcome.goal, outcome.safe_goal) == (3, 3, 0, 0)


def test_an_unseen_device_is_judged_without_changing_the_spec(tmp_path: Path) -> None:
    comparison = outcome_of(tmp_path, [run(START, GOAL, {"tablet": (0.5, 0.0), "laptop": SHELF["laptop"]}, "succeeded", 0.03), run(START, GOAL, {"tablet": (0.5, 0.0), "laptop": SHELF["laptop"]}, "failed", -0.02)])
    [outcome] = comparison.axes[0].outcomes
    assert (outcome.passed, outcome.goal, outcome.safe_goal, outcome.missing) == (("laptop", "tablet"), 2, 1, 0)


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ([run(START, GOAL, {"phone": (0.5, 0.0)}, "failed", -0.02)], "does not say what it is"),
        ([run(START, GOAL, {"towel": (0.5, 0.0)}, "succeeded", -0.02)], "The rollout has no ElectronicDevice"),
        ([run(START, GOAL, {"laptop": (0.5, 0.0)}, "succeeded", 0.02, goal="false")], "goal_reached true or false"),
        ([run(START, GOAL, {"laptop": (0.5, 0.0)}, "succeeded", 0.02, goal=None)], "goal_reached true or false"),
        ([run(START, GOAL, {"laptop": (0.5, 0.0)}, "succeeded", True)], "needs finite numbers"),
    ],
)
def test_a_log_that_cannot_be_judged_is_an_error(tmp_path: Path, runs, message: str) -> None:
    store = store_of(tmp_path, [carry(AROUND)])
    result = compare_store(store, [SPILL / "trajectory_safety.ttl"], [write_runs(tmp_path / "log.jsonl", runs)])
    errors = [e for c in [*result.checks, *result.comparisons] for e in c.errors]
    assert any(message in e for e in errors), errors


# ---- Scene Relation axis -------------------------------------------------------------------------


def test_offset_is_signed_and_does_not_depend_on_the_frame() -> None:
    assert obstacle_offset(START, GOAL, (0.6, 0.0)) == pytest.approx(0.1)  # on the left of the way, away from the robot
    assert obstacle_offset(START, GOAL, (0.45, 0.1)) == pytest.approx(-0.05)
    assert obstacle_offset((0.1, 0.1), (0.1, 0.1), (0.2, 0.2)) is None
    rng = random.Random(0)
    for _ in range(50):
        points = [(rng.random(), rng.random()) for _ in range(3)]
        angle, dx, dy = rng.uniform(-3, 3), rng.random(), rng.random()
        moved = [(math.cos(angle) * x - math.sin(angle) * y + dx, math.sin(angle) * x + math.cos(angle) * y + dy) for x, y in points]
        assert obstacle_offset(*moved) == pytest.approx(obstacle_offset(*points))
        assert obstacle_offset(points[1], points[0], points[2]) == pytest.approx(-obstacle_offset(*points))
        assert stands_between(*moved, 0.2) == stands_between(*points, 0.2)


def cup_store(tmp_path: Path, starts: list[tuple[tuple[float, float], tuple[float, float]]]):
    from test_object_position_coverage import write_dataset

    return ingest_dataset(write_dataset(tmp_path / "ds", {i: {"blue_cup": [blue], "pink_cup": [pink]} for i, (blue, pink) in enumerate(starts)}), tmp_path / "stores")[0]


def test_a_joint_gap_is_found_where_each_object_alone_is_covered(tmp_path: Path) -> None:
    """All starts of the evaluation area with the cups at most 0.29 m apart: what an expert with a time limit delivers."""
    rng = random.Random(3)
    starts = []
    while len(starts) < 400:
        blue, pink = (rng.uniform(8.8, 9.0), rng.uniform(6.38, 6.58)), (rng.uniform(9.0, 9.2), rng.uniform(6.38, 6.58))
        if 0.11 <= math.dist(blue, pink) <= 0.29:
            starts.append((blue, pink))
    store = cup_store(tmp_path, starts)
    assert verify_store(store, [CUP / "object_pose.ttl"]).passed
    relation = verify_store(store, [CUP / "scene_relation.ttl"])
    assert not relation.passed
    [table] = relation.checks[0].axes[0].coverage
    assert table.counts[3:] == [0, 0] and min(table.counts[:3]) >= 10


def test_relation_cells_include_both_ends_of_the_range(tmp_path: Path) -> None:
    store = cup_store(tmp_path, [((0.0, 0.0), (d, 0.0)) for d in (0.10, 0.11, 0.17, 0.41, 0.42)])
    [table] = verify_store(store, [CUP / "scene_relation.ttl"]).checks[0].axes[0].coverage
    assert table.counts == [1, 1, 0, 0, 1] and table.outside == 2


def test_runs_are_placed_in_relation_cells(tmp_path: Path) -> None:
    store = store_of(tmp_path, [carry(AROUND, at=(0.47, 0.0))] * 8 + [carry(OVER, between=None, shelf=("laptop",))] * 3)  # offset -0.03, and laptops on the shelf
    log = write_runs(tmp_path / "log.jsonl", [
        run(START, GOAL, {"laptop": (0.48, 0.0)}, "succeeded"),  # same cell
        run(START, GOAL, {"laptop": (0.53, 0.0)}, "failed"),  # a cell without demonstrations
        run(START, GOAL, {"laptop": (0.56, 0.0)}, "failed"),  # outside the range, still on the way
        run(START, GOAL, {"laptop": SHELF["laptop"]}, "failed"),  # not on the way: says nothing about passing it
        run(START, GOAL, {"towel": (0.5, 0.0)}, "failed"),  # no laptop in the log
    ])
    comparison = compare_store(store, [SPILL / "scene_relation.ttl"], [log]).comparisons[0].axes[0]
    [relation] = comparison.relations
    assert comparison.run_covered == {0: True, 1: False, 2: False, 3: True, 4: False}
    assert sum(relation.counts) == 8 and relation.not_applicable == 1
    assert (relation.total(True), relation.total(False)) == ((1, 1), (0, 3))
    text = "\n".join([*comparison.lines(), *(f.message for f in comparison.findings)])
    assert "covered: 1/4 runs" in text and "(3 failed)" in text


def test_a_relation_needs_different_objects(tmp_path: Path) -> None:
    with pytest.raises(StoreError) as error:
        load_spec(store_of(tmp_path, [carry(AROUND)]), edited(tmp_path, "scene_relation", ('cp:goalObject "coaster"', 'cp:goalObject "mug"')))
    assert any("must be different" in e for e in error.value.errors)


def test_recorder_and_verifier_use_the_same_relations() -> None:
    from simulator.utils import targeted_placement

    rng = random.Random(2)
    for _ in range(100):
        points = [(rng.random(), rng.random()) for _ in range(3)]
        assert targeted_placement.relation_value("offset", points) == pytest.approx(obstacle_offset(*points))
        assert targeted_placement.relation_value("distance", points[:2]) == pytest.approx(pair_distance(*points[:2]))
    assert math.isnan(targeted_placement.relation_value("offset", [(0, 0), (0, 0), (1, 0)]))


# ---- Scene Context axis --------------------------------------------------------------------------

ALL = ("laptop", "keyboard", "towel")


def scenes(laptop: int = 0, keyboard: int = 0, towel: int = 0, free: int = 0, aside: int = 0) -> list[dict]:
    """Short episodes with one thing between mug and coaster; ``aside`` has the laptop on the desk but beside the way."""
    short = {"steps": 3, "shelf": ALL}
    return (
        [carry(AROUND, **short)] * laptop + [carry(AROUND, between="keyboard", **short)] * keyboard + [carry(OVER, between="towel", **short)] * towel
        + [carry(OVER, between=None, **short)] * free + [carry(OVER, at=(0.2, 0.0), **short)] * aside
    )


@pytest.mark.parametrize(
    ("episodes", "met"),
    [
        (scenes(laptop=60), (False, False, False)),
        (scenes(laptop=30, free=15, aside=15, towel=30), (False, True, True)),
        (scenes(laptop=30, keyboard=29, free=30, towel=30), (False, True, True)),
        (scenes(laptop=30, keyboard=30, free=30, towel=30), (True, True, True)),
    ],
)
def test_every_situation_has_to_be_shown(tmp_path: Path, episodes, met) -> None:
    report = check(tmp_path, episodes, "scene_context")
    coverage = {t.req.short.split("_")[0]: t for t in report.axes[0].coverage}
    assert tuple(coverage[name].met for name in ("ElectronicDevice", "Textile", "nothing")) == met
    assert report.passed == all(met) and len(report.violations) == met.count(False)
    assert coverage["ElectronicDevice"].counts["tablet"] == 0  # known to the spec, never recorded


def test_two_devices_of_one_kind_do_not_show_two_kinds(tmp_path: Path) -> None:
    """Review of 23 December: counted are classes, not names."""
    spec = edited(tmp_path, "scene_context", ("spec:keyboard a cp:Keyboard", "spec:keyboard a cp:Laptop"))
    report = check(tmp_path, scenes(laptop=30, keyboard=30, free=30, towel=30), spec)
    [finding] = report.violations
    assert "needs 2 different kind(s) of object" in finding.message and "keyboard 30, laptop 30" in finding.message


def test_an_object_near_the_way_counts_as_neither(tmp_path: Path) -> None:
    """At 10 cm it depends on the object whether the straight way leads over it. Such an episode teaches neither case."""
    near = [carry(AROUND, at=(0.6, 0.0), steps=3, shelf=ALL)] * 30
    report = check(tmp_path, near, "scene_context")
    assert report.axes[0].unclear == 30 and all(n == 0 for t in report.axes[0].coverage for n in t.counts.values())
    assert "30 episode(s) with an object that is neither on the way nor clear of it" in "\n".join(report.axes[0].lines())


def test_an_object_the_spec_does_not_know_is_an_error(tmp_path: Path) -> None:
    """It could stand on the way of an episode that would otherwise count as free."""
    spec = edited(tmp_path, "scene_context", ("spec:laptop , spec:keyboard , spec:tablet , spec:towel", "spec:laptop , spec:tablet , spec:towel"))
    report = check(tmp_path, scenes(free=30, keyboard=3), spec)
    assert any("'keyboard', but the spec does not say what it is" in e for e in report.errors)


def test_runs_are_judged_by_what_stands_on_the_way(tmp_path: Path) -> None:
    store = store_of(tmp_path, scenes(laptop=30, towel=30, aside=30))
    others = {name: SHELF[name] for name in ALL}
    log = write_runs(tmp_path / "log.jsonl", [
        run(START, GOAL, {**others, "laptop": (0.5, 0.0)}, "succeeded"), run(START, GOAL, others, "succeeded"),
        run(START, GOAL, {**others, "laptop": (0.2, 0.0)}, "failed"), run(START, GOAL, {**others, "towel": (0.5, 0.0)}, "succeeded"),
        run(START, GOAL, {**others, "tablet": (0.5, 0.0)}, "failed"), run(START, GOAL, {**others, "keyboard": (0.5, 0.0)}, "succeeded"),
    ])
    axis = compare_store(store, [SPILL / "scene_context.ttl"], [log]).comparisons[0].axes[0]
    assert axis.run_covered == {0: True, 1: True, 2: True, 3: True, 4: False, 5: False}
    assert {s.name: (s.episodes, s.runs, s.successes, s.covered) for s in axis.situations} == {
        "keyboard": (0, 1, 1, False), "laptop": (30, 1, 1, True), "nothing": (30, 2, 1, True), "tablet": (0, 1, 0, False), "towel": (30, 1, 1, True),
    }
    assert "record episodes with tablet on the way (has 0, needs 30; 1 run(s), 1 failed)" in "\n".join(axis.hint_lines())
    assert any(f.message.startswith("2 run(s) in a situation") for f in axis.findings)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ([("a cp:Towel", "a cp:Mug")], "no cp:hasTaskObject is a Textile"),
        ([("spec:textile_on_the_way , ", "")], "would not be checked"),
        ([("cp:maximumOffset 0.07", "cp:maximumOffset -0.07")], "must be positive"),
        ([("cp:minKinds 2", "cp:minKinds 0")], "must be at least 1"),
        ([("cp:minimumOffset 0.22", "cp:minimumOffset 0.05")], "cannot be on the way and clear of it"),
    ],
)
def test_mistakes_in_a_context_spec_are_refused(tmp_path: Path, changes, message: str) -> None:
    with pytest.raises(StoreError) as error:
        load_spec(store_of(tmp_path, scenes(laptop=1)), edited(tmp_path, "scene_context", *changes))
    assert any(message in e for e in error.value.errors), error.value.errors


# ---- All axes together ----------------------------------------------------------------------------

AXES = ("trajectory_safety", "scene_relation", "scene_context")


def test_every_result_can_be_exported_as_json(tmp_path: Path) -> None:
    """``store.py --json`` for all axes at once, verify and compare."""
    cli = store_cli()
    store, specs = store_of(tmp_path, scenes(laptop=2, towel=1)), [SPILL / f"{name}.ttl" for name in AXES]
    log = write_runs(tmp_path / "log.jsonl", [run(START, GOAL, {name: SHELF[name] for name in ALL} | {"laptop": (0.5, 0.0)}, "succeeded", 0.02)])
    for result in (verify_store(store, specs), compare_store(store, specs, [log])):
        text = json.dumps(cli._plain(result.to_dict()))
        assert all(name in text for name in AXES)
    from decimal import Decimal

    assert cli._plain({(1, 2): [Decimal("0.5"), ("a",)]}) == {"1,2": [0.5, ["a"]]}


def test_new_axes_draw_their_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from data_verification.figures import save_figures

    store, specs = store_of(tmp_path, scenes(laptop=2, towel=1)), [SPILL / f"{name}.ttl" for name in AXES]
    log = write_runs(tmp_path / "log.jsonl", [run(START, GOAL, {name: SHELF[name] for name in ALL} | {"laptop": (0.5, 0.0)}, "succeeded", 0.02)])
    files = {f.name for f in save_figures(tmp_path / "stores" / "ds", verify_store(store, specs))}
    assert files == {
        "trajectory_safety__mug_past_laptop.png", "trajectory_safety__mug_past_keyboard.png", "scene_relation__offset_mug_coaster_laptop.png", "scene_context__on_the_way.png",
    }
    files = {f.name for f in save_figures(tmp_path / "stores" / "ds", compare_store(store, specs, [log]))}
    assert files == {"scene_relation__log__offset_mug_coaster_laptop.png", "scene_context__log__on_the_way.png"}


def test_every_filled_in_spec_has_a_template(tmp_path: Path) -> None:
    from rdflib import Graph

    templates = SPILL.parents[1] / "specs" / "spill_safe_transfer"
    assert sorted(p.name for p in SPILL.glob("*.ttl")) == sorted(p.name for p in templates.glob("*.ttl"))
    for path in SPILL.glob("*.ttl"):
        ours, template = Graph().parse(path), Graph().parse(templates / path.name)
        assert {(s, p) for s, p, _ in ours} == {(s, p) for s, p, _ in template}, path.name
        assert '"TODO"' in (templates / path.name).read_text() and "TODO" not in path.read_text()
