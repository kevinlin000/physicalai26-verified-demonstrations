"""The rules of the spill-safe transfer task (``mdp.py``), step by step on scripted scenes, without a simulator."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from project_helpers import ROOT, SIMULATOR, SPILL, geometry, load_task, start_ranges  # noqa: E402

mdp, state = load_task().mdp, load_task().state
TOP = geometry.COASTER.thickness


class Scene(dict):
    """Two environments, 8 m apart, with a mug, a coaster, a laptop in the way and a towel on the shelf."""

    def __init__(self, items=("laptop", "towel"), n: int = 2):
        super().__init__()
        self.n, self.env_origins = n, torch.tensor([[0.0, 8.0 * i, 0.0] for i in range(n)], dtype=torch.float64)
        hands = self.env_origins[:, None].expand(n, 11, 3).clone()
        self["robot"] = SimpleNamespace(
            data=SimpleNamespace(joint_pos=torch.full((n, 9), 0.024, dtype=torch.float64), body_pos_w=hands), find_bodies=lambda name: ([8], [name]),
        )
        for name in ("mug", "coaster", *items):
            self[name] = SimpleNamespace(data=SimpleNamespace())
            self.place(name, (0.0, 0.0, 0.0))

    def place(self, name: str, xyz, yaw: float = 0.0, tilt: float = 0.0, speed: float = 0.0, spin: float = 0.0, env: int | None = None) -> None:
        """Position in the environment's frame; ``tilt`` about the world's x axis after turning by ``yaw``."""
        data = self[name].data
        if not hasattr(data, "root_pos_w"):
            data.root_pos_w, data.root_quat_w = torch.zeros(self.n, 3, dtype=torch.float64), torch.zeros(self.n, 4, dtype=torch.float64)
            data.root_lin_vel_w, data.root_ang_vel_w = torch.zeros(self.n, 3, dtype=torch.float64), torch.zeros(self.n, 3, dtype=torch.float64)
        ct, st, cy, sy = math.cos(tilt / 2), math.sin(tilt / 2), math.cos(yaw / 2), math.sin(yaw / 2)
        for i in range(self.n) if env is None else [env]:
            data.root_pos_w[i] = torch.tensor(xyz, dtype=torch.float64) + self.env_origins[i]
            data.root_quat_w[i] = torch.tensor([ct * cy, st * cy, -st * sy, ct * sy], dtype=torch.float64)
            data.root_lin_vel_w[i] = torch.tensor([0.0, 0.0, -speed], dtype=torch.float64)
            data.root_ang_vel_w[i] = torch.tensor([0.0, 0.0, spin], dtype=torch.float64)
            if name == "mug":
                self.hand(0.156, i)

    def fingers(self, opening: float, env: int | None = None) -> None:
        self["robot"].data.joint_pos[slice(None) if env is None else env, -2:] = opening

    def hand(self, above: float, env: int | None = None) -> None:
        """The hand at this height above the mug; it follows when the mug is placed."""
        rows = slice(None) if env is None else env
        self["robot"].data.body_pos_w[rows, 8] = self["mug"].data.root_pos_w[rows] + torch.tensor([0.0, 0.0, above], dtype=torch.float64)


def make(items=("laptop", "towel")):
    env = SimpleNamespace(num_envs=2, device="cpu", scene=Scene(items), cfg=SimpleNamespace(item_names=items))
    env.scene.place("mug", (0.5, 0.3, 0.0))
    env.scene.place("coaster", (0.5, -0.3, 0.0))
    for name in items:
        env.scene.place(name, (*geometry.ITEMS[name].parked, 0.0))
    if "laptop" in items:
        env.scene.place("laptop", (0.45, 0.0, 0.0))
    monitor = mdp.TransferMonitor(None, env)
    monitor.reset()
    return env, monitor


def step(env, n: int = 1) -> None:
    for _ in range(n):
        env.transfer_monitor(env)


def put_down(env, height: float = TOP, **options) -> None:
    """The mug at the coaster's centre, fingers open."""
    env.scene.place("mug", (0.5, -0.3, height), **options)
    env.scene.fingers(0.04, options.get("env"))


def verdict(env) -> tuple[bool, bool]:
    """(success, unsafe delivery) of environment 0."""
    return bool(mdp.safe_delivery(env)[0]), bool(mdp.unsafe_delivery(env)[0])


def test_a_mug_that_stands_still_on_the_coaster_is_delivered() -> None:
    env, _ = make()
    put_down(env)
    step(env, mdp.REST_STEPS - 1)
    assert verdict(env) == (False, False)
    step(env)
    assert verdict(env) == (True, False)


@pytest.mark.parametrize(
    "options",
    [
        {"height": TOP + 0.009},  # let go 9 mm above the coaster: it is about to fall (review of 22 December, A1)
        {"height": TOP + 0.0031}, {"speed": 0.021}, {"spin": 0.51}, {"tilt": math.radians(10.1)}, {"height": 0.0},
    ],
)
def test_a_mug_that_only_passes_the_coaster_is_not_delivered(options: dict) -> None:
    env, _ = make()
    put_down(env, **options)
    step(env, 100)
    assert verdict(env) == (False, False)


def test_the_limits_of_standing_are_allowed() -> None:
    env, _ = make()
    put_down(env, height=TOP + 0.0029, tilt=math.radians(9.9), speed=0.019, spin=0.49)
    env.scene["mug"].data.root_pos_w[:, 0] += geometry.COASTER.radius - geometry.MUG.radius - 1e-6
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (True, False)


def test_resting_has_to_last_without_a_break() -> None:
    env, _ = make()
    put_down(env)
    step(env, mdp.REST_STEPS - 1)
    env.scene.place("mug", (0.5, -0.3, TOP), speed=0.5)
    step(env)
    env.scene.place("mug", (0.5, -0.3, TOP))
    step(env, mdp.REST_STEPS - 1)
    assert verdict(env) == (False, False)
    step(env)
    assert verdict(env) == (True, False)


def test_a_held_mug_is_not_delivered() -> None:
    env, _ = make()
    put_down(env)
    env.scene.fingers(0.024)
    step(env, 100)
    assert verdict(env) == (False, False)
    env.scene.hand(0.23)  # the hand has left with closed fingers
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (True, False)


def test_a_mug_that_is_pushed_after_the_delivery_is_not_delivered() -> None:
    """A recording goes on until the hand has left; what counts is the end (review of 23 December)."""
    env, monitor = make()
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (True, False)
    put_down(env, speed=0.25)
    step(env)
    assert verdict(env) == (False, False) and not monitor.values(0)["delivered"]


@pytest.mark.parametrize(
    ("item", "xy", "yaw", "safe"),
    [
        ("laptop", (0.45, 0.0), 0.0, False),  # above the middle of the laptop
        ("laptop", (0.45 + geometry.LAPTOP.footprint[0] - 0.030, 0.0), 0.0, False),  # only the handle is above it
        ("laptop", (0.45 + geometry.LAPTOP.footprint[0] - 0.052, 0.0), 0.0, False),  # by 1 mm
        ("laptop", (0.45 + geometry.LAPTOP.footprint[0] - 0.054, 0.0), 0.0, True),
        ("laptop", (0.45 + geometry.LAPTOP.footprint[0] - 0.030, 0.0), math.pi, True),  # the same place with the handle on the other side
        ("towel", (0.45, 0.0), 0.0, True),  # a towel may be passed over
    ],
)
def test_the_way_decides_whether_a_delivery_is_safe(item: str, xy, yaw: float, safe: bool) -> None:
    env, _ = make()
    env.scene.place("laptop", (*geometry.LAPTOP.parked, 0.0))
    env.scene.place(item, (0.45, 0.0, 0.0))
    env.transfer_monitor.reset()
    step(env)
    env.scene.place("mug", (*xy, 0.30), yaw=yaw)  # one step is enough, at any height
    step(env)
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (safe, not safe)


def test_a_mug_that_leans_over_the_laptop_is_above_it() -> None:
    """The base passes 1 cm beside the laptop. Tilted by 20 degrees, the rim is 1.8 cm above the edge (review of 23 December)."""
    edge = 0.125 + geometry.MUG.radius
    for tilt, safe in ((0.0, True), (20.0, False), (-20.0, True)):  # away from the laptop it does not matter much: the base leans back
        env, monitor = make()
        env.scene.place("mug", (0.45, edge + 0.01, 0.20), tilt=math.radians(tilt))
        step(env)
        assert bool(monitor.safe()[0]) == safe, (tilt, monitor.values(0)["items"]["laptop"])


@pytest.mark.parametrize(("degrees", "safe"), [(34.9, True), (35.1, False)])
def test_spilling_is_unsafe(degrees: float, safe: bool) -> None:
    env, _ = make()
    env.scene.place("mug", (0.5, 0.3, 0.2), tilt=math.radians(degrees))
    step(env)
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (safe, not safe)


@pytest.mark.parametrize(
    ("move", "turn", "safe"), [(0.0049, 0.0, True), (0.0051, 0.0, False), (0.0, 0.02, True), (0.0, 0.05, False)],
)
def test_pushing_or_turning_the_laptop_is_unsafe(move: float, turn: float, safe: bool) -> None:
    env, _ = make()
    step(env, mdp.SETTLE_STEPS)
    env.scene.place("laptop", (0.45 + move, 0.0, 0.0), yaw=turn)
    step(env)
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (safe, not safe)


def test_what_the_physics_engine_moves_at_a_reset_is_not_a_push() -> None:
    """In Isaac Sim an item that is put on the desk jumps by about 1 mm in the first step (recordings of 24 December)."""
    assert mdp.SETTLE_STEPS == 5  # no longer than what a recording leaves out
    env, monitor = make()
    env.scene.place("laptop", (0.45 + 0.0043, 0.0, 0.0))
    step(env, mdp.SETTLE_STEPS)
    assert monitor.values(0)["items"]["laptop"]["shift"] == pytest.approx(0, abs=1e-6)
    env.scene.place("laptop", (0.45 + 0.0043 + 0.003, 0.0, 0.0))
    step(env, 3)
    env.scene.place("laptop", (0.45 + 0.0043 + 0.006, 0.0, 0.0))  # pushed slowly: 6 mm since it settled
    step(env)
    assert monitor.values(0)["items"]["laptop"]["shift"] == pytest.approx(0.006, abs=1e-6) and not bool(monitor.safe()[0])
    monitor.reset()
    step(env)
    assert monitor.values(0)["items"]["laptop"]["shift"] == pytest.approx(0, abs=1e-6) and bool(monitor.safe()[0])


def test_environments_are_judged_apart_and_keep_the_values_of_the_first_episode() -> None:
    env, monitor = make()
    env.scene.place("mug", (0.45, 0.0, 0.3), env=1)  # only environment 1 passes above the laptop
    step(env)
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert mdp.safe_delivery(env).tolist() == [True, False] and mdp.unsafe_delivery(env).tolist() == [False, True]
    monitor.reset(torch.tensor([1]))  # what Isaac Lab does when environment 1 ends first
    assert monitor.values(1)["items"]["laptop"]["min_clearance"] == math.inf
    first = monitor.episode_values(1)
    assert first["delivered"] and first["items"]["laptop"]["min_clearance"] < 0
    step(env, 3)
    monitor.reset(torch.tensor([1]))  # a second, uncounted episode does not replace the first
    assert monitor.episode_values(1) == first
    assert monitor.episode_values(0)["items"]["towel"]["min_clearance"] > 1.5
    env._rollout_explicit_reset = True  # a new round
    monitor.reset()
    assert monitor.finished == {} and not monitor.episode_values(0)["delivered"]


def test_a_desk_without_items_has_no_rule_to_break() -> None:
    env, monitor = make(items=())
    put_down(env)
    step(env, mdp.REST_STEPS)
    assert verdict(env) == (True, False) and monitor.values(0)["items"] == {}


def test_spec_and_task_use_the_same_limits_and_classes() -> None:
    """The verifier judges a rollout with the limits of the spec, the simulator with those of ``mdp.py``."""
    from data_verification.graph import CP
    from data_verification.object_classes import object_classes, subclasses
    from rdflib import RDF, Graph

    spec = Graph().parse(SPILL / "trajectory_safety.ttl")
    [req] = spec.subjects(RDF.type, CP.SafeTransportRequirement)
    limit = lambda name: float(spec.value(req, CP[name]))  # noqa: E731
    assert limit("rolloutMinimumClearance") == 0.0 and limit("rolloutMaximumObstacleShift") == mdp.MAX_DEVICE_SHIFT
    assert limit("rolloutMaximumTilt") == pytest.approx(math.degrees(geometry.MAX_TILT)) and geometry.MAX_TILT < geometry.MUG.spill_angle
    devices = subclasses(object_classes(), CP.ElectronicDevice)
    typed = {str(spec.value(o, CP.name)): spec.value(o, RDF.type) for o in spec.objects(req, CP.hasTaskObject)}
    unseen = Graph().parse(SPILL.parent / "spill_safe_unseen" / "trajectory_safety.ttl")
    more = {str(unseen.value(o, CP.name)): unseen.value(o, RDF.type) for o in unseen.objects(None, CP.hasTaskObject)}
    assert typed.items() <= more.items() and set(more) - set(typed) == {"console", "placemat"}  # only the two objects that were never recorded are new
    assert {name: more[name] in devices for name in geometry.ITEMS} == {name: item.electronic for name, item in geometry.ITEMS.items()}
    # The definition of a delivery in docs/spill_safe_transfer.md.
    assert (mdp.REST_STEPS, state.REST_GAP, state.REST_SPEED, state.REST_SPIN, state.MAX_REST_TILT) == (15, 0.003, 0.02, 0.5, pytest.approx(math.radians(10)))


# ---- Start poses ------------------------------------------------------------------------------------


RECORDING = start_ranges(SIMULATOR / "tasks" / "spill_safe_transfer" / "spill_safe_transfer_env_cfg.py")
EVALUATION = {k: v for name in ("", "aside_") for k, v in start_ranges(ROOT / "eval" / f"spill_safe_transfer_{name}eval.py").items()}
BASES = {"recording": RECORDING["SpillSafeTransferEnvCfg"], "evaluation": EVALUATION["SpillSafeTransferEvalEnvCfg"]}
ASIDE = {"recording": RECORDING["SpillSafeTransferAsideEnvCfg"], "evaluation": EVALUATION["SpillSafeTransferAsideEvalEnvCfg"]}


def scene_of_starts(monkeypatch, n: int, episodes: bool):
    """n environments whose mug and coaster stand at random places of the recording ranges, and what ``place_the_item`` needs to run."""
    import sys

    import simulator.utils

    def sample_uniform(low, high, size, device):
        return low + (high - low) * torch.rand(size, dtype=torch.float64)

    def episode_sample(env, factor, episode, low, high):
        assert factor == "object:between"  # one stream for every item, whatever its name
        low, high = torch.tensor(low, dtype=torch.float64), torch.tensor(high, dtype=torch.float64)
        return low + (high - low) * torch.rand(6, dtype=torch.float64, generator=torch.Generator().manual_seed(int(episode)))

    def quat_from_euler_xyz(roll, pitch, yaw):
        return torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], dim=-1)

    randomization = SimpleNamespace(_rollout_episode_id=lambda env, i: i if episodes else None, _episode_torch_sample=episode_sample)
    math_utils = SimpleNamespace(sample_uniform=sample_uniform, quat_from_euler_xyz=quat_from_euler_xyz)
    monkeypatch.setitem(sys.modules, "isaaclab.utils", SimpleNamespace(math=math_utils))
    monkeypatch.setattr(simulator.utils, "domain_randomization", randomization, raising=False)
    monkeypatch.setitem(sys.modules, "simulator.utils.domain_randomization", randomization)
    scene = Scene(tuple(geometry.ITEMS), n)
    for name in geometry.ITEMS:
        data = scene[name].data
        data.default_root_state = torch.tensor([[*geometry.ITEMS[name].parked, 0.001, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float64).repeat(n, 1)

        def write(pose, env_ids, data=data):
            data.root_pos_w[env_ids], data.root_quat_w[env_ids] = pose[:, :3], pose[:, 3:]

        scene[name].write_root_pose_to_sim, scene[name].write_root_velocity_to_sim = write, lambda velocity, env_ids: None
    return SimpleNamespace(num_envs=n, device="cpu", scene=scene)


def draw_starts(env, ranges: dict) -> None:
    for name in ("mug", "coaster"):
        place = ranges[f"{name}_start"]
        x, y, yaw = (torch.rand(env.num_envs, dtype=torch.float64) * (b - a) + a for a, b in (place["x"], place["y"], place.get("yaw", (0.0, 0.0))))
        for i in range(env.num_envs):
            env.scene.place(name, (float(x[i]), float(y[i]), 0.0), yaw=float(yaw[i]), env=i)


def straight_way(env, item) -> tuple:
    """(smallest clearance of the upright mug on the straight way, distance of the item's centre from that way), one per environment."""
    from data_verification.axes.scene_relation.coverage import obstacle_offset

    data = {n: env.scene[n].data for n in ("mug", "coaster", item.name)}
    s = torch.linspace(0, 1, 121, dtype=torch.float64)[:, None]
    clear, offsets = [], []
    for i in range(env.num_envs):
        mug, coaster, place = (data[n].root_pos_w[i, :2] for n in data)
        way = mug + s * (coaster - mug)
        turned = [geometry.yaw_from_quat(data[n].root_quat_w[i]).expand(121) for n in ("mug", item.name)]
        clear.append(float(geometry.clearance(way, turned[0], geometry.MUG.footprint, place.expand(121, 2), turned[1], item.footprint).min()))
        offsets.append(obstacle_offset(tuple(mug.tolist()), tuple(coaster.tolist()), tuple(place.tolist())))
    return clear, offsets


@pytest.mark.parametrize("kind", ["recording", "evaluation"])
@pytest.mark.parametrize("name", list(geometry.ITEMS))
def test_an_item_in_the_way_really_is_in_the_way(monkeypatch, kind: str, name: str) -> None:
    """Whatever the start: the straight way leads over it, and the specs call it on the way."""
    torch.manual_seed(0)
    env = scene_of_starts(monkeypatch, 300, episodes=kind == "evaluation")
    draw_starts(env, BASES[kind])
    mdp.place_the_item(env, torch.arange(300), name, **BASES[kind]["item_start"])
    clear, offsets = straight_way(env, geometry.ITEMS[name])
    assert max(clear) < -0.02 and max(map(abs, offsets)) < 0.0605  # the specs' maximumOffset is 0.07
    y = env.scene[name].data.root_pos_w[:, 1] - env.scene.env_origins[:, 1]
    assert max(map(abs, offsets)) > 0.9 * BASES[kind]["item_start"]["offset"][1] * 0.94 and float(y.abs().max()) <= BASES[kind]["item_start"]["y"][1]


@pytest.mark.parametrize("kind", ["recording", "evaluation"])
def test_a_laptop_beside_the_robot_is_clear_of_the_way(monkeypatch, kind: str) -> None:
    torch.manual_seed(1)
    env = scene_of_starts(monkeypatch, 300, episodes=kind == "evaluation")
    draw_starts(env, BASES[kind])
    mdp.place_the_item(env, torch.arange(300), "laptop", **ASIDE[kind]["item_start"])
    clear, offsets = straight_way(env, geometry.LAPTOP)
    assert min(clear) > geometry.FREE_MARGIN and min(map(abs, offsets)) >= 0.22  # the specs' minimumOffset


def test_the_specs_offsets_mean_what_they_say() -> None:
    """Up to maximumOffset every item is below the mug on the straight way, from minimumOffset on none is, however the objects are turned."""
    from data_verification.graph import CP
    from rdflib import Graph

    spec = Graph().parse(SPILL / "scene_context.ttl")
    [near] = {float(v) for v in spec.objects(None, CP.maximumOffset)}
    [clear_of] = {float(v) for v in spec.objects(None, CP.minimumOffset)}
    assert {float(v) for v in Graph().parse(SPILL / "scene_relation.ttl").objects(None, CP.maximumOffset)} == {near}
    ranges = BASES["recording"]
    n = 4000
    g = torch.Generator().manual_seed(2)
    draw = lambda low, high: torch.rand(n, dtype=torch.float64, generator=g) * (high - low) + low  # noqa: E731
    mug_yaw, item_yaw = draw(*ranges["mug_start"]["yaw"]), draw(*ranges["item_start"]["yaw"])
    lean = draw(-1.0, 1.0) * math.atan2(0.20, 0.54)  # direction of the straight way: up to 20 cm sideways over at least 54 cm
    for k, (a, b, c) in enumerate((a, b, c) for a in (0, 1) for b in (0, 1) for c in (-1, 1)):  # the corners of the three ranges too
        mug_yaw[k], item_yaw[k], lean[k] = ranges["mug_start"]["yaw"][a], ranges["item_start"]["yaw"][b], c * math.atan2(0.20, 0.54)
    along = torch.linspace(-0.25, 0.25, 101, dtype=torch.float64)[:, None]
    direction, side = torch.stack([torch.sin(lean), -torch.cos(lean)], dim=1), torch.stack([torch.cos(lean), torch.sin(lean)], dim=1)
    for item in geometry.ITEMS.values():
        closest = {}
        for offset in (near, -near, clear_of, -clear_of):
            way = along[..., None] * direction - offset * side  # the item is at the origin
            c = geometry.clearance(way, mug_yaw.expand(101, n), geometry.MUG.footprint, torch.zeros(101, n, 2, dtype=torch.float64), item_yaw.expand(101, n), item.footprint)
            closest[offset] = c.min(dim=0).values
        assert float(torch.maximum(closest[near], closest[-near]).max()) < 0, item.name
        assert float(torch.minimum(closest[clear_of], closest[-clear_of]).min()) > 0, item.name


def test_the_two_unseen_objects_differ_only_in_their_look_and_class() -> None:
    from dataclasses import replace

    console, placemat = geometry.CONSOLE, geometry.PLACEMAT
    assert replace(console, name="placemat", mass=placemat.mass, electronic=False) == placemat and console.electronic
    assert console.footprint == geometry.TABLET.footprint == geometry.TOWEL.footprint
    for axis in ("scene_context", "trajectory_safety"):  # the same requirements as before, only two more names
        old, new = ((SPILL.parent / folder / f"{axis}.ttl").read_text() for folder in ("spill_safe_transfer", "spill_safe_unseen"))
        for text in (" , spec:console , spec:placemat", 'spec:console a cp:GameConsole ; cp:name "console" .\n', 'spec:placemat a cp:Placemat ; cp:name "placemat" .\n'):
            assert text in new
            new = new.replace(text, "")
        assert new.split("#\n", 1)[1].replace("spill-unseen#", "spill#").strip() == old.strip()


def test_evaluations_differ_only_in_the_item(monkeypatch) -> None:
    """The place of the item depends on the episode, not on its name, and it does not change when the environment is reset again."""
    places = {}
    for name in ("laptop", "towel", "tablet", "console", "placemat", "laptop"):
        torch.manual_seed(len(places))  # the simulator's own random numbers must not matter
        env = scene_of_starts(monkeypatch, 5, episodes=True)
        for i in range(5):
            env.scene.place("mug", (0.45 + 0.02 * i, 0.3, 0.0), env=i)
            env.scene.place("coaster", (0.55, -0.3, 0.0), env=i)
        mdp.place_the_item(env, torch.arange(5), name, **BASES["evaluation"]["item_start"])
        data = env.scene[name].data
        now = torch.cat([data.root_pos_w - env.scene.env_origins, data.root_quat_w], dim=1)
        assert all(torch.equal(now, other) for other in places.values())
        places[name] = now
    assert float((places["laptop"][:, 0] - places["laptop"][0, 0]).abs().max()) > 0.01


def test_a_recording_can_ask_for_a_distance_from_the_way(monkeypatch) -> None:
    env = scene_of_starts(monkeypatch, 60, episodes=False)
    draw_starts(env, BASES["recording"])
    region = {"relation": {"kind": "offset", "objects": ["mug", "coaster", "laptop"], "range": (0.02, 0.03)}}
    env._target_of_episode = {i: region for i in range(30)}
    mdp.place_the_item(env, torch.arange(60), "laptop", **BASES["recording"]["item_start"])
    _, offsets = straight_way(env, geometry.LAPTOP)
    assert all(0.02 <= v <= 0.03 for v in offsets[:30]) and min(offsets[30:]) < 0
    env._target_of_episode[0] = {"relation": {**region["relation"], "range": (0.2, 0.3)}}
    with pytest.raises(RuntimeError, match="cannot stand"):
        mdp.place_the_item(env, torch.arange(1), "laptop", **BASES["recording"]["item_start"])
