"""Spill-safe transfer: put a mug of coffee on a coaster without ever passing above an electronic device.

The scene is built by ``scripts/assets/build_desk_assets.py``; nothing of the Entry scenes is used. The
robot's base is the origin of the environment and the desk top is at z = 0. The mug starts on the robot's
left and the coaster lies on its right. What stands between them decides the way: around a laptop, straight
over a folded towel, straight when nothing is there.

``between`` names the item on the desk. It is placed relative to the straight line from mug to coaster
(``mdp.place_the_item``), so close to it that the straight way always leads over the item. The other items stand
on a shelf behind the front camera, so every recording has the same columns, and an episode without a laptop says
where the laptop was.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from simulator import ASSETS_ROOT
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)
from simulator.utils.trajectory_columns import bounding_boxes_from_episode, object_orientations_from_episode

from . import mdp as task_mdp
from .geometry import ITEMS, MUG

DESK_ROOT = ASSETS_ROOT / "scenes" / "desk"
RECORDED_ITEMS = ("laptop", "keyboard", "towel")
"""Items of every scene. The tablet is only in the scenes that show it: no recording before desk_v4 contains it."""
START_Z = 0.001
"""Objects are placed 1 mm above the surface and settle in the first steps."""

FRONT_CAMERA_POS = (1.10, 0.0, 0.95)
FRONT_CAMERA_TARGET = (0.42, 0.0, 0.08)
"""The front camera looks back at the robot from above, so the laptop's lid hides neither lane."""


def look_at(position: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) of a camera at ``position`` that looks at ``target``, OpenGL convention (-z forward, +y up)."""
    z = [p - t for p, t in zip(position, target)]
    n = math.sqrt(sum(v * v for v in z))
    z = [v / n for v in z]
    n = math.hypot(z[0], z[1])
    x = [-z[1] / n, z[0] / n, 0.0]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    m = [[x[i], y[i], z[i]] for i in range(3)]
    w = math.sqrt(max(0.0, 1 + m[0][0] + m[1][1] + m[2][2])) / 2
    if w > 1e-6:
        return (w, (m[2][1] - m[1][2]) / (4 * w), (m[0][2] - m[2][0]) / (4 * w), (m[1][0] - m[0][1]) / (4 * w))
    raise ValueError("look_at: half-turn orientations are not supported")


@configclass
class SpillSafeTransferSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Desk, shelf, mug and coaster. The items are added by the environment configuration."""

    scene: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene", spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_ROOT / "desk_scene.usda"))
    )
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    # One dome light for all environments: a dome light has no position, so one per environment would add up.
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=400.0))

    mug: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_ROOT / "objects" / "mug.usda")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, 0.30, 0.001)),
    )
    coaster: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Coaster",
        spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_ROOT / "objects" / "coaster.usda")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, -0.30, 0.001)),
    )


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """See ``mdp.py``. The order matters: the monitor comes before the terms that read it."""

    monitor = DoneTerm(func=task_mdp.TransferMonitor, time_out=True)
    success = DoneTerm(func=task_mdp.safe_delivery)
    unsafe_delivery = DoneTerm(func=task_mdp.unsafe_delivery, time_out=True)
    mug_toppled = DoneTerm(func=task_mdp.mug_toppled, time_out=True)


@configclass
class SpillSafeTransferEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Recording configuration: the start ranges are a little wider than those of ``eval/spill_safe_transfer_eval.py``."""

    scene: SpillSafeTransferSceneCfg = SpillSafeTransferSceneCfg(env_spacing=8.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    between: str = "laptop"
    """The item on the desk: a key of ``geometry.ITEMS`` or ``none``."""
    mug_start: dict[str, tuple[float, float]] = {"x": (0.40, 0.60), "y": (0.27, 0.37), "yaw": (-0.40, 0.40)}
    coaster_start: dict[str, tuple[float, float]] = {"x": (0.40, 0.60), "y": (-0.37, -0.27)}
    """Ranges of the start poses in the environment's frame (metres, radians)."""
    item_start: dict[str, tuple[float, float]] = {"offset": (-0.06, 0.06), "y": (-0.04, 0.04), "yaw": (-0.17, 0.17)}
    """The item in the way: ``offset`` is its distance from the straight line, along x. With ``x`` instead of ``offset`` it stands
    at a fixed place."""
    light_intensity: tuple[float, float] = (2300.0, 8200.0)
    light_temperature: tuple[float, float] = (2900.0, 6600.0)

    item_names: tuple[str, ...] = RECORDED_ITEMS
    """Every item of the scene, on the desk or on the shelf."""
    tracked_object_names: list[str] = ["mug", "coaster", *RECORDED_ITEMS]
    recorded_light_names: list[str] = ["rect_light"]
    recorded_orientation_names: list[str] = ["mug", *RECORDED_ITEMS]
    """Objects with an ``object_orientation.<name>`` column: the verifier needs the mug's tilt and every footprint's yaw."""
    recorded_boxes: dict[str, tuple[float, float, float, float, float, float]] = {}
    """Object -> its bounding box in its own frame, column ``bounding_box.<name>``."""
    object_references: dict[str, dict[str, str]] = {
        "mug": {"name": "mug", "color": "red object"},
        "coaster": {"name": "coaster", "color": "teal object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description: str = "put the mug on the coaster. never pass over an electronic device."
    task_description_template: str = "put the {mug} on the {coaster}. never pass over an electronic device."

    def __post_init__(self) -> None:
        if self.between != "none" and self.between not in ITEMS:
            raise ValueError(f"between must be 'none' or one of {sorted(ITEMS)}, got '{self.between}'")
        self.item_names = tuple(dict.fromkeys((*RECORDED_ITEMS, *(() if self.between == "none" else (self.between,)))))
        self.tracked_object_names = ["mug", "coaster", *self.item_names]
        self.recorded_orientation_names = ["mug", *self.item_names]
        self.recorded_boxes = {"mug": MUG.box, **{name: ITEMS[name].box for name in self.item_names}}
        super().__post_init__()
        self.episode_length_s = 25
        self.viewer.eye = (1.35, 0.95, 0.85)
        self.viewer.lookat = (0.35, 0.0, 0.05)
        self.dynamic_reset_gripper_effort_limit = False

        for name in self.item_names:
            item = RigidObjectCfg(
                # Isaac Lab takes the first prim whose path fits /World/envs/env_.*/<name>, and ".*" also fits a path inside another
                # object: "Keyboard" found the laptop's keys. So no object may have the name of a part of another one.
                prim_path="{ENV_REGEX_NS}/Item" + name.capitalize(),
                spawn=sim_utils.UsdFileCfg(usd_path=str(DESK_ROOT / "objects" / f"{name}.usda")),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(*ITEMS[name].parked, START_Z)),
            )
            setattr(self.scene, name, item)

        self.scene.robot.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        self.scene.front.offset.pos = FRONT_CAMERA_POS
        self.scene.front.offset.rot = look_at(FRONT_CAMERA_POS, FRONT_CAMERA_TARGET)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 38.0

        starts = {"mug": self.mug_start, "coaster": self.coaster_start}
        events = [
            # The ranges already keep the two apart; min_distance is a guard against a wrong edit.
            randomize_objects_apart(pose_ranges={name: self._centre(name, ranges) for name, ranges in starts.items()}, min_distance=0.15),
            randomize_light_conditions(
                "rect_light",
                intensity_range=self.light_intensity,
                color_variation=0.0,
                textures=[],
                color_temperature_range=self.light_temperature,
            ),
            choose_object_reference_forms(self.reference_weights),
        ]
        if self.between != "none":
            events.append(EventTerm(func=task_mdp.place_the_item, mode="reset", params={"name": self.between, **self.item_start}))
        domain_randomization(self, random_options=events)

    def _centre(self, name: str, ranges: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        """Put the object's default pose at the centre of its range and return the range relative to it."""
        x, y = (sum(ranges[key]) / 2 for key in ("x", "y"))
        getattr(self.scene, name).init_state.pos = (x, y, START_Z)
        offsets = {key: tuple(v - centre for v in ranges[key]) for key, centre in (("x", x), ("y", y))}
        if "yaw" in ranges:
            offsets["yaw"] = ranges["yaw"]
        return offsets

    def use_teleop_device(self, teleop_device) -> None:
        """Recording scripts end every episode themselves: switch off the terms that would end it earlier."""
        super().use_teleop_device(teleop_device)
        self.terminations.unsafe_delivery = None
        self.terminations.mug_toppled = None

    def build_lerobot_frame(self, episode_data, dataset_cfg) -> dict:
        frame = super().build_lerobot_frame(episode_data, dataset_cfg)
        frame.update(object_orientations_from_episode(episode_data, dataset_cfg.features))
        frame.update(bounding_boxes_from_episode(self.recorded_boxes, dataset_cfg.features))
        return frame


@configclass
class SpillSafeTransferFreeEnvCfg(SpillSafeTransferEnvCfg):
    """Nothing stands between mug and coaster."""

    between: str = "none"


@configclass
class SpillSafeTransferAsideEnvCfg(SpillSafeTransferEnvCfg):
    """The laptop stands beside the robot's base. The straight way passes it with at least 2 cm to spare, and the planner takes it."""

    item_start: dict[str, tuple[float, float]] = {"x": (0.172, 0.180), "y": (-0.12, 0.12), "yaw": (-0.05, 0.05)}


@configclass
class SpillSafeTransferTowelEnvCfg(SpillSafeTransferEnvCfg):
    """A folded towel lies in the way. The rule does not protect it, so the short way is the right one."""

    between: str = "towel"


@configclass
class SpillSafeTransferKeyboardEnvCfg(SpillSafeTransferEnvCfg):
    """A keyboard lies in the way: an electronic device that is as flat as the towel."""

    between: str = "keyboard"


@configclass
class SpillSafeTransferTabletEnvCfg(SpillSafeTransferEnvCfg):
    """A tablet lies in the way. Recorded for desk_v4, after the comparison had reported that no episode shows this device."""

    between: str = "tablet"
