"""Show a policy the images of recorded demonstrations and measure where it would take the hand (general environment, CPU is enough).

    python tools/replay_policy.py --dataset cup_wide_paced__000 --policy act_cup_v2 act_cup_v2_nodrop [--leads 95 45] [--passes 12]

Success in the simulator says that the hand missed, not why. Here nothing moves: for every demonstration the policy sees the
images and the joint angles of the frame ``lead`` steps before the fingers close, and predicts its actions from there. The
predicted joint targets and the demonstrated ones, a few steps after the closing, are turned into two positions of the hand with
the arm's forward kinematics, and their distance in the horizontal plane is the error. No simulator, no accumulated error.

``--passes n`` also switches the dropout layers on, as in the training, and takes the mean of n predictions. For a policy that was
trained with dropout the two answers differ, and the difference is a property of the trained network, not of the data.

Result: a table, and ``outputs/analysis/replay_<dataset>.json``. Demonstrations of a joined dataset lie in several video files; use a
recorded chunk (``<name>__<k>``), which has one per camera.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AFTER_CLOSING = 4
"""Steps after the first closing command at which the two hand positions are compared: the hand has arrived by then."""

# Denavit-Hartenberg parameters of the Franka Emika Robot in Craig's convention (Franka Control Interface documentation,
# "Denavit-Hartenberg parameters"): a (m), d (m), alpha (rad) of joints 1 to 7, and the flange 0.107 m further on.
A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
ALPHA = (0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2)
FLANGE = 0.107


def hand_position(joints: np.ndarray) -> np.ndarray:
    """Position of the flange in the frame of the robot's base, for seven joint angles."""
    frame = np.eye(4)
    for a, d, alpha, q in zip(A, D, ALPHA, joints):
        c, s, ca, sa = math.cos(q), math.sin(q), math.cos(alpha), math.sin(alpha)
        frame = frame @ np.array([[c, -s, 0, a], [s * ca, c * ca, -sa, -d * sa], [s * sa, c * sa, ca, d * ca], [0, 0, 0, 1]])
    return (frame @ np.array([0, 0, FLANGE, 1.0]))[:3]


def video_frames(folder: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Frames of the only video below ``folder``, by their number."""
    import av

    [path] = sorted(folder.rglob("*.mp4"))
    found = {}
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i in wanted:
                found[i] = frame.to_ndarray(format="rgb24")
            if len(found) == len(wanted):
                break
    return found


class Replay:
    def __init__(self, folder: Path):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        config = PreTrainedConfig.from_pretrained(folder)
        config.device, config.pretrained_backbone_weights = "cpu", None  # the checkpoint holds the backbone
        self.policy = ACTPolicy.from_pretrained(folder, config=config, local_files_only=True).eval()
        device = {"device_processor": {"device": "cpu"}}
        self.before, self.after = make_pre_post_processors(
            self.policy.config, pretrained_path=str(folder), preprocessor_overrides=device, postprocessor_overrides=device
        )

    def dropout(self, on: bool) -> None:
        import torch

        for module in self.policy.modules():
            if isinstance(module, (torch.nn.Dropout, torch.nn.MultiheadAttention)):
                module.train(on)

    def actions(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        import torch
        from lerobot.utils.constants import OBS_IMAGES

        seen = {"observation.state": torch.from_numpy(state).float()}
        seen |= {name: torch.from_numpy(image).permute(2, 0, 1).float() / 255 for name, image in images.items()}
        batch = dict(self.before(seen))
        batch[OBS_IMAGES] = [batch[name] for name in self.policy.config.image_features]
        with torch.inference_mode():
            return self.after(self.policy.model(batch)[0])[0].numpy()


def summary(errors: np.ndarray) -> dict:
    """Of (n, 2) errors in metres: the median, 90th percentile and largest distance and the mean of each component, in cm."""
    distance = 100 * np.hypot(errors[:, 0], errors[:, 1])
    values = {"median": np.median(distance), "p90": np.percentile(distance, 90), "max": distance.max(), "mean_x": 100 * errors[:, 0].mean(), "mean_y": 100 * errors[:, 1].mean()}
    return {name: round(float(v), 2) for name, v in values.items()}


def replay(dataset: Path, folder: Path, leads: list[int], passes: int) -> list[dict]:
    import pyarrow.parquet as pq

    [table] = [pq.read_table(p) for p in sorted((dataset / "data").rglob("*.parquet"))]
    column = lambda name: np.stack(table[name].to_numpy())  # noqa: E731
    episodes, action, state = np.array(table["episode_index"]), column("action"), column("observation.state")
    cases = []  # (lead, row that the policy sees, last row of the demonstrated actions it is compared with)
    for episode in np.unique(episodes):
        rows = np.flatnonzero(episodes == episode)
        closing = int(np.argmax(action[rows, 7] < 0))
        cases += [(lead, rows[closing - lead], rows[closing + AFTER_CLOSING]) for lead in leads if closing >= lead]
    model = Replay(folder)
    cameras = {name: video_frames(dataset / "videos" / name, {row for _, row, _ in cases}) for name in model.policy.config.image_features}
    errors: dict[tuple[int, str], list[np.ndarray]] = {}
    for lead, row, last in cases:
        truth, images = hand_position(action[last, :7]), {name: frames[row] for name, frames in cameras.items()}
        model.dropout(False)
        errors.setdefault((lead, "as used"), []).append(hand_position(model.actions(state[row], images)[lead + AFTER_CLOSING, :7]) - truth)
        if passes:
            model.dropout(True)
            mean = np.mean([model.actions(state[row], images) for _ in range(passes)], axis=0)
            errors.setdefault((lead, "dropout on"), []).append(hand_position(mean[lead + AFTER_CLOSING, :7]) - truth)
    return [{"lead": lead, "prediction": kind, "episodes": len(e), **summary(np.array(e)[:, :2])} for (lead, kind), e in errors.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="name of a recorded chunk")
    parser.add_argument("--policy", nargs="+", required=True)
    parser.add_argument("--leads", type=int, nargs="+", default=[95, 45], help="how many steps before the closing the policy looks (at most 95)")
    parser.add_argument("--passes", type=int, default=0, help="also the mean of so many predictions with dropout")
    parser.add_argument("--user", default="local")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    dataset = args.root / "datasets" / args.user / args.dataset
    result = {name: replay(dataset, args.root / "outputs" / "policies" / name, args.leads, args.passes) for name in args.policy}
    print(f"{args.dataset}: distance between the predicted and the demonstrated place of the grasp (cm)" + (f"; dropout on: mean of {args.passes} passes" if args.passes else ""))
    for lead, name, _, r in sorted((-r["lead"], name, r["prediction"], r) for name, rows in result.items() for r in rows):
        print(f"  {-lead:3d} steps ahead  {name:20s} {r['prediction']:10s} n={r['episodes']:3d}  median {r['median']:.2f}  p90 {r['p90']:.2f}  max {r['max']:.2f}  mean ({r['mean_x']:+.2f}, {r['mean_y']:+.2f})")
    out = args.root / "outputs" / "analysis" / f"replay_{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({name: {f"{r['lead']} {r['prediction']}": r for r in rows} for name, rows in result.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
