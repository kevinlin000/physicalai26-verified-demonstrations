"""Does the number of parallel environments change what the cameras see?

Every environment gets the same scene, the same object positions and the same light values, the arm holds
still, and the mean brightness of both cameras is written down. With one light setting there is one correct
answer; a difference between environments, or between 1 and N environments, is an uncontrolled factor.

    python tools/light_probe.py --task HCIS-CupStacking-SingleArm-v0 --num_envs 4 --out outputs/light_probe/cup_4.json \\
        --device cuda --enable_cameras --headless
"""

import argparse
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--env_spacing", type=float, default=None)
parser.add_argument("--steps", type=int, default=181)
parser.add_argument("--intensity", type=float, default=5000.0)
parser.add_argument("--temperature", type=float, default=5600.0)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(vars(args)).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import simulator.tasks  # noqa: E402, F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from PIL import Image  # noqa: E402

SAMPLES = (0, 5, 15, 30, 60, 120, 180, 240, 300)


def main() -> None:
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.use_teleop_device("keyboard")
    cfg.seed = 0
    cfg.recorders = None
    if args.env_spacing is not None:
        cfg.scene.env_spacing = args.env_spacing
    for name in list(vars(cfg.terminations)):
        if name != "monitor":
            setattr(cfg.terminations, name, None)
    for term in vars(cfg.events).values():
        params = getattr(term, "params", None) or {}
        if "pose_ranges" in params:
            params["pose_ranges"] = {k: {a: (0.0, 0.0) for a in v} for k, v in params["pose_ranges"].items()}
            params["max_retries"] = 0
        if "intensity_range" in params:
            params["intensity_range"] = (args.intensity, args.intensity)
            params["color_temperature_range"] = (args.temperature, args.temperature)
    env = gym.make(args.task, cfg=cfg).unwrapped
    rows, first, last = [], {}, {}
    with torch.inference_mode():
        for _ in range(20):
            simulation_app.update()
        obs, _ = env.reset()
        hold = torch.cat([env.scene["robot"].data.default_joint_pos[:, :7], torch.ones(env.num_envs, 1, device=env.device)], dim=1)
        for step in range(args.steps):
            obs, *_ = env.step(hold)
            if step not in SAMPLES and step != args.steps - 1:
                continue
            row = {"step": step}
            for camera in ("front", "wrist"):
                images = obs["policy"][camera].float()
                row[camera] = [round(v, 2) for v in images.mean(dim=(1, 2, 3)).tolist()]
                frames = obs["policy"][camera].cpu().numpy().astype(np.uint8)
                first.setdefault(camera, frames)
                last[camera] = frames
            rows.append(row)
            print("[light_probe]", json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {k: getattr(args, k) for k in ("task", "num_envs", "env_spacing", "intensity", "temperature", "steps")}
    args.out.write_text(json.dumps({**result, "rows": rows}, indent=1) + "\n")
    sheet = [np.hstack([f[::2, ::2] for f in frames[c]]) for frames in (first, last) for c in ("front", "wrist")]
    Image.fromarray(np.vstack(sheet)).save(args.out.with_suffix(".png"))
    print(f"[light_probe] wrote {args.out}", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    os._exit(code)  # Isaac Sim can hang on shutdown
