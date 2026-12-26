"""Run the unchanged ``scripts/rollout.py`` and keep a trace of every episode.

    python scripts/rollout_traced.py --trace_dir outputs/traces/<name> [--episode_offset 25] [--no_video] -- \\
        --task eval/cup_stacking_eval.py --policy_type lerobot-act --policy_checkpoint_path ... --eval_rounds 25 ...

Everything after ``--`` goes to ``scripts/rollout.py``. What is added is described in
``simulator/utils/rollout_trace.py``.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

import gymnasium as gym
from simulator.utils import rollout_log
from simulator.utils.rollout_trace import RolloutTracer

if __name__ == "__main__":
    own, rest = sys.argv[1:], []
    if "--" in own:
        split = own.index("--")
        own, rest = own[:split], own[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace_dir", required=True)
    parser.add_argument("--episode_offset", type=int, default=0)
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--max_videos", type=int, default=None)
    parser.add_argument("--request", type=json.loads, default=None, help="JSON object written into the header of the log")
    args = parser.parse_args(own)
    tracer = RolloutTracer(args.trace_dir, args.episode_offset, video=not args.no_video, max_videos=args.max_videos, request=args.request)
    gym.make = tracer.wrap_make(gym.make)
    rollout_log.RolloutLogWriter = tracer.wrap_writer(rollout_log.RolloutLogWriter)
    script = str(Path(__file__).resolve().parent / "rollout.py")
    sys.argv = [script, *rest]
    runpy.run_path(script, run_name="__main__")
