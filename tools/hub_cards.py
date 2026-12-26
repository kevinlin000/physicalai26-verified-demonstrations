"""Write the README.md of the datasets and policies that are published on the Hugging Face Hub (general environment).

    python tools/hub_cards.py --user <hub name> [--code <GitHub address>] --datasets cup_v0 cup_v1 cup_v2 --policies act_cup_v2_nodrop

Every number comes from the files next to it: the attempt logs, the verification and the rollout logs. The script writes
``datasets/<user>/<dataset>/README.md`` and ``outputs/policies/<policy>/README.md`` and prints the upload commands; it uploads nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_policies import read  # noqa: E402
from report_numbers import of_dataset, of_episodes, of_rollout, of_store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "physicalai26_"
"""Published names start with this."""
PLANS = ("entry", "entry_2", "entry_3", "advanced")
TASKS = {
    "cup": "Cup stacking: a Franka Panda arm picks up a blue cup and places it on a pink cup (Entry level of the course project).",
    "desk": "Spill-safe transfer: a Franka Panda arm puts a mug of coffee on a coaster and never carries it above an electronic device "
            "(Advanced level, an original task).",
}
AXES = {
    "object_pose": "Object Poses", "image_augmentation": "Image Augmentations (light)", "object_property": "Object Properties (wording)",
    "scene_relation": "Scene Relation", "scene_context": "Scene Context", "trajectory_safety": "Trajectory Safety",
}


def recordings(dataset: str) -> list[dict]:
    """The configurations that a dataset was recorded with."""
    configs = ROOT / "configs"
    for path in (configs / "plans" / f"{name}.json" for name in PLANS):
        for entry in json.loads(path.read_text())["datasets"] if path.is_file() else []:
            if entry["name"] == dataset:
                return [{"name": n, **json.loads((configs / "datasets" / f"{n}.json").read_text())} for n in entry.get("from", [dataset])]
    raise SystemExit(f"{dataset} is in none of the plans {PLANS}")


def table(head: tuple[str, ...], rows: list[tuple]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (head, ("---",) * len(head), *rows))


def repository(address: str) -> str:
    return f"[code repository]({address})" if address else "code repository of the project"


def dataset_card(root: Path, name: str, meta: Path, code: str) -> str:
    made, size = of_dataset(root / "outputs" / "attempts" / f"{name}.jsonl"), of_episodes(meta)
    store = root / "stores" / name / "verify.json"
    checked = of_store(store) if store.is_file() else {}
    verdicts = [(AXES[axis], checked[f"{axis}.met"], f"{checked[f'{axis}.filled']} of {checked[f'{axis}.cells']}" if f"{axis}.cells" in checked else "", checked[f"{axis}.violations"]) for axis in AXES if f"{axis}.met" in checked]
    rows = [(f"`{c['name']}`", f"`{c['task']}`", c.get("expert", "course"), c["attempts"], c["seed"], c["comment"]) for c in recordings(name)]
    added = meta / "added_columns.json"
    note = "" if not added.is_file() else f"""
{len(json.loads(added.read_text()))} of the recorded parts did not have every item in their scene. The columns of the missing item were added when the parts were joined:
it is written at its place on the shelf, off the desk. `meta/added_columns.json` lists them.
"""
    return f"""---
license: mit
task_categories:
- robotics
tags:
- LeRobot
- franka
- isaac-sim
- simulation
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {name}

{TASKS[name.split("_")[0]]}

{size["episodes"]} successful episodes out of {made["attempts"]} attempts, {size["frames"]} frames at 60 Hz ({size["minutes"]} minutes), recorded in Isaac Sim 5.1
with scripted experts. LeRobot dataset format v3.0. Two RGB cameras (`observation.images.front`, `observation.images.wrist`, 640 x 480), nine joint
positions as state, seven absolute joint position targets and a gripper command as action.

## Recordings

{table(("Configuration", "Task", "Expert", "Attempts", "Seed", "Description"), rows)}

An attempt is stored only when it reached the goal. The attempt log and the configurations are in the {repository(code)}.
{note}
## Verification

{table(("Axis", "Requirement", "Cells filled", "Violations"), verdicts) if verdicts else "Not checked."}

The requirements are in `my_specs/` of the repository; `python scripts/store.py verify` repeats the check. A version whose requirements are not met is
published on purpose: the project compares policies that were trained on different versions.

## Limits

Simulated scenes only, scripted motion with little variety, one robot and one camera setup.
"""


def policy_card(root: Path, name: str, code: str, user: str) -> str:
    card = json.loads((root / "outputs" / "policies" / name / "policy.json").read_text())
    rows, desk = [], card["dataset"].startswith("desk")
    gpu = card.get("gpu", "")
    machine = f" Trained on one {gpu} in mixed precision ({'fp16' if 'T4' in gpu else 'bf16'})." if gpu else ""
    for log in sorted((root / "outputs" / "rollout").glob(f"{name}__*.jsonl")):
        head, episodes = read(log)
        n, request = of_rollout(episodes), head.get("request") or {}
        rows.append((log.stem.split("__")[1], f"`{head['eval_file']}`", head["seed"], request.get("action_horizon") or 100, f"{n['successes']} / {n['episodes']}", f"{n['low']} to {n['high']} %"))
    return f"""---
license: mit
library_name: lerobot
pipeline_tag: robotics
tags:
- act
- franka
- isaac-sim
datasets:
- {user}/{PREFIX}{card["dataset"]}
---

# {name}

{TASKS[card["dataset"].split("_")[0]]}

Action Chunking Transformer (LeRobot 0.4.4), trained for {card["steps"]:,} steps on [`{card["dataset"]}`](https://huggingface.co/datasets/{user}/{PREFIX}{card["dataset"]}).
All settings are in `train_config.json`, the losses in `metrics.csv`.{machine}

## Evaluation in Isaac Sim

{table(("Evaluation", "File", "Seed", "Actions per prediction", "Successes", "95 % interval"), rows) if rows else "Not evaluated."}

Seed 7 was used for choosing, seed 42 for reporting.{" The first evaluation of a desk policy (`act_desk_v3`) executed 50 actions per prediction; the change to 100 was made on seed 7, after a result on seed 42 had been seen." if desk else ""}

## Use

Execute {100 if desk else 50} actions per prediction (`n_action_steps`){"" if desk else "; the value 100 in `config.json` is the one from training"}. How to run it: {repository(code)}, `scripts/experiments/evaluate_policy.py`.

## Limits

Simulation only. The policy was trained once, with one seed. ACT does not read the instruction.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="name on the Hugging Face Hub")
    parser.add_argument("--code", default="", help="address of the code repository; without it the text names no address")
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--policies", nargs="*", default=[])
    parser.add_argument("--local", default="local", help="folder below datasets/ in which the datasets are")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    for name in args.datasets:
        folder = args.root / "datasets" / args.local / name
        (folder / "README.md").write_text(dataset_card(args.root, name, folder / "meta", args.code))
        print(f"hf upload {args.user}/{PREFIX}{name} {folder} --repo-type dataset")
    for name in args.policies:
        folder = args.root / "outputs" / "policies" / name
        (folder / "README.md").write_text(policy_card(args.root, name, args.code, args.user))
        print(f"hf upload {args.user}/{PREFIX}{name} {folder} --repo-type model")


if __name__ == "__main__":
    main()
