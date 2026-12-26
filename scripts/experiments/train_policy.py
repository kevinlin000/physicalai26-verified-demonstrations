"""Train a policy on a recorded dataset with LeRobot's own training script (general environment, ``.venv``).

    python scripts/experiments/train_policy.py --name act_cup_wide_paced --dataset cup_wide_paced \\
        [--config configs/training/act.json] [--steps 100000] [-- <more lerobot-train options>]

This builds the ``lerobot-train`` command from the configuration and runs it in this process. Two things are
added, neither changes the training:

- ``outputs/train/<name>/metrics.csv``: the losses, averaged over ``log_freq`` steps. The script prints the
  total loss with three decimals and sends the parts of it (reconstruction and KL term) only to W&B;
- a run that stopped continues from its last checkpoint when the same command is given again.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["step", "loss", "l1_loss", "kld_loss", "grad_norm", "lr", "update_s", "data_s", "elapsed_s"]


def mixed_precision(choice: str) -> str:
    """``auto``: bfloat16 where the GPU has it (Ampere and newer), float16 on older GPUs, none on the CPU."""
    if choice != "auto":
        return choice
    import torch

    if not torch.cuda.is_available():
        return "no"
    return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"


class Metrics:
    """Averages what every training step returns and writes one row per ``every`` steps."""

    def __init__(self, path: Path, every: int):
        self.path, self.every = path, every
        self.step = 0
        self.sums: dict[str, float] = {}
        self.count = 0
        self.started = time.time()

    def resume(self, step: int) -> None:
        """Continue after ``step``; rows of steps that will be trained again are removed."""
        self.step = step
        if self.path.is_file():
            with self.path.open() as file:
                rows = [r for r in csv.DictReader(file) if int(r["step"]) <= step]
            with self.path.open("w", newline="") as file:
                writer = csv.DictWriter(file, COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

    def add(self, values: dict[str, float]) -> None:
        self.step += 1
        self.count += 1
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value)
        if self.step % self.every == 0:
            row = {key: f"{self.sums.get(key, 0.0) / self.count:.6g}" for key in COLUMNS}
            row.update(step=self.step, elapsed_s=f"{time.time() - self.started:.1f}")
            new = not self.path.is_file()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", newline="") as file:
                writer = csv.DictWriter(file, COLUMNS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            self.sums, self.count = {}, 0


def command(args, config: dict, extra: list[str]) -> list[str]:
    output = ROOT / "outputs" / "train" / args.name
    last = output / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if last.is_file():
        return [f"--config_path={last}", "--resume=true", f"--steps={args.steps or config['steps']}", *extra]
    dataset = args.datasets / args.user / args.dataset
    options = {
        "dataset.repo_id": f"{args.user}/{args.dataset}", "dataset.root": dataset,
        **{f"policy.{key}": value for key, value in config["policy"].items()}, "policy.device": args.device, "policy.push_to_hub": "false",
        "batch_size": config["batch_size"], "steps": args.steps or config["steps"], "save_freq": config["save_freq"],
        "log_freq": config["log_freq"], "eval_freq": 0, "seed": config["seed"] if args.seed is None else args.seed,
        "num_workers": args.num_workers if args.num_workers is not None else max(2, min(10, (os.cpu_count() or 4) - 1)),
        "output_dir": output, "job_name": args.name, "wandb.enable": "false",
    }
    return [*(f"--{key}={value}" for key, value in options.items()), *extra]


def main() -> None:
    own, extra = sys.argv[1:], []
    if "--" in own:
        split = own.index("--")
        own, extra = own[:split], own[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="name of the policy: outputs/train/<name>")
    parser.add_argument("--dataset", required=True, help="dataset name below datasets/<user>/")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "training" / "act.json")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--user", default=os.environ.get("HF_USER", "local"))
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(own)
    config = json.loads(args.config.read_text())
    os.environ["ACCELERATE_MIXED_PRECISION"] = mixed_precision(config.get("mixed_precision", "auto"))

    from lerobot.scripts import lerobot_train

    metrics = Metrics(ROOT / "outputs" / "train" / args.name / "metrics.csv", int(config["log_freq"]))
    update, load_state = lerobot_train.update_policy, lerobot_train.load_training_state

    def update_and_log(train_metrics, *rest, **options):
        tracker, output = update(train_metrics, *rest, **options)
        meters = tracker.metrics
        metrics.add({
            "loss": meters["loss"].val, "grad_norm": meters["grad_norm"].val, "lr": meters["lr"].val, "update_s": meters["update_s"].val,
            "data_s": meters["dataloading_s"].val, **{key: value for key, value in (output or {}).items() if key in COLUMNS},
        })
        return tracker, output

    def load_and_tell(*rest, **options):
        state = load_state(*rest, **options)
        metrics.resume(state[0])
        return state

    lerobot_train.update_policy, lerobot_train.load_training_state = update_and_log, load_and_tell
    sys.argv = ["lerobot-train", *command(args, config, extra)]
    print(f"mixed precision: {os.environ['ACCELERATE_MIXED_PRECISION']}\n" + " ".join(sys.argv), flush=True)
    started = time.time()
    lerobot_train.main()
    print(json.dumps({"policy": args.name, "dataset": args.dataset, "steps": metrics.step, "hours": round((time.time() - started) / 3600, 3)}), flush=True)


if __name__ == "__main__":
    main()
