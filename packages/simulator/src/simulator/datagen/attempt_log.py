"""Log of every recording attempt, failed ones included.

A dataset holds only the episodes that were saved, so it cannot say where the expert fails. This log
can: one JSON line per attempt with the start of the attempt and how it ended. The coverage tools read
it to separate "never tried there" from "tried there and failed".
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


class AttemptLog:
    """Append-only JSON Lines writer; the first line is a header."""

    def __init__(self, path: str | Path, header: dict):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a")
        self._attempt = 0
        self._write({"type": "header", "version": 1, **header})

    def write_round(
        self, env, sm, starts: list[dict], steps: int, accepted: torch.Tensor, eval_rule: torch.Tensor | None
    ) -> None:
        """Write one line per environment of the round that has just finished, before the reset."""
        positions = {
            name: (env.scene[name].data.root_pos_w - env.scene.env_origins).tolist() for name in env.cfg.tracked_object_names
        }
        monitor = getattr(env, "transfer_monitor", None)
        for i in range(env.num_envs):
            record = {
                "type": "attempt",
                "attempt": self._attempt,
                "env": i,
                "start": starts[i],
                "end": {name: values[i] for name, values in positions.items()},
                "accepted": bool(accepted[i]),
                "steps": steps,
            }
            if eval_rule is not None:
                record["eval_rule"] = bool(eval_rule[i])
            if getattr(sm, "timeouts", None):
                record["timeouts"] = sm.timeouts[i]
            if getattr(sm, "routes", None):
                record["route"] = sm.routes[i]
            if monitor is not None:
                record["trajectory"] = monitor.values(i)
            self._write(record)
            self._attempt += 1
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record) + "\n")
