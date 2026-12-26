"""What a result was made from (standard library only).

A plan that was interrupted goes on where it stopped, so something has to decide whether a file that is already there is
the wanted result. The name and the number of episodes are not enough: the same name may hold the result of another seed,
checkpoint or dataset. Every result therefore carries the request it answers, and it is used again only for the same request.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def sha256(*paths: Path) -> str | None:
    """One hash over the contents of the files; None when a file is missing."""
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            return None
        with path.open("rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
    return digest.hexdigest()


def read_records(path: Path) -> list[dict] | None:
    """The records of a JSON Lines file; None when it is missing or was cut off in the middle of a line."""
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return None


def code_sha256(root: Path) -> str | None:
    """Hash of the simulator's code: the tasks, the demonstrators and the scripts that run them."""
    scripts = [*(root / "scripts").glob("rollout*.py"), *(root / "scripts" / "datagen").glob("*.py")]
    return sha256(*sorted((root / "packages" / "simulator" / "src").rglob("*.py")), *sorted(scripts))


def is_current(marker: Path, request: dict) -> bool:
    """Whether ``marker`` holds exactly this request."""
    try:
        return json.loads(marker.read_text()) == json.loads(json.dumps(request))
    except (OSError, json.JSONDecodeError):
        return False


def mark(marker: Path, request: dict) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(request, indent=1) + "\n")


def dataset_fingerprint(folder: Path) -> str | None:
    """Hash of everything in a dataset except the videos: every number of every frame, the texts and the chunks that went in."""
    meta = [folder / "meta" / name for name in ("info.json", "stats.json", "chunks.json")]
    return sha256(*meta, *sorted(p for part in ("meta", "data") for p in (folder / part).rglob("*.parquet")))


def policy_fingerprint(folder: Path) -> str | None:
    """Hash of the weights, the policy's configuration and its normalization."""
    parts = sorted(p for p in folder.glob("*") if p.name == "config.json" or p.name.startswith("policy_p"))
    return sha256(folder / "model.safetensors", *parts)


def with_imports(path: Path) -> list[Path]:
    """An evaluation file and the files next to it that it imports, directly or not."""
    found, open_files = [], [path]
    while open_files:
        file = open_files.pop()
        if file in found:
            continue
        found.append(file)
        if file.is_file():
            names = re.findall(r"^(?:from|import)\s+(\w+)", file.read_text(), re.MULTILINE)
            open_files += [p for p in (file.with_name(f"{name}.py") for name in names) if p.is_file()]
    return [path, *sorted(p for p in found if p != path)]
