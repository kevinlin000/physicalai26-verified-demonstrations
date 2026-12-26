"""Dataset columns for checks on the whole trajectory (project extension of the recorder).

``object_position.<name>`` (recorded for every tracked object on every frame) says where an
object is. Two more column families let ``data_verification`` recompute from the dataset alone
whether a rule about the way was kept, without trusting the simulator's own monitor:

* ``object_orientation.<name>`` = ``[qw, qx, qy, qz]`` of the object's root, for the names in
  ``env.cfg.recorded_orientation_names``;
* ``bounding_box.<name>`` = ``[x_min, x_max, y_min, y_max, z_min, z_max]`` of the object in its own
  frame (metres), for the entries of ``env.cfg.recorded_boxes``. Constant within an episode;
  recorded so that a dataset describes its own objects.

Neither prefix starts with ``observation.`` or ``action``, so policies never see these columns.
Keep the prefixes in sync with ``data_verification.trajectory``.
"""

from __future__ import annotations

import numpy as np

OBJECT_ORIENTATION_KEY_PREFIX = "object_orientation."
OBJECT_ORIENTATION_NAMES = ["qw", "qx", "qy", "qz"]
BOUNDING_BOX_KEY_PREFIX = "bounding_box."
BOUNDING_BOX_NAMES = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]


def object_orientation_features(names: list[str]) -> dict[str, dict]:
    return {
        f"{OBJECT_ORIENTATION_KEY_PREFIX}{name}": {"dtype": "float32", "shape": (4,), "names": list(OBJECT_ORIENTATION_NAMES)}
        for name in names
    }


def bounding_box_features(names) -> dict[str, dict]:
    return {f"{BOUNDING_BOX_KEY_PREFIX}{name}": {"dtype": "float32", "shape": (6,), "names": list(BOUNDING_BOX_NAMES)} for name in names}


def object_orientations_from_episode(episode_data, dataset_features: dict) -> dict[str, np.ndarray]:
    """Latest root orientation of each object that has a column, from the recorder's ``states`` entry."""
    rigid_states = episode_data._data.get("states", {}).get("rigid_object", {})
    frame = {}
    for key in dataset_features:
        if key.startswith(OBJECT_ORIENTATION_KEY_PREFIX):
            name = key[len(OBJECT_ORIENTATION_KEY_PREFIX) :]
            frame[key] = rigid_states[name]["root_pose"][-1][3:7].cpu().numpy().astype(np.float32)
    return frame


def bounding_boxes_from_episode(boxes: dict[str, tuple[float, ...]], dataset_features: dict) -> dict[str, np.ndarray]:
    return {
        f"{BOUNDING_BOX_KEY_PREFIX}{name}": np.asarray(values, dtype=np.float32)
        for name, values in boxes.items()
        if f"{BOUNDING_BOX_KEY_PREFIX}{name}" in dataset_features
    }
