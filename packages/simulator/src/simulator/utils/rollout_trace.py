"""Record what happens during a rollout without changing it (project extension).

``scripts/rollout.py`` logs where each episode started and whether it succeeded. To explain a
failure one has to see the way there. ``RolloutTracer`` wraps two objects that the script
uses, the environment and the log writer, and adds for every counted episode:

- ``trace.npz``: positions of the hand and of every tracked object, orientations where the task
  records them, finger openings and actions, one row per step;
- ``video.mp4`` (optional): front and wrist camera side by side, 15 frames per second at half size; the first ones of a run at
  full size and 30 frames per second, for presentations;
- for the spill-safe transfer task, two more factors in the log line: ``object_orientation``, the
  quaternion of every object at the start, and ``transport``, for every item of the scene the smallest
  clearance and the shift, with the mug's largest tilt and whether it was delivered.

The policy, the environment, the seeds and the success rule are untouched: the wrapped ``step``
calls the original one and reads its results.

Episode shards: the starts of a rollout depend only on the seed and on the number of the episode.
``episode_offset`` shifts that number, so four processes with 25 episodes each evaluate exactly the
100 episodes that one process would.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

VIDEO_EVERY = 4
"""One video frame per this many steps: 60 Hz / 4 = 15 frames per second."""
FULL_VIDEOS = 4
"""So many videos of a run are written at the full size of the cameras and with every second step (30 frames per second)."""


class _Episode:
    def __init__(self) -> None:
        self.rows: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []
        self.fps = 60 // VIDEO_EVERY
        self.closed = False


class RolloutTracer:
    def __init__(self, folder: str | Path, episode_offset: int = 0, video: bool = True, max_videos: int | None = None, request: dict | None = None):
        self.folder = Path(folder)
        self.request = request
        """What the evaluation was asked for; goes into the header of the log."""
        self.offset = int(episode_offset)
        self.video = video
        self.max_videos = max_videos
        self.videos_written = 0
        self.env = None
        self.names: list[str] = []
        self.turned: list[str] = []
        """Objects whose orientation is traced too."""
        self.episodes: list[_Episode] = []

    # ---- Hooks ---------------------------------------------------------------

    def wrap_make(self, make):
        """Wrap ``gymnasium.make``: the environment it returns is traced."""

        def traced_make(*args, **kwargs):
            env = make(*args, **kwargs)
            self.attach(env.unwrapped)
            return env

        return traced_make

    def attach(self, env) -> None:
        self.env = env
        self.names = list(getattr(env.cfg, "tracked_object_names", []))
        self.turned = list(getattr(env.cfg, "recorded_orientation_names", []))
        if self.offset:
            self._shift_episode_ids()
        original_step, original_reset = env.step, env.reset

        def step(actions):
            self._before_step(actions)
            result = original_step(actions)
            self._after_step(result)
            return result

        def reset(*args, **kwargs):
            result = original_reset(*args, **kwargs)
            self.episodes = [_Episode() for _ in range(env.num_envs)]
            return result

        env.step, env.reset = step, reset

    def _shift_episode_ids(self) -> None:
        """Every reset event asks this function for the number of the episode that starts."""
        import simulator.utils.domain_randomization as randomization

        original, offset = randomization._rollout_episode_id, self.offset

        def shifted(env, env_id: int):
            episode = original(env, env_id)
            return None if episode is None else episode + offset

        randomization._rollout_episode_id = shifted

    def wrap_writer(self, writer_class):
        """Wrap ``RolloutLogWriter``: adds the transport factor, shifts the episode number, saves the trace.

        The log goes to ``<folder>/rollout.jsonl``: parallel shards must not share a time-stamped name.
        """
        tracer = self

        class TracedWriter(writer_class):
            def __init__(self, path, header):
                super().__init__(tracer.folder / "rollout.jsonl", {**header, "episode_offset": tracer.offset, "request": tracer.request})

            def write_episode(self, episode, status, factors, instruction=None):
                slot = episode % tracer.env.num_envs
                number = episode + tracer.offset
                factors = {**factors, **tracer.start_orientations(slot), **tracer.transport_factor(slot)}
                super().write_episode(number, status, factors, instruction)
                tracer.save(slot, number, status)

        return TracedWriter

    # ---- Per step --------------------------------------------------------------

    def _before_step(self, actions) -> None:
        """Store the state in which the action was chosen. After the last step the environment has already been reset."""
        env = self.env
        origins = env.scene.env_origins
        robot = env.scene["robot"].data
        if not hasattr(self, "_hand"):
            self._hand = env.scene["robot"].find_bodies("panda_hand")[0][0]
        columns = [robot.body_pos_w[:, self._hand] - origins, robot.joint_pos[:, -2:]]
        columns += [env.scene[name].data.root_pos_w - origins for name in self.names]
        columns += [env.scene[name].data.root_quat_w for name in self.turned]
        columns.append(actions.to(origins.device))
        rows = np.concatenate([c.detach().cpu().numpy().astype(np.float32) for c in columns], axis=1)
        for episode, row in zip(self.episodes, rows):
            if not episode.closed:
                episode.rows.append(row)

    def _after_step(self, result) -> None:
        obs, _, terminated, truncated, _ = result
        done = (terminated | truncated).tolist()
        want = self.video and (self.max_videos is None or self.videos_written < self.max_videos)
        for i, episode in enumerate(self.episodes):
            if episode.closed:
                continue
            if done[i]:
                episode.closed = True  # the images of this step already show the next episode
            elif want:
                every, part = (VIDEO_EVERY // 2, 1) if self.videos_written < FULL_VIDEOS else (VIDEO_EVERY, 2)
                if len(episode.rows) % every == 1:
                    images = [obs["policy"][camera][i, ::part, ::part].cpu().numpy().astype(np.uint8) for camera in ("front", "wrist")]
                    episode.frames.append(np.hstack(images))
                    episode.fps = 60 // every

    # ---- Per episode -------------------------------------------------------------

    def start_orientations(self, env_id: int) -> dict:
        """How the objects are turned when the first action is chosen. Two evaluations can only be paired when these agree too."""
        rows = self.episodes[env_id].rows
        if not (self.turned and rows):
            return {}
        first = 5 + 3 * len(self.names)
        return {"object_orientation": {name: [round(float(v), 6) for v in rows[0][first + 4 * k : first + 4 * k + 4]] for k, name in enumerate(self.turned)}}

    def transport_factor(self, env_id: int) -> dict:
        monitor = getattr(self.env, "transfer_monitor", None)
        if monitor is None:
            return {}
        v = monitor.episode_values(env_id)
        return {
            "transport": {
                "mug": {
                    name: {
                        "min_clearance": item["min_clearance"], "max_tilt": v["max_tilt"], "obstacle_shift": item["shift"],
                        "goal_reached": v["delivered"],
                    }
                    for name, item in v["items"].items()
                }
            }
        }

    def save(self, env_id: int, number: int, status: str) -> None:
        episode = self.episodes[env_id]
        folder = self.folder / f"episode_{number:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        columns = ["hand_x", "hand_y", "hand_z", "finger_1", "finger_2"]
        columns += [f"{name}_{axis}" for name in self.names for axis in "xyz"]
        columns += [f"{name}_q{axis}" for name in self.turned for axis in "wxyz"]
        data = np.stack(episode.rows) if episode.rows else np.zeros((0, len(columns) + 8), np.float32)
        columns += [f"action_{i}" for i in range(data.shape[1] - len(columns))]
        np.savez_compressed(folder / "trace.npz", data=data, columns=np.array(columns), status=status)
        if episode.frames:
            write_video(folder / "video.mp4", episode.frames, episode.fps)
            self.videos_written += 1  # counted even when it could not be written, so that max_videos holds
        episode.rows, episode.frames = [], []


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> bool:
    """Video file from RGB frames, with PyAV, which LeRobot already needs. A video is an extra: a failure is reported, not raised."""
    import av

    for codec, options in (("h264", {"crf": "20"}), ("libsvtav1", {"crf": "30", "preset": "10"}), ("mpeg4", {"qscale": "3"})):
        try:
            with av.open(str(path), "w") as container:
                stream = container.add_stream(codec, rate=fps, options=options)
                stream.height, stream.width = frames[0].shape[:2]
                stream.pix_fmt = "yuv420p"
                for frame in frames:
                    container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
                container.mux(stream.encode())
            return True
        except Exception as error:  # noqa: BLE001
            print(f"[trace] {path.name} with {codec} failed: {error}", flush=True)
    path.unlink(missing_ok=True)
    return False
