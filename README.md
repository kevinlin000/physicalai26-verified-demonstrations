# Verify the demonstrations before you train on them

Final project of the TAICA course *Physical AI* (2026), built on the course's
[Robot Learning from Evaluation Feedback](docs/course_readme.md) framework: record demonstrations in Isaac Lab, check them with an
ontology (RDF, OWL, SHACL), train ACT policies with LeRobot, evaluate them in simulation, and use what the evaluation says to improve the data.

![Ways of the mug](docs/images/routes.png)

*Spill-safe transfer: a mug of coffee must never be above an electronic device. Each line is the way of the mug in one rollout; the rows are policies
trained on different versions of the data. A line is the centre of the mug; it is red when the mug, up to 8 cm wide with its handle, passed over a part of the device, so a red line can run beside the box.*

## Results in short

**Cup stacking (Entry level).** Three datasets, the same network and settings (`cup_v0` was trained in bf16, the other two in fp16), the same 100 starts (seed 42), first training:

| Training data | Coverage requirements met | Success |
|---|---|---|
| `cup_v0`: the task's default ranges | 0 of 4 | 0 / 100 |
| `cup_v1`: the ranges of the evaluation, provided expert | 1 of 4 | 69 / 100 |
| `cup_v2`: the same starts, our expert | 4 of 4 | **93 / 100** |

The verification shows where `cup_v1` has gaps, and it can do so before anything is trained. Its policy succeeded in
58 of 60 rollouts that began outside the gaps of the blue cup and in
11 of 40 inside them.

Both were trained a second time (seed 2000, bf16) and gave 65 and 93 of 100. All 31 starts that the first policy of `cup_v1` failed were failed by the second one too, 29 of them
in the gaps. The two policies of `cup_v2` have no failed start in common.

![Coverage and success](docs/images/coverage.png)

**Spill-safe transfer (Advanced level, own task).** Success means *delivered without breaking the rule*:

| Training data | Laptop | Keyboard | Tablet | Towel | Nothing | Laptop aside |
|---|---|---|---|---|---|---|
| `desk_v0`: half of the episodes cross the laptop | 21 / 50 | – | 17 / 50 * | 24 / 25 * | 21 / 25 * | 25 / 25 * |
| `desk_v1`: all episodes keep the rule | 50 / 50 | – | 41 / 50 * | 24 / 25 * | 25 / 25 * | 25 / 25 * |
| `desk_v2`: half of the laptop episodes replaced by towel, nothing and laptop aside | 49 / 50 | 4 / 25 * | 0 / 50 * | 25 / 25 | 25 / 25 | 25 / 25 |
| `desk_v3`: 40 more laptop episodes replaced by the keyboard | 48 / 50 | 17 / 25 | 0 / 50 * | 24 / 25 | 25 / 25 | 25 / 25 |
| `desk_v4`: 40 episodes with the tablet added | 46 / 50 | 22 / 25 | 46 / 50 | 24 / 25 | 25 / 25 | 23 / 25 |

\* the training data has no episode of this scene.

- A policy trained on demonstrations that cross the laptop delivers just as many mugs, but carries more than half of them over the laptop. No check of the final state shows this. Our
  **Trajectory Safety** axis found the 100 unsafe demonstrations before the training.
- What a policy does with a device that its data does not show depends on the rest of the data. Shown detours only (`desk_v1`), it also went around the unseen tablet in
  41 of 50 rollouts, but it makes the same detour around a towel and with nothing on the way. With half of the laptop episodes replaced by scenes in which the straight way is right (`desk_v2`), the needless detours ended, and the policy carried the mug over the tablet in
  50 of 50. The comparison tool names the missing device, and with episodes that show it the result changed (keyboard: `desk_v2` to `desk_v3`; tablet: `desk_v3` to `desk_v4`).
- With all six scenes in the data (`desk_v4`), one policy goes around three kinds of devices and straight over a towel: 186 of 200 mugs delivered safely.
- This does not carry over to a new device. A game console that no dataset contains it passed safely in only 10 of 25 rollouts (in both trainings): it moves aside, but not far enough. It also goes around a harmless
  placemat of the same size (21 of 25).
- **Trained a second time** (seed 2000), the comparison at the tablet came out the same way: `desk_v1` 10, `desk_v2` 0 and `desk_v4` 40 of 50. But the second policy of `desk_v1`
  is much weaker than the first (41), because it often fails to pick up the mug, and that of `desk_v4` is worse at the keyboard (16 instead of 22 of 25). One training is one sample: [all results](docs/experiments.md#7-second-training-and-unseen-objects-planned-before-the-runs).
- Not all policies were trained in the same precision: `cup_v0`, `desk_v1`, `desk_v2` and `desk_v4` in bf16, `cup_v1`, `cup_v2` and `desk_v3` in fp16, `desk_v0` in both, one after the other. The second trainings are all in bf16. More limits: [docs/reproducibility.md](docs/reproducibility.md).

## What is new here

| Part | Where |
|---|---|
| Spill-safe transfer: scene, assets, rule monitor, two experts, eight evaluation files | [docs/spill_safe_transfer.md](docs/spill_safe_transfer.md) |
| Three verification axes: Scene Relation, Scene Context, Trajectory Safety | [docs/project_axes.md](docs/project_axes.md) |
| A second expert for cup stacking | [docs/experiments.md](docs/experiments.md) |
| A runner that records, verifies, trains, evaluates and compares from one plan file, and goes on after an interruption | [docs/experiments.md](docs/experiments.md) |
| Analyses behind every number and figure | [tools/](tools) |
| Checklist for repeating the results | [docs/reproducibility.md](docs/reproducibility.md) |

Everything else is the course's framework, unchanged unless the git history says otherwise.

## Try it

**Check a dataset in about two minutes, without a GPU or a simulator.** You need git and [uv](https://docs.astral.sh/uv/). The verification does not read the videos, so 22 MB of the dataset are enough, and it installs
26 small packages instead of the whole robot learning stack:

```bash
git clone https://github.com/kevinlin000/physicalai26-verified-demonstrations.git && cd physicalai26-verified-demonstrations
uvx --from huggingface_hub==2.8.0 hf download shuaigewei/physicalai26_desk_v0 --repo-type dataset --include "meta/*" --include "data/*" --local-dir datasets/local/desk_v0
check() { uv run --python 3.11 --no-project --with ./packages/data_verification python "$@"; }
check scripts/store.py ingest --dataset datasets/local/desk_v0
check scripts/store.py verify --store stores/desk_v0 --spec my_specs/spill_safe_transfer/*.ttl
```

It ends with `coverage spec NOT met` (and exit code 1, as intended). Under Trajectory Safety it says that the mug came too close to the laptop in 100 episodes; the terminal shows the first three, the whole list is in
`stores/desk_v0/findings/trajectory_safety.ttl`. Then compare the policy trained on this dataset with its data, and with another policy:

```bash
check scripts/store.py compare --store stores/desk_v0 --spec my_specs/spill_safe_transfer/*.ttl --rollout-log results/rollout/act_desk_v0__laptop.jsonl
check tools/compare_policies.py act_desk_v0__laptop act_desk_v3__laptop --logs results/rollout
```

**Load a policy or run the tests** with the full environment. On a fresh Ubuntu, `make install-gen` needs `make`, a C compiler with the kernel headers, and `ffmpeg`, and it installs about 7 GB.

**Record, train and evaluate** needs an NVIDIA RTX GPU and Isaac Sim 5.1 ([Getting Started](docs/getting_started.md)):

```bash
make install-sim
make launch-sim
python scripts/experiments/run_plan.py configs/plans/advanced.json    # goes on where it stopped when it is started again
```

The logs of all evaluations are in [results/](results).

## Data and models

Datasets (LeRobot v3): [`cup_v0`](https://huggingface.co/datasets/shuaigewei/physicalai26_cup_v0), [`cup_v1`](https://huggingface.co/datasets/shuaigewei/physicalai26_cup_v1), [`cup_v2`](https://huggingface.co/datasets/shuaigewei/physicalai26_cup_v2), [`desk_v0`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_v0), [`desk_v1`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_v1), [`desk_v2`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_v2), [`desk_v3`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_v3), [`desk_v4`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_v4), [`desk_all`](https://huggingface.co/datasets/shuaigewei/physicalai26_desk_all)

Models: [`act_cup_v2_nodrop`](https://huggingface.co/shuaigewei/physicalai26_act_cup_v2_nodrop), [`act_desk_v4`](https://huggingface.co/shuaigewei/physicalai26_act_desk_v4)

## License

MIT, as the course's framework ([LICENSE](LICENSE)). Written with the help of AI assistants (Claude, GPT, Gemini).
