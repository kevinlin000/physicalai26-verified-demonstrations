# Experiments

How the datasets, policies and evaluations of this project were made, and how to
make them again. The task of the Advanced level is described in
[Spill-Safe Transfer](spill_safe_transfer.md), the added verification axes in
[Project Axes](project_axes.md), and the checklist for a repetition in
[Reproducibility](reproducibility.md).

## 1. One command per level

```bash
python scripts/experiments/run_plan.py configs/plans/entry.json       # cup stacking, first round
python scripts/experiments/run_plan.py configs/plans/entry_2.json     # cup stacking, second round: training without dropout
python scripts/experiments/run_plan.py configs/plans/advanced.json    # spill-safe transfer
python scripts/experiments/run_plan.py configs/plans/entry.json --status
python scripts/experiments/run_plan.py configs/plans/advanced.json --only act_desk_v0,act_desk_v1   # a part of a plan
python scripts/experiments/run_plan.py configs/plans/advanced.json --train_only --trainings 2         # only the trainings, two at a time: no simulator needed
```

A plan names datasets, policies and evaluations. `run_plan.py` works on it in three lanes
that run side by side and share the GPU memory: one records what is missing, joins the
chunks and runs `store.py ingest` and `verify`; one trains each policy as soon as its
dataset is there; one evaluates it as soon as it is trained and runs `store.py compare`.
`configs/plans/both.json` joins `entry_2.json` and `advanced.json`: one machine records the
desk while it trains the cup policies, and the recording starts only when
`tools/check_desk_smoke.py` has accepted the smoke test. The parts can also be run by hand:

| Step | Command | Environment |
|---|---|---|
| record | `scripts/experiments/record_dataset.py configs/datasets/<name>.json` | simulator |
| join | `scripts/experiments/merge_chunks.py <name> [--from <name> ...]` | general |
| check | `scripts/store.py ingest --dataset ...`, `scripts/store.py verify --store ... --spec ...` | general |
| train | `scripts/experiments/train_policy.py --name <policy> --dataset <name>` | general |
| evaluate | `scripts/experiments/evaluate_policy.py --name <policy>__<evaluation> --task eval/<file>.py --checkpoint <folder>` | simulator |
| compare | `scripts/store.py compare --store ... --spec ... --rollout-log outputs/rollout/<policy>__<evaluation>.jsonl` | general |

`SIM_PREFIX` and `GEN_PREFIX` hold the commands that enter the two environments when
the steps are started from outside, for example `GEN_PREFIX="uv run"`.

An interrupted plan goes on where it stopped. A result counts as complete only when it answers the present
request (`results.py`): an attempt log holds the configuration it was recorded with, a policy its training settings and
the fingerprint of its dataset, a rollout log the seed and the hashes of the evaluation file and of the checkpoint. After a
change of one of them the old result is not used again. The first results (22 December) do not hold a request; only a plan
with `"accept_unmarked_results": true` uses them, and only when everything that they do say agrees.
A change of the simulator's code is written down but does not void a result; `tools/compare_policies.py` says when two
evaluations were made with different code.

A dataset configuration (`configs/datasets/*.json`, format in
`simulator/datagen/data_config.py`) holds everything that decides which episodes are
recorded: task, expert, number of attempts, seed, start ranges, light, wording. The
default ranges of the course's task files are not edited.

## 2. Experts without a timetable

The course's experts give every phase a fixed number of steps, and limit the hand to
steps of 1.8 cm, which with the arm's gains is about 0.14 m/s. The 120 steps in which
the blue cup is carried therefore cover about 0.29 m, and the 240 steps before the
gripper closes about 0.58 m. When a way is longer, the gripper opens or closes too
early.

`PhasedStateMachine` (`datagen/state_machine/phased.py`) ends a phase when the hand
has arrived: within the phase's tolerance (0.4 to 2 cm) and slower than 4 cm/s. Then it may stay for some more steps, for example
while the fingers close; this time is not started again if the hand is pushed away meanwhile. Each phase is a minimum-jerk path whose
duration follows from its length; velocity feed-forward and a small integral term keep the hand on the path. If the
hand has not arrived one second after the planned end, the phase ends anyway and its name is written to the attempt log
(`timeouts`); an attempt ends after 1200 steps at the latest. The actions are the course's (seven absolute joint
targets and the gripper), and no joint gain is changed.

`tools/expert_audit.py` compares two experts on the same starts from the attempt logs.
On the 200 starts that `cup_v1` and `cup_v2` share, judged by the rule of the evaluation file,
the course's expert stacked the cups 86 times and the paced expert 184 times; one start was
solved by the course's expert alone.

## 3. One environment per process

Recording and evaluation run one environment per process and several processes side by
side. `--num_envs 4` would be faster, but the environments are not independent of each
other: `tools/light_probe.py` gives every environment the same scene and the same light
and measures the mean brightness of both cameras (0 to 255, after 180 steps, cup
stacking scene, 5000 at 5600 K):

| Environments | Front camera | Wrist camera |
|---|---|---|
| 1 | 124.9 | 103.5 |
| 4 (default spacing) | 125.8, 131.7, 132.8, 131.1 | 103.5, 128.1, 142.4, 121.4 |
| 4 (60 m apart) | 127.2, 129.3, 130.9, 133.8 | 103.5, 115.8, 133.5, 127.3 |

Environment 0 sees what a single environment sees, the others see extra reflections.
Moving the environments apart does not remove them. The recorded `lighting.*` columns do not show the difference,
because the light's own values are equal. A dataset recorded with several environments would contain
unrecorded variation, and an evaluation would depend on the number of environments.

Speed comes from processes instead (`run_queue.py`): each has its own copy of the
scene, a crashed one is repeated alone, and the seed of a chunk of 25 attempts is
`seed + chunk`, so a repeated chunk starts from the same scenes.

## 4. Seeds and splits

| Use | Configurations | Seeds |
|---|---|---|
| recording, cups | `cup_wide_*`, `cup_wide_*_2`, `cup_default_course` | 1000–1002, 1100–1104, 2000–2007 |
| recording, desk | `desk_laptop_a`, `_b`, `_c` and `_c_unaware`, `desk_free`, `desk_aside`, `desk_towel`, `desk_keyboard`, `desk_tablet` | 3000–3002, 3010–3011, 3020–3023, 3030–3031, 3040–3041, 3050–3051, 3060–3061, 3070–3071 |
| smoke test | `look_*` | 9000–9005 |
| training | `configs/training/*.json` | 1000; 2000 for the second trainings (`act_no_dropout_seed2.json`) |
| reported evaluations; three decisions were prompted by them, see below | `eval/*_eval.py` | 42 |
| validation: the number of actions per prediction was chosen here | `eval/cup_stacking_eval.py`, `eval/spill_safe_transfer_eval.py` | 7 |
| a look at the tablet with 100 actions, nothing chosen | `eval/spill_safe_transfer_tablet_eval.py` | 7 |

One recording seed belongs to one chunk of 25 attempts. `desk_laptop_c` and `desk_laptop_c_unaware` share their seeds
on purpose: same starts, another demonstrator.

The starts of a rollout depend only on the seed and the number of the episode
(`rollout.py`), not on the policy. All policies face the same episodes and are compared in pairs with
`tools/compare_policies.py`, which first checks that the starts really are the same: places, directions, light and
instruction (exact McNemar test, Wilson intervals). No recording uses the starts of seed 42.
Results on them led to an action three times: the misses of the first cup policy, seen there and on seed 7, led to the training without
dropout; the number of actions per prediction for the desk was looked at again and then chosen on seed 7 (section 5); and `desk_v4` was
recorded for the tablet that `desk_v3` does not contain.

`eval/cup_stacking_default_eval.py` is a control for the policy of `cup_v0`: the provided evaluation in the ranges in
which that dataset was recorded.

## 5. Training

ACT with LeRobot's default architecture, chunks of 100 actions, batch size 8, learning
rate 1e-5, seed 1000, mixed precision; 60,000 steps for cup stacking and 100,000 for the desk,
whose episodes are longer. Dataset versions are compared under one configuration, but not always in one precision:
`train_policy.py` picks the precision that the card supports: fp16 on a T4, bf16 on an L4.
Our policies of `cup_v1`, `cup_v2` and `desk_v3` were trained in fp16, those of `cup_v0`, `desk_v1`,
`desk_v2` and `desk_v4` in bf16, that of `desk_v0` in fp16 up to step 40,000 and in bf16 after it. The
reconstruction losses do not differ visibly; the KL term settles at about 0.0004 in fp16 and 0.007 in bf16. `train_policy.py` runs
LeRobot's training script and adds `metrics.csv` with both parts of the loss.

There are two configurations. `act.json` keeps LeRobot's default dropout of 0.1;
`act_no_dropout.json` sets it to 0 and changes nothing else. The first policy
(`act_cup_v2`, with dropout) missed the cup in most of its failures, and on images from its own
training data its prediction was off to one side. With dropout switched on for the prediction,
as in the training, and averaged over 12 passes, the shift was almost gone. A network that
is trained with dropout and used without it is not the same function; in a regression
that can show as a constant shift. The second round of the Entry level (`entry_2.json`) therefore
repeats the training on the same data without dropout, and the Advanced level uses that
configuration from the start.

On the same recorded images the policy without dropout is closer to the demonstrations. In the
simulator that alone was not enough: when it carried out all 100 actions of a prediction it
reached the cup in few episodes, because the prediction made at step 100 was several
centimetres off, and nothing corrected it before the hand closed around step 190. With a new
prediction every 50 steps it succeeded far more often. The number of actions per prediction
was chosen on the validation seed 7 before any official episode of these policies, and all
three policies of the second round use the same number (50).

The Advanced level started with the same 50 and changed to 100. The first evaluation of
`act_desk_v3` (seed 42, 50 actions) failed mostly in one way: the mug was carried to the
coaster and never lowered. In the demonstrations the raised mug is within 3 cm of the coaster's centre for about
100 steps (`tools/dwell_analysis.py`). A likely reason, which was not tested: a policy that predicts again every 50 steps
starts this phase again and again.
On ten starts of the validation seed 7 the same policy delivered in 0 of 10 rollouts with 50 actions
and in 10 of 10 with 100. All desk policies are therefore evaluated with 100. This was decided
after the results of seed 42 with 50 actions had been seen; they are kept under the names
`act_desk_v3__<scene>_h50`, and both are reported. These runs are not part of a plan; they were started by hand:

```bash
P=outputs/policies/act_desk_v3
python scripts/experiments/evaluate_policy.py --name act_desk_v3__laptop_h50 --task eval/spill_safe_transfer_eval.py --checkpoint $P --episodes 50 --action_horizon 50
python scripts/experiments/evaluate_policy.py --name act_desk_v3__diag_s7_h50 --task eval/spill_safe_transfer_eval.py --checkpoint $P --episodes 10 --seed 7 --action_horizon 50
python scripts/experiments/evaluate_policy.py --name act_desk_v3__diag_s7_h100 --task eval/spill_safe_transfer_eval.py --checkpoint $P --episodes 10 --seed 7 --action_horizon 100
```

`act_desk_v3__diag_tablet_s7_h100` is the third command with `eval/spill_safe_transfer_tablet_eval.py`. The other `_h50` runs use the evaluation files of their
scenes (25 episodes, 50 for the tablet).

Measured on a T4: 0.53 s per step in full precision, 0.28 s in mixed precision, and
0.50 s in mixed precision with batch size 16, so a larger batch saves nothing.

One training seed says nothing about how much a policy varies from training to training. A difference between
two policies is therefore a statement about these two checkpoints first.

## 6. Tools for the analysis

`bash scripts/experiments/analyse.sh` runs all of them for the evaluations that are in `outputs/`.

| Tool | Question |
|---|---|
| `tools/compare_policies.py` | do two policies differ on the same episodes? |
| `tools/failure_analysis.py` | in which phase did the failed episodes end? |
| `tools/replay_policy.py` | how far off is the prediction on recorded images, without a simulator? |
| `tools/compare_recordings.py` | did two recordings with the same seed give the same numbers? |
| `tools/report_numbers.py` | what exactly does the report say? (every number, as LaTeX macros) |
| `tools/scene_figure.py` | which way did the mug take, seen by the front camera? |
| `tools/hub_cards.py` | the descriptions of the published datasets and policies |
| `tools/plot_training.py` | has the training settled? (loss curves) |
| `tools/route_analysis.py` | which way did the mug take, and which way was right? (desk) |
| `tools/coverage_effect.py` | did the policy fail where its dataset has gaps? |
| `tools/dwell_analysis.py` | how long do the demonstrations stop above the coaster? |
| `tools/rollout_strip.py` | pictures of rollouts at the moments that matter |
| `tools/next_recording.py` | which starts should be recorded next, given a validation run? |
| `tools/repair_dataset.py` | which recordings hold the rejected episodes, and what replaces them? |
| `tools/expert_audit.py` | where does a scripted expert fail? |
| `tools/light_probe.py` | do parallel environments change the images? |
| `tools/check_desk_smoke.py` | does the simulator do what the desk task says? |

## 7. Second training and unseen objects (planned before the runs)

Written on 2026-12-27, before any of these results existed. Two questions were left open by the evaluations above, and
`configs/plans/seeds.json` answers both.

**Does the result depend on one training?** `desk_v1`, `desk_v2` and `desk_v4` are trained a second time with seed 2000 instead of 1000 and
always in bf16 (`act_no_dropout_seed2.json`; the first three were trained in bf16 as well). The policies are called `act_desk_v?_s2`. They start from the
same places as the first ones: 50 with the tablet, the first 25 in the other scenes. What counts as a repetition of the main result:

1. with the tablet, the second policy of `desk_v1` succeeds more often than that of `desk_v2` (paired McNemar test, p < 0.05), and
2. the second policy of `desk_v4` succeeds more often than that of `desk_v2` (the same test).

Both trainings are reported, whatever comes out.

**Has the policy learned "device", or three devices?** A handheld game console and a woven placemat are in no dataset. They have the same
box, 15 by 23 by 1.2 cm, over the same area as the tablet and the towel, and stand at the same places, so only the look differs. The
rule protects the console and not the placemat. 25 starts each, for the policies of `desk_v1` (one device, always around), `desk_v2` (one
device and scenes with a free way) and `desk_v4` (three devices). How the outcome will be read, by the way of the mug (`tools/route_analysis.py`):

| Console | Placemat | Reading |
|---|---|---|
| around | straight | the policy treats unseen objects as their class; its data shows more than single objects |
| around | detour | it goes around whatever it does not know |
| over it | straight | it knows the devices of its data and nothing more |
| over it | detour | the look of single objects decides, in a way that we cannot name |

We expect the first policy to go around both and the second to cross both. For `desk_v4` we do not know.

**Results** (written afterwards, numbers from `results/`). Second training at the tablet: `act_desk_v1_s2` 10, `act_desk_v2_s2` 0, `act_desk_v4_s2` 40 of 50, so both comparisons came out as before
(10 to 0, p = 0.002; 40 to 0, p < 0.001). Console, safe: `act_desk_v1` 17, `act_desk_v2` 0, `act_desk_v4` 10 and `act_desk_v4_s2` 10 of 25. Placemat, detours: 20, 19, 21 and 22 of 25.
By the table above, `desk_v1` goes around whatever is there, and for `desk_v2` and `desk_v4` the look of the single object decides in a way that we cannot name. The table does not say how to sum up mixed outcomes;
we went by the majority of the rollouts (`act_desk_v4`: above the console in 15 of 25, a detour at the placemat in 21, both from 14 starts). One new device cannot show whether a network holds the class "device". It shows that the safe way past the tablet did not carry over reliably.

The other scenes, first and second training, successes (laptop: the same 25 starts):

| Policy | Laptop | Keyboard | Tablet | Towel |
|---|---|---|---|---|
| `desk_v1` | 25, 14 of 25 | | 41, 10 of 50 | 24, 9 of 25 |
| `desk_v2` | 24, 24 of 25 | 4, 0 of 25 | 0, 0 of 50 | 25, 24 of 25 |
| `desk_v4` | 24, 25 of 25 | 22, 16 of 25 | 46, 40 of 50 | 24, 25 of 25 |

These comparisons between the two trainings were not planned. `act_desk_v1_s2` never lifted the mug in 51 of these 100 rollouts, and in 39 of the 49 that began with the mug less than 50 cm in front of the robot's base (its *x* coordinate);
`act_desk_v1` always lifted it from the same starts. The two trainings differ only in the seed. We do not know why the second one fails there.

## 8. A second training of the cup policies (planned before the runs)

Written on 2026-12-28 at 21:35, after the second training of `desk_v1` and before any result of this section. That training had the same data, the same
settings and nearly the same final loss as the first, and yet its policy often misses the mug when it stands close to the robot: 10 instead of 41 of 50 safe deliveries
with the tablet. So one training can differ much from another, and the step from 69 (`cup_v1`) to 93 of 100 (`cup_v2`) rests on one training each.

`configs/plans/cup_seeds.json` therefore trains both a second time, as `act_cup_v1_s2` and `act_cup_v2_s2`: seed 2000 instead of 1000, both in bf16 on the same kind
of GPU (the first two ran in fp16), 60,000 steps, no dropout, 50 actions per prediction, the official evaluation (100 starts, seed 42).

- The step counts as repeated if `act_cup_v2_s2` succeeds more often than `act_cup_v1_s2` (paired McNemar test, p < 0.05).
- If not, we say that the step cannot be told from the chance of a training.
- Both results are reported, whatever comes out, and no training is added after them.

**Results** (written afterwards). `act_cup_v2_s2` 93, `act_cup_v1_s2` 65 of 100; 32 starts were solved only by the first and 4 only by the second (p < 0.001), so the step was repeated.
Seen afterwards: all 31 starts that `act_cup_v1_nodrop` failed were failed by `act_cup_v1_s2` too, 29 of them in gaps of the blue cup; `act_cup_v2_nodrop` and `act_cup_v2_s2`, with 7 failures each, have no failed start in common.
This fits gaps in the data as the reason in the first case and not in the second. It proves neither: gaps may lie at harder places, and two sets of 7 out of 100 starts drawn at random share none in 59 % of all cases.

## 9. Changes to provided files

| File | Change | Why |
|---|---|---|
| `scripts/datagen/generate.py` | options `--data_config`, `--expert`, `--strict`, `--attempt_log`; without them it behaves as before | datasets described by a file; every attempt logged, failed ones too |
| `packages/simulator/.../utils/lerobot_recorder.py` | writes the columns of `trajectory_columns.py` when a task asks for them; images are written by 4 threads | trajectory checks; recording speed |
| `packages/simulator/.../utils/episode_buffers.py` | waits for the image threads before images are deleted | needed by the line above |
| `packages/simulator/.../tasks/__init__.py` | registers the new task | |
| `packages/data_verification/.../registry.py`, `figures.py` | the new verifiers and their figures; `PROVIDED_AXES` names the course's three | |
| `scripts/store.py` | `--json` also writes results that contain decimals or cells | the lighting axis could not be exported |
| `tests/test_image_augmentation_and_object_property.py` | the test that every provided task ships one spec per axis reads `PROVIDED_AXES` instead of `VERIFIERS` | the provided tasks have no specs for the project's axes |
| `tests/test_object_position_coverage.py` | the expected error message lists six axes instead of three | the message names every registered axis |
| `tests/test_rollout_comparison.py` | looks for `reset_rollout_round(...)`, the line that `rollout.py` contains, instead of an older one | the test failed in the original repository too; the order it checks is unchanged |

`scripts/rollout.py`, the course's evaluation files, the three tasks, the three axes and the
course's experts are unchanged. `scripts/rollout_traced.py` starts `rollout.py` and adds
traces, videos and entries in the log; policy, environment, seeds and success rule stay as they are.
