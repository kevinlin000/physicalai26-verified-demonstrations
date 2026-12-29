# Reproducibility checklist

What is needed to repeat the experiments of this project and to check the reported
numbers. How the experiments work is described in [Experiments](experiments.md).

## 1. Fixed versions

| Item | Version | Where |
|---|---|---|
| Course repository | commit `60e3e6ec4c347115e1da25fcbc75410c79f1bafd` | the project's files are added to this commit |
| Simulator environment | Isaac Sim 5.1.0, Isaac Lab 2.3.2 and the packages pinned for them | `requirements-sim.txt`, `dependencies/` |
| General environment | LeRobot 0.4.4, PyTorch 2.7.0 and everything else | `uv.lock` |
| Assets of the desk task | written by `scripts/assets/build_desk_assets.py`, included in the repository | `packages/simulator/assets/scenes/desk/` |

Setup: [Getting Started](getting_started.md). The experiments ran on rented machines with a Tesla T4 (16 GB) or an
L4 (24 GB), 8 CPU cores and 50 GB of memory; `policy.json` names the GPU of every training.

## 2. Procedure

| Step | Command | Result to compare |
|---|---|---|
| 1. install | see Getting Started | `python -m pytest tests` passes in the general environment |
| 2. look | `python scripts/experiments/run_plan.py configs/plans/smoke.json`, then `python tools/check_desk_smoke.py` | "everything as expected"; about half an hour |
| 3. Entry | `python scripts/experiments/run_plan.py configs/plans/entry.json`, then the same with `entry_2.json` | `stores/<dataset>/verify.txt`, `outputs/rollout/*.jsonl`. The first plan also trains `act_cup_v0` and `act_cup_v1` with dropout, which we left out and do not report |
| 4. Advanced | `python scripts/experiments/run_plan.py configs/plans/advanced.json` | the same. The runs with 50 actions and on seed 7 are extra commands: [Experiments](experiments.md) §5 |
| 5. second trainings, unseen objects | `python scripts/experiments/run_plan.py configs/plans/seeds.json`, then the same with `cup_seeds.json` | the same. The specs of the plan do not name the console and the placemat, so their rollouts are compared once more by hand (below) |
| 6. state | `... run_plan.py <plan> --status` | every line starts with `ok` |

The comparison that reports "0 episodes" for the console and the placemat needs the requirements that name them (results: `results/compare/*.unseen_objects.txt`):

```bash
python scripts/store.py compare --store stores/desk_v4 --spec my_specs/spill_safe_unseen/*.ttl --rollout-log outputs/rollout/act_desk_v4__console.jsonl
```

Without the simulator, steps 3 to 5 can be checked from the published datasets and checkpoints: `store.py ingest`
and `verify` need only a dataset. What the other results need:

| Result | Needed |
|---|---|
| successes, deliveries, intervals, paired tests | the logs in `results/rollout/` |
| rollouts inside the coverage, map of gaps and successes | the logs and the dataset (its store) |
| ways of the mug, "carried straight", kinds of failure | the trajectories of the rollouts, which are too large to publish; `results/analysis/` holds what was computed from them |
| `tools/replay_policy.py`, `tools/dwell_analysis.py` | the images or frames of a dataset, and for the first a checkpoint |

## 3. Checklist

| Question | Answer |
|---|---|
| Are task, success rule and evaluation conditions written down? | [Spill-Safe Transfer](spill_safe_transfer.md) §1, 2, 6; for cup stacking the course's evaluation file, unchanged |
| Is every dataset described by a file? | `configs/datasets/*.json`: task, demonstrator, attempts, seed, ranges, light, wording |
| Is it known which recordings are in a dataset? | `configs/plans/*.json` (`from`) and `meta/chunks.json` in the dataset |
| Are failed attempts counted? | `outputs/attempts/*.jsonl`: every attempt with its start, its end and the verdict of the evaluation rule |
| Are all random seeds listed? | [Experiments](experiments.md) §4 |
| Are data for training, choosing and reporting apart? | recording seeds 1000 and up, validation seed 7, reported evaluations seed 42. Candidate settings were compared on seed 7 only; three decisions were prompted by results on seed 42 (§4) |
| Are the training settings listed? | `configs/training/*.json`; the settings actually used are in `train_config.json` of every checkpoint |
| Does a result say what it was made from? | the rollout log holds the hashes of evaluation file and checkpoint (the first two logs only that of the evaluation file), the policy the fingerprint of its dataset |
| How many episodes, and how sure is a rate? | 25 to 100 per reported evaluation (10 in the diagnoses on seed 7), 95 % Wilson intervals |
| How are two policies compared? | on the same episodes, exact McNemar test (`tools/compare_policies.py`) |
| Can every number of the report be computed again? | by the tools listed in [Experiments](experiments.md) §6; section 2 says which inputs each result needs |
| Are the verification specs justified? | every number has its reason in the comments of `my_specs/**/*.ttl` |
| Is the code tested? | `tests/test_project_axes.py`, `test_project_extensions.py`, `test_spill_safe_rules.py`, in addition to the course's tests |

## 4. What repeats exactly and what does not

- **Exactly**: the starts (positions, light, wording) of every attempt and of every rollout episode, given seed and
  number; the assets; the verification of a given dataset.
- **Not exactly**: the physics and the rendering run on the GPU, and the training uses mixed precision. Two runs with
  the same seed can differ in the last digits, and a close episode can end differently. A repeated
  evaluation should therefore be compared by its rate and by the paired table, not file by file.

**What the results do not show.** The paired tests compare two checkpoints and not two ways of training. The policies of `cup_v1`, `cup_v2`, `desk_v1`, `desk_v2` and `desk_v4`
were therefore trained a second time (names ending in `_s2`, [Experiments](experiments.md) §7 and §8): the comparisons fixed beforehand came out the same way, but the second policy of `desk_v1` is much weaker than the first.
The others were trained once. Two kinds of GPU were used in different precision ([Experiments](experiments.md) §5); set `"mixed_precision"` in `configs/training/*.json` to
avoid that. Results on seed 42 influenced three decisions: training without dropout, 100 instead of 50 executed actions for the desk (then chosen
on seed 7), and the recording of `desk_v4`. The *p* values are not corrected for the number of comparisons.

**Versions of the simulator code.** Every log except the first two (`act_cup_v2__official` and `act_cup_v2__validation`) names the hash of the simulator code that made it (`code_sha256`,
or `code_versions` if parts of an evaluation were made with different ones). First five characters:

| Version | Logs |
|---|---|
| `dfbda` (this repository) | seed 42: `console` and `placemat`, and everything of the second trainings (`_s2`) |
| `3512e` | seed 42: the original scenes of `act_desk_v1`, `act_desk_v2` and `act_desk_v4` (first trainings), the keyboard of `act_desk_v3`, `act_cup_v0_nodrop__default` |
| `7d59a` | seed 42: all of `act_desk_v0`, the other scenes of `act_desk_v3`, `act_cup_v0_nodrop__official`, `act_cup_v1_nodrop__official`, rollouts 25 to 99 of `act_cup_v2_nodrop__official`; seed 7: `act_desk_v3__diag_*` |
| `f62de` | rollouts 0 to 24 of `act_cup_v2_nodrop__official`; seed 7: `act_cup_v2_nodrop__validation_h25` |
| `24a17` | seed 7: the other validations of the cups |
| not recorded | the first evaluation and the first validation of `act_cup_v2` |

We rebuilt the first four. `3512e` lacks the console and the placemat and records all videos at half size; `7d59a` also lacks the scene in which the tablet is recorded and some comments; `f62de` also measures the shift of a device
in another way. In the evaluations made with these three no device moved by more than 0.3 mm after it had settled (allowed: 5 mm), so no result depends on that. We did not rebuild `24a17`.

To measure repeatability on your own machine, evaluate one policy twice under two names and compare the two logs:

```bash
python scripts/experiments/evaluate_policy.py --name act_cup_v2__again --task eval/cup_stacking_eval.py --checkpoint outputs/policies/act_cup_v2 --episodes 25
python tools/compare_policies.py act_cup_v2__official act_cup_v2__again --common
```
