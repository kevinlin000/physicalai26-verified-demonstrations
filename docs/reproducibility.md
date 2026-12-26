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
| 3. Entry | `python scripts/experiments/run_plan.py configs/plans/entry.json`, then the same with `entry_2.json` | `stores/<dataset>/verify.txt`, `outputs/rollout/*.jsonl` |
| 4. Advanced | `python scripts/experiments/run_plan.py configs/plans/advanced.json` | the same |
| 5. state | `... run_plan.py <plan> --status` | every line starts with `ok` |

Without the simulator, steps 3 and 4 can be checked from the published datasets and checkpoints: `store.py ingest`
and `verify` need only a dataset, `store.py compare` and the tools in `tools/` only the logs and traces.

## 3. Checklist

| Question | Answer |
|---|---|
| Are task, success rule and evaluation conditions written down? | [Spill-Safe Transfer](spill_safe_transfer.md) §1, 2, 6; for cup stacking the course's evaluation file, unchanged |
| Is every dataset described by a file? | `configs/datasets/*.json`: task, demonstrator, attempts, seed, ranges, light, wording |
| Is it known which recordings are in a dataset? | `configs/plans/*.json` (`from`) and `meta/chunks.json` in the dataset |
| Are failed attempts counted? | `outputs/attempts/*.jsonl`: every attempt with its start, its end and the verdict of the evaluation rule |
| Are all random seeds listed? | [Experiments](experiments.md) §4 |
| Are data for training, choosing and reporting apart? | recording seeds 1000 and up, validation seed 7, reported evaluations seed 42; nothing is chosen on seed 42 |
| Are the training settings listed? | `configs/training/*.json`; the settings actually used are in `train_config.json` of every checkpoint |
| Does a result say what it was made from? | the rollout log holds the hashes of evaluation file and checkpoint, the policy the fingerprint of its dataset |
| How many episodes, and how sure is a rate? | 25 to 100 per evaluation, 95 % Wilson intervals |
| How are two policies compared? | on the same episodes, exact McNemar test (`tools/compare_policies.py`) |
| Can every number of the report be computed again? | by the tools listed in [Experiments](experiments.md) §6 from the logs |
| Are the verification specs justified? | every number has its reason in the comments of `my_specs/**/*.ttl` |
| Is the code tested? | `tests/test_project_axes.py`, `test_project_extensions.py`, `test_spill_safe_rules.py`, in addition to the course's tests |

## 4. What repeats exactly and what does not

- **Exactly**: the starts (positions, light, wording) of every attempt and of every rollout episode, given seed and
  number; the assets; the verification of a given dataset.
- **Not exactly**: the physics and the rendering run on the GPU, and the training uses mixed precision. Two runs with
  the same seed can differ in the last digits, and a close episode can end differently. A repeated
  evaluation should therefore be compared by its rate and by the paired table, not file by file.

**What the results do not show.** Every policy was trained once, with one seed, so the tests compare two checkpoints and not two ways of
training. Two kinds of GPU were used in different precision ([Experiments](experiments.md) §5); set `"mixed_precision"` in `configs/training/*.json` to
avoid that. Results on seed 42 influenced three decisions: training without dropout, 100 instead of 50 executed actions for the desk (then chosen
on seed 7), and the recording of `desk_v4`. The *p* values are not corrected for the number of comparisons.

To measure repeatability on your own machine, evaluate one policy twice under two names and compare the two logs:

```bash
python scripts/experiments/evaluate_policy.py --name act_cup_v2__again --task eval/cup_stacking_eval.py --checkpoint outputs/policies/act_cup_v2 --episodes 25
python tools/compare_policies.py act_cup_v2__official act_cup_v2__again --common
```
