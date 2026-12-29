# Results

Text files only (the folder name of the rented machines is cut from the paths): everything needed to check the reported numbers without a simulator or a GPU.

| Folder | Content |
|---|---|
| `rollout/` | one log per evaluation, `<policy>__<evaluation>.jsonl`. First line: evaluation file, seed, number of actions, hashes of evaluation file and checkpoint. Then one line per rollout |
| `compare/` | what `scripts/store.py compare` said about each evaluation and the dataset of its policy |
| `verify/` | what `scripts/store.py verify` said about each dataset |
| `attempts/` | every recording attempt, also the failed ones, with the reason |
| `training/` | settings and losses of every policy |
| `film/` | rollouts that were run again to film them in full size, compared with the reported ones in `analysis/reruns_film.json` |
| `analysis/` | output of the programs in `tools/` |
| `numbers.json` | every number of the report under a name, written by `tools/report_numbers.py` |

Names of evaluations: `official` is the course's evaluation file for cup stacking; `laptop`, `keyboard`, `tablet`, `towel`, `free`, `aside` are the six desk scenes, `console` and `placemat` two objects that no dataset contains, all with seed 42.
Policies ending in `_s2` are second trainings on the same data (seed 2000 instead of 1000, all in bf16).
`validation` and `diag` use seed 7 and were used for choosing. `_h25`, `_h50`, `_h100` give the number of actions per prediction where it differs from the reported setting.

Two examples that need only this folder:

```bash
python tools/compare_policies.py act_desk_v0__laptop act_desk_v3__laptop --logs results/rollout
python tools/compare_policies.py act_cup_v1_nodrop__official act_cup_v2_nodrop__official --logs results/rollout
```

The ways of the mug and the kinds of failure (`analysis/routes.json`, `analysis/failures.json`) were computed from recorded trajectories, which are too large for
this repository. The datasets and the best policies are on the Hugging Face Hub; the links are on the [front page](../README.md).
