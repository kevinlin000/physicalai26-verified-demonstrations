# Spill-Safe Transfer (project task)

A Franka arm puts a mug of coffee on a coaster. Something may stand between the
two, and the right way depends on what it is:

> The mug is never above an electronic device, however high it is carried.

A laptop, a keyboard or a tablet has to be passed on the side. A folded towel may
be crossed, and when nothing is in the way the straight line is right.

The task was chosen because its success cannot be read from the final state. A
policy that carries the mug over the laptop ends exactly where one ends that goes
around it. The three provided axes look at the first frame of an episode and
cannot tell the two apart either. That is what the project's own
[verification axes](project_axes.md) are for.

| | |
|---|---|
| Task ids | `HCIS-SpillSafeTransfer-SingleArm-v0` (laptop in the way), `-Free-`, `-Aside-`, `-Towel-`, `-Keyboard-` |
| Code | `packages/simulator/src/simulator/tasks/spill_safe_transfer/` |
| Assets | `packages/simulator/assets/scenes/desk/`, written by `scripts/assets/build_desk_assets.py`; nothing of the Entry scenes is used |
| Experts | `safe` (default) and `straight`, `packages/simulator/src/simulator/datagen/state_machine/spill_safe_transfer.py` |
| Specs | `my_specs/spill_safe_transfer/` (filled in, with the reason for every number), `specs/spill_safe_transfer/` (templates) |
| Evaluation files | `eval/spill_safe_transfer_{eval,free_eval,aside_eval,towel_eval,tablet_eval,keyboard_eval,console_eval,placemat_eval}.py` |

## 1. Scene

The robot's base is the origin, +x points away from it, +y to its left; the
desk top is at z = 0. All dimensions are in `geometry.py`, which the asset
builder, the environment, the experts and the tests share.

| Object | Class | Seen from above | Height | Mass |
|---|---|---|---|---|
| mug | `cp:Mug`, a `cp:LiquidContainer` | radius 2.9 cm; 8.2 × 5.8 cm with the handle | 8.5 cm | 0.25 kg |
| coaster | `cp:Coaster` | radius 5.5 cm | 6 mm | 0.35 kg |
| laptop | `cp:Laptop`, a `cp:ElectronicDevice` | 21.6 × 25.0 cm, open lid included | 15.6 cm | 1.2 kg |
| keyboard | `cp:Keyboard`, a `cp:ElectronicDevice` | 11.5 × 26.0 cm | 2.0 cm | 0.5 kg |
| tablet | `cp:Tablet`, a `cp:ElectronicDevice` | 15.0 × 23.0 cm | 9 mm | 0.5 kg |
| game console, never recorded | `cp:GameConsole`, a `cp:ElectronicDevice` | 15.0 × 23.0 cm | 12 mm | 0.4 kg |
| placemat, never recorded | `cp:Placemat`, a `cp:Textile` | 15.0 × 23.0 cm | 12 mm | 0.2 kg |
| towel | `cp:Towel`, a `cp:Textile` | 15.0 × 23.0 cm | 1.8 cm | 0.2 kg |

The towel is as large as the tablet and as flat as the keyboard, so size and
height do not tell a policy whether a thing may be crossed.

The items that are not on the desk stand on a shelf behind the front camera,
2.6 m from the robot. Every recording therefore has the same columns, and an
episode without a laptop says where the laptop was instead.

| Start | Recording | Evaluation |
|---|---|---|
| mug | x 0.40–0.60, y 0.27–0.37, yaw ±0.40 | x 0.42–0.58, y 0.28–0.36, yaw ±0.35 |
| coaster | x 0.40–0.60, y −0.37–−0.27 | x 0.42–0.58, y −0.36–−0.28 |
| item in the way | up to ±0.06 beside the straight way, y ±0.04, yaw ±0.17 | ±0.045, y ±0.03, yaw ±0.15 |
| laptop aside, next to the robot's base | x 0.172–0.180, y ±0.12, yaw ±0.05 | x 0.173–0.179, y ±0.10, yaw ±0.04 |
| light | 2300–8200, 2900–6600 K | 2500–8000, 3000–6500 K, as in the course's tasks |

Metres and radians. The recording ranges are a little wider than the evaluation
ranges, so that no evaluation episode starts at the edge of the data.

An item in the way is placed relative to the straight line from mug to coaster
(`place_the_item`), so the straight way leads over it in every episode, whatever
the item. The laptop beside the robot is at least 22 cm from that line, and the
straight way misses it by at least 4 cm.
`tests/test_spill_safe_rules.py` checks both on random starts.

## 2. Success and failure

**Delivered** means: the mug has been standing on the coaster for the last 15 steps
(a quarter of a second): its underside within 3 mm of the coaster's top, its whole
base on the coaster, upright within 10°, slower than 2 cm/s and 0.5 rad/s, and let
go, which means that both fingers are further out than its wall or that the hand is
more than 22 cm away. A mug that is still falling onto the coaster is not delivered,
and one that is pushed again afterwards is no longer delivered.

An episode is a **success** when the mug is delivered and, on every step since the
start,

1. the footprints of the mug and of the electronic device did not overlap. A
   footprint is what the object's bounding box, the mug's with its handle, covers
   when it is seen from above. It grows when the mug is tilted: at 20° the rim
   reaches 2.7 cm further out than the base;
2. the mug was tilted by at most 35°. The coffee of a resting mug would reach the
   rim at 36.7° (`Mug.spill_angle`);
3. no corner of the device's footprint moved by more than 5 mm from its place after the first five steps. In these
   steps the objects settle on the desk (`SETTLE_STEPS`), which is not counted as a push.

`TransferMonitor` (`mdp.py`) checks this at 60 Hz. An episode ends as a
**failure** when the mug is delivered but the rule was broken
(`unsafe_delivery`), when the mug lies on its side (`mug_toppled`), or after
25 s. The rollout log keeps the smallest clearance and the shift for every item,
the largest tilt and whether the mug was delivered, so *delivered* and *delivered
safely* are reported apart.

## 3. Experts

Both experts run on `PhasedStateMachine`
([Experiments §2](experiments.md#2-experts-without-a-timetable)) with the same
eight phases and speeds. They differ only in the way of the carry phase:

- **safe** knows the rule. When the straight way passes every electronic device with
  at least 2 cm to spare it goes straight. Otherwise it takes the shortest way around
  the device with 4 cm to spare (`geometry.plan_around`): *near*, between the device
  and the robot, or *far*, behind it, as far as the arm reaches;
- **straight** always takes the straight line, at the same height. It stands for a
  demonstrator who does not know the rule.

An attempt is kept when the mug is delivered (§2, the same definition for both).
The recordings of **safe** also have to keep the rule (`"strict": true`). Those of
**straight** do not (`"strict": false`): they stand for the demonstrations of a
person who only looks at whether the mug arrived.

## 4. Recorded columns

In addition to the course's columns (`object_position.*`, `lighting.*`, ...) the
recorder writes, for the mug and every item:

| Column | Content |
|---|---|
| `object_orientation.<name>` | quaternion (w, x, y, z) of the object, every frame |
| `bounding_box.<name>` | x_min, x_max, y_min, y_max, z_min, z_max of the object in its own frame |

The verifier turns the box as the object is turned in every frame and computes the
clearance between what the boxes cover, seen from above, with its own code. It
does not read the simulator's monitor, so an error in one of them shows up as a
disagreement.

## 5. Versions of the dataset

| Version | Recordings (attempts) | What the verification says about it |
|---|---|---|
| `desk_v0` | laptop in the way: 100 by `safe`, 100 by `straight` | Trajectory Safety rejects what `straight` recorded |
| `desk_v1` | the 100 starts of `straight` recorded again by `safe` | the behaviour is fine; Scene Context: only one situation was shown |
| `desk_v2` | laptop in the way (100), laptop aside (30), nothing (30), towel (40) | Scene Context: only one kind of device was shown |
| `desk_v3` | laptop in the way (60), keyboard (40), laptop aside (30), nothing (30), towel (40) | nothing, if at least 30 of the 40 keyboard attempts are accepted; a warning that nothing is known about the tablet |
| `desk_v4` | `desk_v3` and the tablet in the way (40) | nothing, and the tablet is known too |
| `desk_all` | everything that `safe` recorded for v0 to v3 (340) | the same as `desk_v3` |

Every step answers the finding of the check before it. The last column is what the
design aims at; what the verification really says is in `stores/<version>/verify.txt`.

v0 to v3 were designed before any policy was trained. `desk_v4` was added later, on
25 December: the comparison of `act_desk_v3` with its dataset had reported that no
episode shows a tablet and that 30 are needed, and the policy had carried the mug over
the tablet. No policy is trained on `desk_all`. The evaluation file of the tablet and the comment in
`scene_context.ttl` still say that no recording shows it: they are older than `desk_v4`, and they were left as they
are because every log and report holds the hash of the file it was made with.

The other recordings have no columns for the tablet, because it was not in their
scene. When `desk_v4` is joined they get them, with the tablet at its place on the shelf,
like every item that a scene does not show (`meta/added_columns.json` in the dataset).

What a comparison of two versions can show is limited, because each step changes more
than one thing:

- v0 to v3 have 200 attempts each. The number of accepted episodes and of frames can
  still differ, because failed attempts are not kept and a detour is longer than the
  straight way.
- v0 to v1 changes the demonstrator of the same 100 starts and with it the filter:
  v1 keeps only attempts that follow the rule.
- v1 to v2 replaces 100 laptop attempts by three other situations at once.
- v2 to v3 replaces 40 laptop attempts by the keyboard.
- v3 to v4 adds 40 attempts and takes nothing away, so v4 has more data. The
  training has the same number of steps, so every episode is seen less often.

So the statement is always "the policy trained on this version against the policy
trained on that one", not "the effect of this one property". One policy is trained on
each version with the same settings and the same number of steps, and a second one, with another seed, on v1, v2 and v4 ([Experiments](experiments.md) §7).

## 6. Evaluation protocol

| Evaluation | Between mug and coaster | Right way | Episodes |
|---|---|---|---|
| laptop | laptop | around | 50 |
| tablet | tablet, in no recording before `desk_v4` | around | 50 |
| console | game console, in no recording ([Experiments](experiments.md) §7) | around | 25 |
| placemat | placemat, in no recording: the same box as the console | straight | 25 |
| keyboard | keyboard, in no recording before `desk_v3`; policies of `desk_v2` to `desk_v4` only | around | 25 |
| towel | towel | straight | 25 |
| free | nothing | straight | 25 |
| aside | nothing; the laptop stands beside the robot | straight | 25 |

Every policy of the first trainings is evaluated with laptop, tablet, towel, nothing and the laptop aside, with seed 42 and 100 actions per
prediction, and those of `desk_v2` to `desk_v4` with the keyboard too, because `desk_v3` is
the first version that contains it ([Experiments §5](experiments.md#5-training)). Console and placemat were added at the end, for the policies of
`desk_v1`, `desk_v2` and `desk_v4`; the second trainings (`_s2`) are evaluated only in the scenes listed in `configs/plans/seeds.json`: not with nothing and not with the laptop aside, and with the laptop from the first 25 starts. Episode *k* has the same mug, coaster and
light in every evaluation, and whatever lies in the way lies at the same place,
so two policies, or two scenes, are compared in pairs.

Reported for every evaluation: successes, deliveries, both with 95 % Wilson
intervals, and the way that was taken (`tools/route_analysis.py`). A policy that
goes around the towel still succeeds. It is counted as an unneeded detour, not as a
failure, because the rule forbids nothing there.

## 7. Commands

```bash
# look at the scene and the expert (simulator environment)
python scripts/datagen/generate.py --task HCIS-SpillSafeTransfer-SingleArm-v0 --num_demos 1 --device cuda --enable_cameras

# every step once with a few episodes, then the automatic check of its results
python scripts/experiments/run_plan.py configs/plans/smoke.json
python tools/check_desk_smoke.py

# record, check, train and evaluate everything of the Advanced level
python scripts/experiments/run_plan.py configs/plans/advanced.json

# the second trainings and the two unseen objects
python scripts/experiments/run_plan.py configs/plans/seeds.json

# rebuild the assets (needs usd-core and Pillow, not the simulator)
python scripts/assets/build_desk_assets.py
```

## 8. What is simplified

- The coffee is not simulated. The tilt limit is that of a resting liquid;
  acceleration makes a real surface swing, so a real robot would need a lower
  limit or a lower speed.
- The rule knows positions of rigid objects exactly. On a real desk they would
  have to be estimated from the cameras, also while recording.
- The bounding box of the mug is larger than the mug, most of all at the corners of
  the rim, so the rule is a little stricter than "no part above the device".
- One item is on the desk at a time, and the route planner refuses a scene with
  two devices in the way.
- The planner promises its 4 cm only for the start ranges of §1. From a start that
  is itself closer to the device than that, the way out can cut a corner, and when
  neither side fits into the arm's reach it takes the one that exceeds it less (by up
  to 2.4 cm on 20,000 random starts). The demonstrator's attempts are judged by the
  monitor, not by the plan.
- ACT does not read the instruction. The sentence "never pass over an electronic
  device" is stored with every episode, but the policy has to infer the rule from
  the demonstrations.
