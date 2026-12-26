# Three more axes for the verification tool (project extension)

The provided tool checks three axes: Object Poses, Image Augmentations and
Object Properties. All three read the first frame of an episode, object by
object. This project adds three verifiers to the same registry. They use the same
store, specs, commands and reports:

| Axis | Question | Files |
|---|---|---|
| **Scene Relation** | Are the *relations between* the objects covered, not only each object by itself? | `axes/scene_relation/` |
| **Scene Context** | Was every *kind of situation* shown that asks for another behaviour? | `axes/scene_context/`, `ontology/objects.ttl` |
| **Trajectory Safety** | Is the *behaviour* in the demonstrations acceptable, not only their start and end? | `axes/trajectory_safety/`, `trajectory.py` |

```bash
python scripts/store.py ingest --dataset datasets/<user>/<name>
python scripts/store.py verify --store stores/<name> --spec my_specs/spill_safe_transfer/*.ttl
python scripts/store.py compare --store stores/<name> --spec my_specs/spill_safe_transfer/*.ttl --rollout-log outputs/rollout/<log>.jsonl
```

## 1. Classes of objects

Two of the axes are written for classes, not for names. `ontology/objects.ttl` holds the hierarchy:

```
cp:TaskObject
  cp:LiquidContainer    cp:Mug, cp:Glass, cp:Bowl
  cp:ElectronicDevice   cp:Laptop, cp:Keyboard, cp:Tablet, cp:Phone
  cp:Textile            cp:Towel
  cp:Coaster
```

A spec says what the objects of its scene are (`spec:laptop a cp:Laptop ; cp:name "laptop"`). A new
device then needs one line in the spec and no change in the ontology, the shapes or the code
(`test_the_rule_follows_the_class_of_the_object`).

## 2. Scene Relation

Object Poses covers the start area of each object with a grid. Two such grids can
both be full while a part of their joint distribution is empty. In cup stacking
this happens by itself: the course's expert gives the hand 120 steps to carry the
cup, which is enough for about 0.29 m, so episodes with the cups further apart
fail and never reach the dataset (5 of 57 attempts with 0.29 to 0.41 m succeeded).
The other episodes still fill the cells of each single cup.

A requirement of this axis takes one number per episode, splits its range into
cells and asks for a minimum of episodes in each:

| Requirement | Number |
|---|---|
| `cp:PairDistanceRequirement` | distance between two objects |
| `cp:ObstacleOffsetRequirement` | signed distance of an obstacle from the straight way between an object and its goal; positive on the left. Episodes in which the obstacle is further away than `cp:maximumOffset` or not beside the way at all are not counted |

The numbers come from the initial positions in the store, so the axis also works
on datasets that were recorded before it existed. It refines the STAR-Gen axis Object Poses (VB-POSE).

## 3. Scene Context

Which way is right depends on what stands between the mug and the coaster. A dataset
in which a laptop always stands there cannot teach the difference between "go around
devices" and "always go around". The axis asks for every situation the behaviour depends on:

| Requirement | Met when |
|---|---|
| `cp:BlockedWayRequirement` | in at least `cp:minEpisodes` episodes an object of `cp:betweenClass` stands on the way, for each of at least `cp:minKinds` different kinds of object |
| `cp:FreeWayRequirement` | in at least `cp:minEpisodes` episodes every object is clear of the way |

*On the way* means at most `cp:maximumOffset` beside the straight line from the carried object to its goal, *clear of the way* at least
`cp:minimumOffset`. In between it depends on the object whether the straight way leads over it, so such an episode counts
for neither requirement, and the report says how many there are. Kinds are classes: two laptops with different names are
one kind. An object that is in the recordings but not in the spec is an error, because it could stand on a way that
would otherwise be called free.

In STAR-Gen's terms this is Interacting Scene (VB-ISC): the scene, not the manipulated object, asks for a different motion.

## 4. Trajectory Safety

> While a `cp:LiquidContainer` is carried, its footprint keeps a minimum distance
> from the footprint of every `cp:ElectronicDevice`, it is not tilted too far, and
> the device stays where it is.

How a dataset is checked:

1. `trajectory.py` reads every frame and computes, for every object that was
   carried and every other object with a bounding box, the smallest distance
   between their footprints, that is between what the two boxes cover when they are seen from above, turned and
   tilted as they are in that frame (the largest tilt and the shift likewise). These
   become `cp:Transport` facts in the store. Frames that are missing or doubled and quaternions
   that are not of length one are errors: a gap could hide the moment above the device.
2. The SHACL rule in `shapes.ttl` joins facts, spec and class hierarchy and
   reports one violation per broken limit, with the episodes as focus nodes.
3. `safety.py` adds the margins and a finding for episodes without evidence: an episode in
   which nothing was carried does not pass silently. An object of the spec that the dataset
   does not contain gives a warning, not a pass.

The spec has two sets of limits. Demonstrations have to keep a margin (`cp:minimumClearance`, ...),
because the policy follows them with an error of its own. The runs of a rollout are judged by the limits of the
task's success rule (`cp:rolloutMinimumClearance`, ...); a test compares them with the simulator's.

`compare` reads the same quantities from the rollout log and separates *goal reached* from *goal reached safely*. Which
devices a run has to have kept clear of follows from the objects of its scene. A run without a record for one of them
counts as missing evidence, never as safe.

`tools/repair_dataset.py` turns the findings into the next recording: it traces every rejected
episode to its recording and names a configuration with the same starts, read from the attempt log, and another demonstrator.

Trajectory Safety is not a STAR-Gen axis: STAR-Gen classifies how the test
conditions vary, not how the robot behaves.

## 5. Agreement with the simulator

The monitor of the task (torch, every simulation step) and the verifier (numpy, recorded frames) are written
separately and use different formulas. `tests/test_project_axes.py` compares them on 12,000 random pairs of tilted boxes,
the verifier's distance with points sampled along both outlines, and the footprint with points on a tilted mug.
`tools/check_desk_smoke.py` compares monitor and verifier on the first real recordings.

## 6. Limits of the three axes

- A footprint is one rectangle around the object. That is what the keep-out rule needs, not a general collision check, and
  for a round or L-shaped object it is too strict.
- The verifier sees the recorded frames, one per simulation step. What happened before the first or after the last one is
  not in the dataset. The task's monitor also covers the very first step after the reset.
- "Carried" means: the object moved by more than 5 cm, up or sideways. An object that is pushed that
  far counts as carried too.
- Coverage of a relation is counted in one dimension per requirement. Two
  relations that are both covered can still have an empty combination.
- A cell or a situation says how often something was shown, not how well, and not whether a policy learned from it.
  Whether the numbers were enough is decided by the rollouts.
- `cp:minKinds 2` asks for two kinds of device. That is the smallest number with which "device" can mean more
  than "laptop"; it does not promise that a third kind is recognised.
