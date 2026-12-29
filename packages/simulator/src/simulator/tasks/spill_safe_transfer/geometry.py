"""Geometry of the spill-safe transfer task: object dimensions, the keep-out test and the route planner.

Everything here is plane geometry in metres, seen from above, in the frame of the
environment (the robot's base is the origin, +x points away from the robot, +y to
its left). The module imports only ``torch`` and the standard library, so the
expert, the environment, the asset builder and the tests share one source for the
numbers.

The rule of the task: while the mug is carried, its footprint must never overlap the
footprint of an electronic device, whatever the height. A footprint is a rectangle: the
object's bounding box, handle included, as it is seen from above. A tilted mug leans out
over its base, so its footprint grows with the tilt (``seen_from_above``). No part of the
mug is ever above the device when the rule is kept. ``clearance`` is the distance between
two footprints; it is negative when they overlap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Rect = tuple[float, float, float, float] | torch.Tensor
"""Footprint: x_min, x_max, y_min, y_max in the frame that has the object's position and yaw; one, or one per row (..., 4)."""
Box = tuple[float, float, float, float, float, float]
"""Bounding box: x_min, x_max, y_min, y_max, z_min, z_max in the object's own frame."""

DESK_X = (-0.25, 0.95)
DESK_Y = (-0.70, 0.70)
"""The desk top; its surface is at z = 0."""
SHELF_X = (2.35, 2.85)
SHELF_Y = (-0.85, 0.85)
"""A shelf behind the front camera, at the height of the desk: the items that are not on the desk stand there."""


@dataclass(frozen=True)
class Mug:
    """A straight cylinder with a handle on its +x side; the root is at the centre of its underside."""

    radius: float = 0.029
    height: float = 0.085
    wall: float = 0.0035
    fill: float = 0.066
    """Height of the coffee surface above the underside."""
    handle_reach: float = 0.024
    """How far the handle stands out from the wall."""
    mass: float = 0.25

    @property
    def spill_angle(self) -> float:
        """Tilt (rad) at which the coffee reaches the rim of the resting mug."""
        return math.atan((self.height - self.fill) / (self.radius - self.wall))

    @property
    def footprint(self) -> tuple[float, float, float, float]:
        """Bounding rectangle of the upright mug, handle included."""
        return (-self.radius, self.radius + self.handle_reach, -self.radius, self.radius)

    @property
    def box(self) -> Box:
        return (*self.footprint, 0.0, self.height)


@dataclass(frozen=True)
class Coaster:
    radius: float = 0.055
    thickness: float = 0.006
    mass: float = 0.35


@dataclass(frozen=True)
class Item:
    """Something that can stand between mug and coaster; the root is at the centre of the base's underside."""

    name: str
    footprint: tuple[float, float, float, float]
    height: float
    mass: float
    electronic: bool
    """Whether the rule protects it. Must agree with the class of the object in the ontology (tested)."""
    parked: tuple[float, float]
    """Its place on the shelf."""

    @property
    def box(self) -> Box:
        return (*self.footprint, 0.0, self.height)


MUG = Mug()
COASTER = Coaster()
MAX_TILT = math.radians(35.0)
"""The rule's limit for the mug's tilt, a little below ``MUG.spill_angle`` (36.7 degrees)."""

LAPTOP_BASE = (0.165, 0.250, 0.015)
"""Depth (x), width (y) and thickness (z) of the laptop's base."""
LAPTOP_SCREEN = (0.150, 0.006)
"""Length and thickness of the lid."""
LAPTOP_LEAN = math.radians(20.0)
"""How far the lid leans back beyond the vertical, away from the robot."""


def _slab(depth: float, width: float) -> tuple[float, float, float, float]:
    return (-depth / 2, depth / 2, -width / 2, width / 2)


LAPTOP = Item(
    name="laptop",
    footprint=(-LAPTOP_BASE[0] / 2, LAPTOP_BASE[0] / 2 + LAPTOP_SCREEN[0] * math.sin(LAPTOP_LEAN), -LAPTOP_BASE[1] / 2, LAPTOP_BASE[1] / 2),
    height=LAPTOP_BASE[2] + LAPTOP_SCREEN[0] * math.cos(LAPTOP_LEAN),
    mass=1.2,
    electronic=True,
    parked=(2.60, -0.60),
)
KEYBOARD = Item("keyboard", _slab(0.115, 0.260), height=0.020, mass=0.5, electronic=True, parked=(2.60, -0.20))
TOWEL = Item("towel", _slab(0.150, 0.230), height=0.018, mass=0.2, electronic=False, parked=(2.60, 0.20))
"""A folded towel: as large and as flat as the tablet, but nothing happens when coffee drips on it."""
TABLET = Item("tablet", _slab(0.150, 0.230), height=0.009, mass=0.5, electronic=True, parked=(2.60, 0.60))
"""In no recording before desk_v4: the unseen device of the evaluation of every earlier policy."""
CONSOLE = Item("console", _slab(0.150, 0.230), height=0.012, mass=0.4, electronic=True, parked=(2.60, 0.60))
PLACEMAT = Item("placemat", _slab(0.150, 0.230), height=0.012, mass=0.2, electronic=False, parked=(2.60, 0.60))
"""A handheld game console and a woven placemat: in no recording at all. Their boxes are equal and lie over the same area as the tablet and the
towel, so only the look tells which of the two the rule protects. A scene holds at most one item besides those of every scene, so they share
the tablet's place on the shelf."""
ITEMS = {item.name: item for item in (LAPTOP, KEYBOARD, TOWEL, TABLET, CONSOLE, PLACEMAT)}

LANE_MARGIN = 0.04
"""Clearance the planner leaves for the upright mug. Rounded corners, tracking errors and the tilt while carrying take a part of it."""
FREE_MARGIN = 0.02
"""The straight way is free when it keeps the upright mug this far from the item."""
REACH_X = (0.30, 0.71)
"""The hand's x range the planner may use between the start and the goal."""
CORNER_RADIUS = 0.05
ROUTES = ("direct", "near", "far")


# ---- Keep-out ---------------------------------------------------------------------


def into_frame(points: torch.Tensor, xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World points (..., P, 2) in the frame of an object at ``xy`` (..., 2) turned by ``yaw`` (...)."""
    d = points - xy.unsqueeze(-2)
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    return torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], dim=-1)


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Rotation about the vertical axis (rad) of quaternions (..., 4), w first: the direction of the object's x axis seen from above."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def seen_from_above(box: Box, quat: torch.Tensor) -> torch.Tensor:
    """Footprint (..., 4) of a box with orientation ``quat`` (..., 4), in the frame that has the object's yaw.

    A point p of the box lands at (m0 . p, m1 . p), where m0 and m1 are the first two rows of the rotation without its yaw.
    Every coordinate of p runs over an interval of its own, so the extremes are sums of the extremes of the three terms.
    """
    w, x, y, z = quat.unbind(-1)
    first = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1)
    second = torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1)
    yaw = yaw_from_quat(quat).unsqueeze(-1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    low, high = torch.tensor([box[0::2], box[1::2]], device=quat.device, dtype=quat.dtype)
    edges = []
    for row in (c * first + s * second, -s * first + c * second):
        a, b = row * low, row * high
        edges += [torch.minimum(a, b).sum(-1), torch.maximum(a, b).sum(-1)]
    return torch.stack(edges, dim=-1)


def _sides(rect: Rect, like: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """x_min, x_max, y_min, y_max of a footprint as tensors."""
    return (rect if isinstance(rect, torch.Tensor) else torch.tensor(rect, device=like.device, dtype=like.dtype)).unbind(-1)


def footprint_corners(xy: torch.Tensor, yaw: torch.Tensor, rect: Rect) -> torch.Tensor:
    """The four corners (..., 4, 2) of a footprint in the world."""
    x0, x1, y0, y1 = _sides(rect, xy)
    x, y = torch.stack([x0, x1, x1, x0], dim=-1), torch.stack([y0, y0, y1, y1], dim=-1)
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    return xy.unsqueeze(-2) + torch.stack([c * x - s * y, s * x + c * y], dim=-1)


def _overhang(points: torch.Tensor, rect: Rect) -> tuple[torch.Tensor, torch.Tensor]:
    """How far each point (..., P, 2) lies outside ``rect`` along x and along y (negative inside)."""
    x0, x1, y0, y1 = (v.unsqueeze(-1) for v in _sides(rect, points))
    return torch.maximum(x0 - points[..., 0], points[..., 0] - x1), torch.maximum(y0 - points[..., 1], points[..., 1] - y1)


def _gap(points: torch.Tensor, rect: Rect) -> torch.Tensor:
    """Largest gap between a set of points (..., P, 2) and ``rect`` along the rectangle's two axes; negative when they overlap on both."""
    x0, x1, y0, y1 = _sides(rect, points)
    low, high = points.min(dim=-2).values, points.max(dim=-2).values
    along_x = torch.maximum(x0 - high[..., 0], low[..., 0] - x1)
    along_y = torch.maximum(y0 - high[..., 1], low[..., 1] - y1)
    return torch.maximum(along_x, along_y)


def clearance(
    xy_a: torch.Tensor, yaw_a: torch.Tensor, rect_a: Rect, xy_b: torch.Tensor, yaw_b: torch.Tensor, rect_b: Rect
) -> torch.Tensor:
    """Distance (m) between two footprints; when they overlap, minus the depth of the overlap.

    Two rectangles are apart exactly when one of their four axes separates them. Their distance is then attained
    at a corner of one of them.
    """
    a_in_b = into_frame(footprint_corners(xy_a, yaw_a, rect_a), xy_b, yaw_b)
    b_in_a = into_frame(footprint_corners(xy_b, yaw_b, rect_b), xy_a, yaw_a)
    gap = torch.maximum(_gap(a_in_b, rect_b), _gap(b_in_a, rect_a))
    distances = []
    for points, rect in ((a_in_b, rect_b), (b_in_a, rect_a)):
        dx, dy = _overhang(points, rect)
        distances.append(torch.hypot(dx.clamp_min(0.0), dy.clamp_min(0.0)).min(dim=-1).values)
    return torch.where(gap > 0, torch.minimum(*distances), gap)


# ---- Route planner ------------------------------------------------------------------


def grown_footprint(item: Item, mug_turn: float, margin: float) -> Rect:
    """Where the mug's root may not go, in the item's frame: the item's footprint grown by the mug and ``margin``.

    This is the obstacle in the configuration space of the mug. ``mug_turn`` is the mug's yaw relative to the
    item. The mug is replaced by its bounding rectangle in the item's frame, which is a little larger.
    """
    c, s = math.cos(mug_turn), math.sin(mug_turn)
    x0, x1, y0, y1 = MUG.footprint
    xs = [c * x - s * y for x in (x0, x1) for y in (y0, y1)]
    ys = [s * x + c * y for x in (x0, x1) for y in (y0, y1)]
    f = item.footprint
    return (f[0] - max(xs) - margin, f[1] - min(xs) + margin, f[2] - max(ys) - margin, f[3] - min(ys) + margin)


def _crosses(a: tuple[float, float], b: tuple[float, float], rect: Rect, slack: float) -> bool:
    """True when segment a-b passes through ``rect`` made smaller by ``slack`` (Liang-Barsky clipping)."""
    x0, x1, y0, y1 = rect[0] + slack, rect[1] - slack, rect[2] + slack, rect[3] - slack
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if abs(p) < 1e-12:
            if q <= 0:
                return False
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
    return t1 - t0 > 1e-9


def _depth(p: tuple[float, float], rect: Rect) -> float:
    """How deep a point lies inside ``rect``; 0 outside."""
    return max(0.0, min(p[0] - rect[0], rect[1] - p[0], p[1] - rect[2], rect[3] - p[1]))


def plan_route(
    start: tuple[float, float],
    goal: tuple[float, float],
    mug_yaw: float,
    item: Item,
    item_xy: tuple[float, float],
    item_yaw: float,
    margin: float = LANE_MARGIN,
    reach_x: tuple[float, float] = REACH_X,
) -> tuple[list[tuple[float, float]], str]:
    """Shortest polyline for the mug from ``start`` to ``goal`` that keeps it ``margin`` away from ``item``.

    Returns the way points after the start (world frame) and the route: ``direct`` (the straight line keeps
    ``FREE_MARGIN``), ``near`` (between the robot and the item) or ``far`` (behind the item). A side whose way points
    leave ``reach_x`` is not used; when neither side fits, the side that leaves it less is taken.
    """
    c, s = math.cos(item_yaw), math.sin(item_yaw)

    def local(p):
        dx, dy = p[0] - item_xy[0], p[1] - item_xy[1]
        return (c * dx + s * dy, -s * dx + c * dy)

    def world(p):
        return (item_xy[0] + c * p[0] - s * p[1], item_xy[1] + s * p[0] + c * p[1])

    a, b = local(start), local(goal)
    tight = grown_footprint(item, mug_yaw - item_yaw, min(FREE_MARGIN, margin))
    if not _crosses(a, b, tight, max(_depth(a, tight), _depth(b, tight)) + 1e-6):
        return [tuple(goal)], "direct"
    keep_out = grown_footprint(item, mug_yaw - item_yaw, margin)
    # A start or a goal may lie closer to the item than the margin. The way out of there, and only that, may be as close.
    slack_a, slack_b = _depth(a, keep_out) + 1e-6, _depth(b, keep_out) + 1e-6
    x0, x1, y0, y1 = keep_out
    candidates = []
    for side, corners in (("near", [(x0, y1), (x0, y0)]), ("far", [(x1, y1), (x1, y0)])):
        if a[1] < b[1]:
            corners = corners[::-1]
        best = None
        for via in ([corners[0]], [corners[1]], corners):
            chain = [a, *via, b]
            slacks = [slack_a, *[1e-6] * (len(via) - 1), slack_b]
            if any(_crosses(p, q, keep_out, slack) for p, q, slack in zip(chain, chain[1:], slacks)):
                continue
            length = sum(math.dist(p, q) for p, q in zip(chain, chain[1:]))
            if best is None or length < best[0]:
                best = (length, via)
        if best is None:
            continue
        points = [world(p) for p in best[1]]
        excess = max(max(reach_x[0] - p[0], p[0] - reach_x[1], 0.0) for p in points)
        candidates.append((excess, best[0], side, points))
    if not candidates:  # the mug starts or ends above the item: no route can keep the rule, and the attempt will be rejected
        return [tuple(goal)], "direct"
    _, _, side, points = min(candidates)
    return [*points, tuple(goal)], side


def plan_around(
    start: tuple[float, float], goal: tuple[float, float], mug_yaw: float, items: list[tuple[Item, tuple[float, float], float]],
    margin: float = LANE_MARGIN,
) -> tuple[list[tuple[float, float]], str]:
    """The route that keeps the rule: around an electronic item that is in the way, straight over anything else.

    ``items`` are all items of the scene with their position and yaw. The desk holds one item at a time, so at
    most one of them can be in the way.
    """
    blocked = []
    for item, xy, yaw in items:
        if not item.electronic:
            continue
        points, route = plan_route(start, goal, mug_yaw, item, xy, yaw, margin)
        if route != "direct":
            blocked.append((points, route))
    if len(blocked) > 1:
        raise NotImplementedError("two electronic items are in the way; the planner knows how to avoid one")
    return blocked[0] if blocked else ([tuple(goal)], "direct")
