"""Scene Relation axis: the value of a relation per episode and run, episodes per cell, and which runs are covered."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ...graph import CP, decimal_literal, index_literal
from ...grid import cell_edge, dec, lattice_index
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate

# Requirement class -> (properties naming its objects, in the order the value function takes them; short name of the value)
OBJECT_PROPERTIES = {
    CP.PairDistanceRequirement: ((CP.firstObject, CP.secondObject), "distance"),
    CP.ObstacleOffsetRequirement: ((CP.carriedObject, CP.goalObject, CP.obstacleObject), "offset"),
}
Point = tuple[float, float]


def pair_distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def obstacle_offset(start: Point, goal: Point, obstacle: Point) -> float | None:
    """Signed distance of ``obstacle`` from the line start -> goal, positive on the left; None when start equals goal."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    return (dx * (obstacle[1] - start[1]) - dy * (obstacle[0] - start[0])) / length


def _along(start: Point, goal: Point, p: Point) -> float:
    """Where ``p`` is beside the way from ``start`` to ``goal``: 0 at the start, 1 at the goal."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    return ((p[0] - start[0]) * dx + (p[1] - start[1]) * dy) / max(dx * dx + dy * dy, 1e-12)


def stands_between(start: Point, goal: Point, obstacle: Point, max_offset: float) -> bool:
    """Whether ``obstacle`` is beside the straight way from ``start`` to ``goal`` and at most ``max_offset`` away from it."""
    offset = obstacle_offset(start, goal, obstacle)
    return offset is not None and 0.0 < _along(start, goal, obstacle) < 1.0 and round(abs(offset), 6) <= max_offset


def distance_to_way(start: Point, goal: Point, p: Point) -> float:
    """Distance of ``p`` from the nearest point of the straight way, its ends included."""
    t = min(1.0, max(0.0, _along(start, goal, p)))
    return round(math.hypot(p[0] - start[0] - t * (goal[0] - start[0]), p[1] - start[1] - t * (goal[1] - start[1])), 6)


@dataclass
class Requirement:
    iri: URIRef
    kind: URIRef
    objects: tuple[str, ...]
    low: float
    high: float
    bins: int
    min_episodes: int
    max_offset: float | None = None
    """Offsets only: an obstacle further away than this, or not beside the way, does not stand on it. Such an episode says
    nothing about how the obstacle is passed, and the requirement does not apply to it. None: it always applies."""

    @property
    def valid(self) -> bool:
        return self.low < self.high and self.bins >= 1

    @property
    def label(self) -> str:
        if self.kind == CP.PairDistanceRequirement:
            return f"distance {self.objects[0]} - {self.objects[1]}"
        return f"offset of {self.objects[2]} from the way {self.objects[0]} -> {self.objects[1]}"

    @property
    def short(self) -> str:
        """Name for file names and cell nodes."""
        return "_".join((OBJECT_PROPERTIES[self.kind][1], *self.objects))

    def value(self, positions: dict[str, Point]) -> float | None:
        """The relation for these object positions; None when an object is missing."""
        points = [positions.get(name) for name in self.objects]
        if any(p is None for p in points):
            return None
        return pair_distance(*points) if self.kind == CP.PairDistanceRequirement else obstacle_offset(*points)

    def applies(self, positions: dict[str, Point]) -> bool:
        points = [positions.get(name) for name in self.objects]
        return self.max_offset is None or any(p is None for p in points) or stands_between(*points, self.max_offset)

    def index(self, value: float) -> int:
        """Cell of a value; below 0 or from ``bins`` up when it is outside the range."""
        return lattice_index(dec(round(value, 6)), dec(self.low), dec(self.high), self.bins)

    def bounds(self, k: int) -> tuple[float, float]:
        low, high = dec(self.low), dec(self.high)
        return float(cell_edge(low, high, self.bins, k)), float(cell_edge(low, high, self.bins, k + 1))

    def cell_iri(self, k: int) -> URIRef:
        return URIRef(f"{self.iri}/cell/{k}")


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for node in graph.objects(axis, CP.hasRequirement):
            for kind, (properties, _) in OBJECT_PROPERTIES.items():
                if (node, RDF.type, kind) not in graph:
                    continue
                names = tuple(str(graph.value(node, p) or "") for p in properties)
                numbers = [graph.value(node, p) for p in (CP.relationMin, CP.relationMax, CP.numBins, CP.minEpisodesPerCell)]
                if None in numbers or not all(names):
                    continue  # reported by the SHACL shapes
                low, high, bins, minimum = numbers
                max_offset = graph.value(node, CP.maximumOffset)
                result.append(
                    Requirement(node, kind, names, float(low), float(high), int(bins), int(minimum), None if max_offset is None else float(max_offset))
                )
    return sorted(result, key=lambda r: (r.label, str(r.iri)))


def start_positions(graph: Graph, owner: URIRef) -> dict[str, Point]:
    """Object name -> initial (x, y) of an episode or run."""
    positions = {}
    for obj in graph.objects(owner, CP.hasTaskObject):
        position = graph.value(obj, CP.hasPosition)
        x, y = graph.value(position, CP.positionX), graph.value(position, CP.positionY)
        if x is not None and y is not None:
            positions[str(graph.value(obj, CP.name))] = (float(x), float(y))
    return positions


def episode_values(graph: Graph, dataset: URIRef, reqs: list[Requirement]) -> dict[URIRef, dict[int, float]]:
    """Requirement -> episode index -> value, for the episodes the requirement applies to."""
    values: dict[URIRef, dict[int, float]] = {r.iri: {} for r in reqs}
    for episode in graph.objects(dataset, CP.hasEpisode):
        positions = start_positions(graph, episode)
        for req in reqs:
            value = req.value(positions) if req.applies(positions) else None
            if value is not None:
                values[req.iri][int(graph.value(episode, CP["index"]))] = value
    return values


def cell_counts(req: Requirement, values: dict[int, float]) -> list[int]:
    """Number of episodes in each cell of the range."""
    counts = Counter(req.index(value) for value in values.values()) if req.valid else Counter()
    return [counts[k] for k in range(req.bins)]


# ---- Dataset check -----------------------------------------------------------


@dataclass
class RelationCoverage:
    label: str
    req: Requirement
    counts: list[int]
    outside: int
    """Episodes whose value lies outside the range."""

    @property
    def cells_covered(self) -> int:
        return sum(n >= self.req.min_episodes for n in self.counts)


@dataclass
class SceneRelationCheck(AxisCheck):
    coverage: list[RelationCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for t in self.coverage:
            r = t.req
            lines.append(f"[{t.label}] {r.low:g}..{r.high:g} m  covered {t.cells_covered}/{r.bins} cells (>= {r.min_episodes} each)")
            lines.append("  episodes per cell: " + "  ".join(f"{r.bounds(k)[0]:g}..{r.bounds(k)[1]:g}: {n}" for k, n in enumerate(t.counts)))
            if t.outside:
                lines.append(f"  {t.outside} episode(s) outside the range")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [t.label, f"{t.req.low:g} .. {t.req.high:g}", str(t.req.bins), f">= {t.req.min_episodes}", " ".join(map(str, t.counts)),
             f"{t.cells_covered}/{t.req.bins}", "met" if t.cells_covered == t.req.bins else "NOT met"]
            for t in self.coverage
        ]
        columns = ["Relation", "Range (m)", "Cells", "Episodes per cell", "Episodes in each cell", "Cells covered", "Status"]
        return [ReportTable("Scene Relation: dataset coverage", columns, rows)] if rows else []


def check_relations(graph: Graph, dataset: URIRef, axis: str) -> SceneRelationCheck:
    result = SceneRelationCheck(axis)
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    values = episode_values(graph, dataset, reqs)
    for req in reqs:
        counts = cell_counts(req, values[req.iri])
        table = RelationCoverage(req.label, req, counts, len(values[req.iri]) - sum(counts))
        result.coverage.append(table)
        for k in range(req.bins):
            low, high = req.bounds(k)
            cell = req.cell_iri(k)
            for p, o in (
                (RDF.type, CP.RelationCell), (CP.ofRequirement, req.iri), (CP["index"], index_literal(k)),
                (CP.cellRelationMin, decimal_literal(low)), (CP.cellRelationMax, decimal_literal(high)),
                (CP.episodeCount, index_literal(counts[k])),
            ):
                result.derived.add((cell, p, o))
            if counts[k] < req.min_episodes:
                result.findings.append(
                    Finding(
                        "Violation",
                        f"{req.label}: [{low:g}, {high:g}] m has {counts[k]} episode(s); needs at least {req.min_episodes}",
                        [str(cell)],
                        axis,
                    )
                )
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class RelationRunCell:
    k: int
    inside: bool
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class RelationComparison:
    label: str
    req: Requirement
    counts: list[int] = field(default_factory=list)
    """Dataset episodes in each cell."""
    cells: dict[int, RelationRunCell] = field(default_factory=dict)
    missing: int = 0
    """Finished runs without a value: an object of the relation is not in the log. They count as not covered."""
    missing_successes: int = 0
    not_applicable: int = 0
    """Finished runs in which the obstacle does not stand on the way; this requirement does not judge them."""

    def total(self, covered: bool) -> tuple[int, int]:
        """(successes, runs) of the covered or uncovered runs; runs without a value are uncovered."""
        group = [c for c in self.cells.values() if c.covered == covered]
        lost = (0, 0) if covered else (self.missing_successes, self.missing)
        return sum(c.successes for c in group) + lost[0], sum(c.runs for c in group) + lost[1]


@dataclass
class SceneRelationComparison(AxisComparison):
    relations: list[RelationComparison] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for r in self.relations:
            (s1, n1), (s0, n0) = r.total(True), r.total(False)
            lines.append(f"[{r.label}] {r.req.low:g}..{r.req.high:g} m, {r.req.bins} cells, >= {r.req.min_episodes} episodes each")
            lines.append(f"  covered: {n1}/{n1 + n0} runs ({pct(n1, n1 + n0)})\n  success: {rate(s1, n1)} covered vs {rate(s0, n0)} not covered")
            for c in sorted(r.cells.values(), key=lambda c: c.k):
                low, high = r.req.bounds(c.k)
                lines.append(f"    {low:g}..{high:g} m: {c.episodes} episode(s), success {rate(c.successes, c.runs)}" + ("" if c.covered else "  (not covered)"))
            if r.missing:
                lines.append(f"  {r.missing} run(s) without a value, counted as not covered: an object of the relation is not in the rollout log")
            if r.not_applicable:
                lines.append(f"  {r.not_applicable} run(s) not judged: {r.req.objects[2]} does not stand on the way")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = []
        for r in self.relations:
            for c in sorted(r.cells.values(), key=lambda c: c.k):
                low, high = r.req.bounds(c.k)
                rows.append([r.label, f"{low:g} .. {high:g}", str(c.episodes), rate(c.successes, c.runs), "seen" if c.covered else "uncovered"])
        return [ReportTable("Scene Relation: rollout runs", ["Relation", "Cell (m)", "Dataset episodes", "Success", "Status"], rows)] if rows else []

    def hint_lines(self) -> list[str]:
        lines = []
        for r in self.relations:
            for c in sorted(r.cells.values(), key=lambda c: (-(c.runs - c.successes), c.k)):
                if not c.covered:
                    low, high = r.req.bounds(c.k)
                    need = f"has {c.episodes}, needs {r.req.min_episodes}" if c.inside else "outside the range of the spec"
                    lines.append(f"  {r.label}: record more episodes in {low:g}..{high:g} m ({need}; {c.runs} run(s), {c.runs - c.successes} failed)")
        return (["Scene relations: where to record more episodes:", *lines, ""]) if lines else []


def compare_relations(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> SceneRelationComparison:
    result = SceneRelationComparison(axis, {})
    reqs = [r for r in requirements(graph, dataset) if r.valid]
    if not reqs:
        result.errors.append("The spec has no valid scene relation requirement; nothing to compare")
        return result
    values = episode_values(graph, dataset, reqs)
    runs = []
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status in ("succeeded", "failed"):
            runs.append((int(graph.value(run, CP["index"])), run, status == "succeeded", start_positions(graph, run)))
    result.run_covered = {index: True for index, *_ in runs}
    for req in reqs:
        relation = RelationComparison(req.label, req, counts=cell_counts(req, values[req.iri]))
        for index, run, succeeded, positions in sorted(runs, key=lambda r: r[0]):
            if not req.applies(positions):
                relation.not_applicable += 1
                continue
            value = req.value(positions)
            placement = URIRef(f"{comparison}/relation/{index}/{req.short}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            facts = [(RDF.type, CP.RelationPlacement), (CP.ofRun, run), (CP.ofRequirement, req.iri)]
            covered = False
            if value is None:
                relation.missing += 1
                relation.missing_successes += succeeded
            else:
                k = req.index(value)
                inside = 0 <= k < req.bins
                episodes = relation.counts[k] if inside else 0
                covered = inside and episodes >= req.min_episodes
                cell = relation.cells.setdefault(k, RelationRunCell(k, inside, episodes, covered))
                cell.runs += 1
                cell.successes += succeeded
                facts += [(CP.relationValue, decimal_literal(value)), (CP.cellI, Literal(k, datatype=XSD.integer))]
                if inside:
                    facts.append((CP.inRelationCell, req.cell_iri(k)))
            facts.append((CP.covered, Literal(covered)))
            for p, o in facts:
                result.derived.add((placement, p, o))
            if not covered:
                result.run_covered[index] = False
        result.relations.append(relation)
        uncovered = [c for c in relation.cells.values() if not c.covered]
        successes, count = relation.total(False)
        if count:
            failed = count - successes
            result.findings.append(
                Finding(
                    "Warning",
                    f"{req.label}: {count} run(s) started where the dataset has too few episodes, or without a value ({failed} failed)",
                    [f"cell {c.k}" for c in sorted(uncovered, key=lambda c: c.k)],
                    axis,
                )
            )
    return result
