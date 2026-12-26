"""Scene Context axis: what stands on the way in each episode and run, episodes per situation, and which runs are covered."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...object_classes import objects_of
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, rate
from ..scene_relation.coverage import Point, distance_to_way, stands_between, start_positions

KINDS = (CP.BlockedWayRequirement, CP.FreeWayRequirement)
NOTHING, UNCLEAR = "nothing", "unclear"


@dataclass
class Requirement:
    iri: URIRef
    carried: str
    goal: str
    min_episodes: int
    known: tuple[str, ...]
    """The typed objects of the spec: the ones that can stand on the way."""
    near: float | None = None
    """Blocked way: an object at most this far from the straight way stands on it."""
    clear: float | None = None
    """Free way: every object is at least this far from the straight way."""
    between_class: str | None = None
    """None: nothing may stand on the way."""
    kinds: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The classes of the objects that belong to ``between_class``, each with the names of its objects."""
    min_kinds: int = 1

    @property
    def label(self) -> str:
        return f"{self.between_class or NOTHING} between {self.carried} and {self.goal}"

    @property
    def short(self) -> str:
        return f"{self.between_class or NOTHING}_between_{self.carried}_{self.goal}"

    @property
    def situations(self) -> tuple[str, ...]:
        """What this requirement counts: each of its objects, or nothing."""
        return tuple(n for names in self.kinds.values() for n in names) if self.between_class else (NOTHING,)

    def on_the_way(self, positions: dict[str, Point]) -> frozenset[str] | None:
        """The known objects that stand on the way, or ``nothing`` when all are clear of it; None when the carried object or the goal has no position."""
        if self.carried not in positions or self.goal not in positions:
            return None
        start, goal = positions[self.carried], positions[self.goal]
        others = {n: positions[n] for n in self.known if n in positions}
        if self.clear is not None:
            return frozenset({NOTHING} if all(distance_to_way(start, goal, p) >= self.clear for p in others.values()) else ())
        return frozenset(n for n, p in others.items() if stands_between(start, goal, p, self.near))


def unknown_object(where: str, name: str) -> str:
    return f"The {where} has '{name}', but the spec does not say what it is; add it to cp:hasTaskObject with its class"


def requirements(graph: Graph, ontology: Graph, dataset: URIRef) -> list[Requirement]:
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for node in graph.objects(axis, CP.hasRequirement):
            kind = next((k for k in KINDS if (node, RDF.type, k) in graph), None)
            values = [graph.value(node, p) for p in (CP.carriedObject, CP.goalObject, CP.minEpisodes)]
            cls, min_kinds, near, clear = (graph.value(node, p) for p in (CP.betweenClass, CP.minKinds, CP.maximumOffset, CP.minimumOffset))
            blocked = kind == CP.BlockedWayRequirement
            if kind is None or None in values or None in ((cls, min_kinds, near) if blocked else (clear,)):
                continue  # reported by the SHACL shapes
            typed = {str(graph.value(o, CP.name)): o for o in graph.objects(node, CP.hasTaskObject)}
            known = tuple(sorted(set(typed) - {str(values[0]), str(values[1])}))
            requirement = Requirement(node, str(values[0]), str(values[1]), int(values[2]), known)
            if blocked:
                requirement.near, requirement.between_class, requirement.min_kinds = float(near), str(cls).split("#")[-1], int(min_kinds)
                for name in objects_of(graph, ontology, node, cls):
                    if name in known:
                        own = " ".join(sorted(str(t).split("#")[-1] for t in graph.objects(typed[name], RDF.type) if t != CP.TaskObject))
                        requirement.kinds[own] = (*requirement.kinds.get(own, ()), name)
            else:
                requirement.clear = float(clear)
            result.append(requirement)
    return sorted(result, key=lambda r: (r.between_class is None, r.label, str(r.iri)))


def situation(reqs: list[Requirement], positions: dict[str, Point]) -> frozenset[str] | None:
    """What stands on the way according to all requirements together; ``unclear`` when an object is neither on it nor clear of it."""
    found = [f for f in (req.on_the_way(positions) for req in reqs) if f is not None]
    if not found:
        return None
    names = frozenset().union(*found)
    objects = names - {NOTHING}
    if objects or names:
        return objects or names
    return frozenset({UNCLEAR if any(req.clear is not None for req in reqs) else NOTHING})


def episode_situations(graph: Graph, dataset: URIRef, reqs: list[Requirement]) -> Counter:
    """Object name, ``nothing`` or ``unclear`` -> number of episodes with it on the way."""
    counts: Counter = Counter()
    for episode in graph.objects(dataset, CP.hasEpisode):
        counts.update(situation(reqs, start_positions(graph, episode)) or ())
    return counts


# ---- Dataset check -----------------------------------------------------------


@dataclass
class ContextCoverage:
    label: str
    req: Requirement
    counts: dict[str, int]
    """Episodes of each situation the requirement counts."""

    @property
    def shown(self) -> int:
        """Number of kinds of objects with enough episodes; for a free way 1 or 0."""
        groups = self.req.kinds.values() if self.req.between_class else [(NOTHING,)]
        return sum(sum(self.counts[name] for name in names) >= self.req.min_episodes for names in groups)

    @property
    def needed(self) -> int:
        return self.req.min_kinds

    @property
    def met(self) -> bool:
        return self.shown >= self.needed


@dataclass
class SceneContextCheck(AxisCheck):
    coverage: list[ContextCoverage] = field(default_factory=list)
    unclear: int = 0
    """Episodes in which an object is neither on the way nor clear of it. They count for no requirement."""

    def lines(self) -> list[str]:
        lines = []
        for t in self.coverage:
            objects = f" for at least {t.needed} different kind(s) of object" if t.req.between_class else ""
            lines.append(f"[{t.label}] at least {t.req.min_episodes} episodes{objects}: {'met' if t.met else 'NOT met'}")
            lines.append("  " + "  ".join(f"{name}: {n}" for name, n in t.counts.items()))
            lines.append("")
        if self.unclear:
            lines += [f"{self.unclear} episode(s) with an object that is neither on the way nor clear of it: they count for no requirement", ""]
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [t.label, " ".join(f"{name} {n}" for name, n in t.counts.items()), f">= {t.req.min_episodes}", f"{t.shown}/{t.needed}", "met" if t.met else "NOT met"]
            for t in self.coverage
        ]
        columns = ["Situation", "Episodes", "Needed each", "Kinds shown", "Status"]
        return [ReportTable("Scene Context: situations in the dataset", columns, rows)] if rows else []


def check_context(graph: Graph, ontology: Graph, dataset: URIRef, axis: str) -> SceneContextCheck:
    result, reqs = SceneContextCheck(axis), requirements(graph, ontology, dataset)
    for req in reqs:
        group = [r for r in reqs if (r.carried, r.goal) == (req.carried, req.goal)]
        counted = episode_situations(graph, dataset, group)
        result.unclear = max(result.unclear, counted[UNCLEAR])
        coverage = ContextCoverage(req.label, req, {name: counted[name] for name in req.situations})
        result.coverage.append(coverage)
        for name, n in coverage.counts.items():
            node = URIRef(f"{req.iri}/way/{quote(name, safe='')}")
            facts = [(RDF.type, CP.WayCount), (CP.ofRequirement, req.iri), (CP.episodeCount, index_literal(n))]
            if req.between_class:
                facts.append((CP.betweenObject, Literal(name)))
            for p, o in facts:
                result.derived.add((node, p, o))
        if not coverage.met:
            seen = ", ".join(f"{name} {n}" for name, n in coverage.counts.items())
            what = f"{req.min_kinds} different kind(s) of object in at least {req.min_episodes} episodes each" if req.between_class else f"at least {req.min_episodes} episodes"
            result.findings.append(Finding("Violation", f"{req.label}: needs {what}; has {seen}", [str(req.iri)], axis))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class Situation:
    """The runs with the same thing on the way."""

    name: str
    episodes: int
    needed: int | None
    """None: no requirement of the spec is about this situation."""
    runs: int = 0
    successes: int = 0

    @property
    def covered(self) -> bool:
        return self.needed is not None and self.episodes >= self.needed


@dataclass
class SceneContextComparison(AxisComparison):
    situations: list[Situation] = field(default_factory=list)
    unplaced: int = 0
    """Finished runs whose log lacks the carried object or the goal."""

    def lines(self) -> list[str]:
        lines = ["[what stands on the way]"]
        for s in self.situations:
            status = "" if s.covered else "  (not covered)"
            lines.append(f"  {s.name}: {s.episodes} episode(s) in the dataset, success {rate(s.successes, s.runs)}{status}")
        if self.unplaced:
            lines.append(f"  {self.unplaced} run(s) without the positions of the carried object and the goal")
        return [*lines, ""]

    def tables(self) -> list[ReportTable]:
        rows = [[s.name, str(s.episodes), rate(s.successes, s.runs), "seen" if s.covered else "uncovered"] for s in self.situations]
        return [ReportTable("Scene Context: rollout runs", ["On the way", "Dataset episodes", "Success", "Status"], rows)] if rows else []

    def hint_lines(self) -> list[str]:
        lines = [
            f"  record episodes with {s.name} on the way (has {s.episodes}{'' if s.needed is None else f', needs {s.needed}'}; {s.runs} run(s), {s.runs - s.successes} failed)"
            for s in sorted(self.situations, key=lambda s: s.successes - s.runs)
            if not s.covered
        ]
        return (["Scene context: situations to record:", *lines, ""]) if lines else []


def compare_context(graph: Graph, ontology: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> SceneContextComparison:
    result = SceneContextComparison(axis, {})
    reqs = requirements(graph, ontology, dataset)
    if not reqs:
        result.errors.append("The spec has no valid way requirement; nothing to compare")
        return result
    pairs = sorted({(r.carried, r.goal) for r in reqs})
    if len(pairs) > 1:
        result.errors.append(f"The spec describes {len(pairs)} different ways; compare one at a time")
        return result
    runs = [(run, start_positions(graph, run)) for run in graph.objects(rollout, CP.hasRun) if str(graph.value(run, CP.status)) in ("succeeded", "failed")]
    unknown = sorted({name for _, positions in runs for name in positions} - {*pairs[0], *(n for r in reqs for n in r.known)})
    if unknown:
        result.errors += [unknown_object("rollout", name) for name in unknown]
        return result
    counts = episode_situations(graph, dataset, reqs)
    situations: dict[str, Situation] = {}
    uncovered = 0
    for run, positions in runs:
        index, names = int(graph.value(run, CP["index"])), situation(reqs, positions)
        placement = URIRef(f"{comparison}/way/{index}")
        covered = names is not None
        result.unplaced += names is None
        for name in names or ():
            needed = min((r.min_episodes for r in reqs if name in r.situations), default=None)
            s = situations.setdefault(name, Situation(name, counts[name], needed))
            s.runs += 1
            s.successes += str(graph.value(run, CP.status)) == "succeeded"
            covered = covered and s.covered
        uncovered += not covered
        result.run_covered[index] = covered
        facts = [(RDF.type, CP.WayPlacement), (CP.ofRun, run), (CP.covered, Literal(covered))]
        facts += [(CP.betweenObject, Literal(n)) for n in sorted(set(names or ()) - {NOTHING, UNCLEAR})]
        result.derived.add((comparison, CP.hasPlacement, placement))
        for p, o in facts:
            result.derived.add((placement, p, o))
    result.situations = sorted(situations.values(), key=lambda s: s.name)
    if uncovered:
        what = ", ".join(s.name for s in result.situations if not s.covered) or "unknown"
        result.findings.append(Finding("Warning", f"{uncovered} run(s) in a situation that the dataset does not show often enough: {what}", [], axis))
    return result
