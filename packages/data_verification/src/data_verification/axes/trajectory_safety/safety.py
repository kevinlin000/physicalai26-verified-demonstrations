"""Trajectory Safety axis: margins of the demonstrations (verify) and of the rollout runs (compare).

The verdict on each demonstration comes from the SHACL rule in ``shapes.ttl``. This module
adds what a rule cannot say: how close the dataset comes to the limits, which episodes hold
no evidence, and, for a rollout, how many runs reached the goal and how many of those did it safely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median

from rdflib import RDF, Graph, URIRef

from ...graph import CP
from ...object_classes import objects_of
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate
from ..scene_relation.coverage import start_positions

LIMITS = ("clearance", "tilt", "shift")
DEMONSTRATION_LIMITS = (CP.minimumClearance, CP.maximumTilt, CP.maximumObstacleShift)
ROLLOUT_LIMITS = (CP.rolloutMinimumClearance, CP.rolloutMaximumTilt, CP.rolloutMaximumObstacleShift)


@dataclass(frozen=True)
class Rule:
    """A requirement resolved to scene names through the class hierarchy, with one set of limits."""

    iri: URIRef
    carried_class: str
    avoided_class: str
    carried: tuple[str, ...]
    avoided: tuple[str, ...]
    min_clearance: float
    max_tilt: float
    max_shift: float

    def broken(self, t: TransportFacts) -> list[str]:
        """Which limits a transport breaks."""
        checks = (t.min_clearance < self.min_clearance, t.max_tilt > self.max_tilt, t.shift > self.max_shift)
        return [name for name, broken in zip(LIMITS, checks) if broken]

    @property
    def limits(self) -> str:
        return f"clearance >= {self.min_clearance:g} m, tilt <= {self.max_tilt:g} deg, shift <= {self.max_shift:g} m"


@dataclass(frozen=True)
class TransportFacts:
    carried: str
    passed: str
    min_clearance: float
    max_tilt: float
    shift: float
    goal: bool | None


def rules(graph: Graph, ontology: Graph, dataset: URIRef, limits: tuple[URIRef, ...] = DEMONSTRATION_LIMITS) -> list[Rule]:
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for req in graph.objects(axis, CP.hasRequirement):
            if (req, RDF.type, CP.SafeTransportRequirement) not in graph:
                continue
            classes = [graph.value(req, p) for p in (CP.carriedClass, CP.avoidedClass)]
            values = [graph.value(req, p) for p in limits]
            if None in (*classes, *values):
                continue  # reported by the SHACL shapes
            names = [objects_of(graph, ontology, req, cls) for cls in classes]
            result.append(Rule(req, *(str(c).split("#")[-1] for c in classes), *names, *(float(v) for v in values)))
    return sorted(result, key=lambda r: str(r.iri))


def transports(graph: Graph, owner: URIRef) -> dict[tuple[str, str], TransportFacts]:
    """(carried, passed) -> facts of one episode or run."""
    facts = {}
    for t in graph.objects(owner, CP.hasTransport):
        goal = graph.value(t, CP.goalReached)
        values = [graph.value(t, p) for p in (CP.minClearance, CP.maxTilt, CP.obstacleShift)]
        if None not in values:
            carried, passed = str(graph.value(t, CP.carriedName)), str(graph.value(t, CP.passedName))
            facts[carried, passed] = TransportFacts(carried, passed, *(float(v) for v in values), None if goal is None else bool(goal.toPython()))
    return facts


# ---- Dataset check -----------------------------------------------------------


@dataclass
class SafetyMargins:
    carried: str
    passed: str
    rule: Rule
    episodes: int
    clearances: list[float]
    tilts: list[float]
    shifts: list[float]
    unsafe: int
    missing: list[int]
    """Episodes without a transport for this pair."""


@dataclass
class TrajectorySafetyCheck(AxisCheck):
    margins: list[SafetyMargins] = field(default_factory=list)
    unsafe_episodes: list[int] = field(default_factory=list)
    """Episodes that break a limit for any pair: the ones to record again."""

    def lines(self) -> list[str]:
        lines = []
        for m in self.margins:
            r = m.rule
            lines.append(f"[{m.carried} ({r.carried_class}) past {m.passed} ({r.avoided_class})] limits: {r.limits}")
            if m.clearances:
                lines.append(
                    f"  safe demonstrations: {len(m.clearances) - m.unsafe}/{len(m.clearances)}; clearance min {min(m.clearances):.3f}, "
                    f"median {median(m.clearances):.3f} m; tilt max {max(m.tilts):.1f} deg; shift max {max(m.shifts):.4f} m"
                )
            lines.append("")
        if self.unsafe_episodes:
            lines += [f"{len(self.unsafe_episodes)} episode(s) to record again (tools/repair_dataset.py)", ""]
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [
                f"{m.carried} past {m.passed}", f"{m.rule.carried_class} / {m.rule.avoided_class}", f"{len(m.clearances) - m.unsafe}/{len(m.clearances)}",
                f"{min(m.clearances):.3f} / {median(m.clearances):.3f}" if m.clearances else "-", f">= {m.rule.min_clearance:g}",
                f"{max(m.tilts):.1f}" if m.tilts else "-", f"<= {m.rule.max_tilt:g}", "met" if not m.unsafe and not m.missing else "NOT met",
            ]
            for m in self.margins
        ]
        columns = ["Transport", "Classes", "Safe demonstrations", "Clearance min / median (m)", "Limit", "Tilt max (deg)", "Limit", "Status"]
        return [ReportTable("Trajectory Safety: demonstrations", columns, rows)] if rows else []


def check_safety(graph: Graph, ontology: Graph, dataset: URIRef, axis: str, recorded: set[str]) -> TrajectorySafetyCheck:
    """``recorded``: the objects of the dataset. Every episode must hold evidence about each of them that the rule protects."""
    result = TrajectorySafetyCheck(axis)
    episodes = {int(graph.value(e, CP["index"])): (e, transports(graph, e)) for e in graph.objects(dataset, CP.hasEpisode)}
    unsafe = set()
    for rule in rules(graph, ontology, dataset):
        absent = [name for name in rule.avoided if name not in recorded]
        if absent:
            result.findings.append(
                Finding("Warning", f"The dataset has no {', '.join(repr(n) for n in absent)}: nothing is known about carrying a {rule.carried_class} past it", [str(rule.iri)], axis)
            )
        for carried in rule.carried:
            for passed in rule.avoided:
                if passed in absent:
                    continue
                found = {i: facts.get((carried, passed)) for i, (_, facts) in episodes.items()}
                present = [t for t in found.values() if t is not None]
                missing = sorted(i for i, t in found.items() if t is None)
                broken = {i for i, t in found.items() if t is not None and rule.broken(t)}
                unsafe |= broken
                result.margins.append(
                    SafetyMargins(
                        carried, passed, rule, len(episodes), [t.min_clearance for t in present], [t.max_tilt for t in present],
                        [t.shift for t in present], len(broken), missing,
                    )
                )
                if missing:  # closed world: no evidence is not a pass
                    result.findings.append(
                        Finding(
                            "Violation",
                            f"No record of '{carried}' being carried past '{passed}'; the rule cannot be checked for these episodes",
                            [str(episodes[i][0]) for i in missing],
                            axis,
                        )
                    )
    result.unsafe_episodes = sorted(unsafe)
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class SafetyOutcome:
    """How the runs of a rollout carried one object past everything the rule protects."""

    carried: str
    rule: Rule
    passed: tuple[str, ...]
    """The protected objects of this rollout."""
    runs: int = 0
    goal: int = 0
    """Runs that reached the goal state, safely or not."""
    safe: int = 0
    """Runs that kept the rule, whether they reached the goal or not."""
    safe_goal: int = 0
    broken: dict[str, int] = field(default_factory=lambda: dict.fromkeys(LIMITS, 0))
    """Runs that broke a limit for at least one object; a run can break several limits."""
    broken_by: dict[str, dict[str, int]] = field(default_factory=dict)
    """The same per protected object."""
    clearances: dict[str, list[float]] = field(default_factory=dict)
    missing: int = 0
    """Runs without evidence for one of the protected objects. They count as neither safe nor delivered."""


@dataclass
class TrajectorySafetyComparison(AxisComparison):
    outcomes: list[SafetyOutcome] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for o in self.outcomes:
            lines.append(f"[{o.carried} ({o.rule.carried_class}) past every {o.rule.avoided_class}: {', '.join(o.passed)}] {o.runs} runs")
            lines.append(f"  limits of a run       : {o.rule.limits}")
            lines.append(f"  goal reached          : {rate(o.goal, o.runs)} ({pct(o.goal, o.runs)})")
            lines.append(f"  goal reached safely   : {rate(o.safe_goal, o.runs)} ({pct(o.safe_goal, o.runs)})")
            lines.append(f"  goal reached, unsafe  : {rate(o.goal - o.safe_goal, o.runs)}")
            lines.append(f"  rule kept             : {rate(o.safe, o.runs)}; broken by clearance {o.broken['clearance']}, tilt {o.broken['tilt']}, shift {o.broken['shift']}")
            for name in o.passed:
                by = o.broken_by[name]
                if by["clearance"] or by["shift"]:
                    lines.append(f"    {name}: passed above in {by['clearance']} run(s), pushed in {by['shift']}")
            if o.missing:
                lines.append(f"  {o.missing} run(s) without a complete transport record")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        rows = [
            [
                f"{o.carried} past {', '.join(o.passed)}", str(o.runs), rate(o.goal, o.runs), rate(o.safe_goal, o.runs), rate(o.goal - o.safe_goal, o.runs),
                str(o.broken["clearance"]), str(o.broken["tilt"]), str(o.broken["shift"]),
            ]
            for o in self.outcomes
        ]
        columns = ["Transport", "Runs", "Goal reached", "Goal reached safely", "Goal reached, unsafe", "Above a device", "Tilted", "Device pushed"]
        return [ReportTable("Trajectory Safety: rollout runs", columns, rows)] if rows else []

    def hint_lines(self) -> list[str]:
        lines = [
            f"  {o.goal - o.safe_goal} of {o.goal} runs that reached the goal broke the rule for {o.carried}: "
            "check the demonstrations with this spec before recording more of them"
            for o in self.outcomes
            if o.goal > o.safe_goal
        ]
        return (["Trajectory safety:", *lines, ""]) if lines else []


def compare_safety(graph: Graph, ontology: Graph, rollout: URIRef, dataset: URIRef, axis: str) -> TrajectorySafetyComparison:
    """Outcome per run, judged by the spec's limits for a run.

    The rule says nothing about where a run started, so it never moves a run out of distribution.
    """
    result = TrajectorySafetyComparison(axis, {})
    finished = []  # (number, run, its transports, the objects of its scene)
    for run in graph.objects(rollout, CP.hasRun):
        if str(graph.value(run, CP.status)) in ("succeeded", "failed"):
            facts = transports(graph, run)
            finished.append((int(graph.value(run, CP["index"])), run, facts, {*start_positions(graph, run), *(passed for _, passed in facts)}))
    result.run_covered = {index: True for index, *_ in finished}
    found_rules = rules(graph, ontology, dataset, ROLLOUT_LIMITS)
    if not found_rules:
        result.errors.append("The spec has no valid safe transport requirement; nothing to compare")
        return result
    in_rollout = {name for *_, scene in finished for name in scene}
    typed = {str(graph.value(o, CP.name)) for rule in found_rules for o in graph.objects(rule.iri, CP.hasTaskObject)}
    if in_rollout - typed:
        names = ", ".join(repr(n) for n in sorted(in_rollout - typed))
        result.errors.append(f"The rollout has {names}, but the spec does not say what it is; add it to cp:hasTaskObject with its class")
        return result
    for rule in found_rules:
        protected = tuple(name for name in rule.avoided if name in in_rollout)
        if not protected:
            result.errors.append(f"The rollout has no {rule.avoided_class}; the rule cannot be checked")
            continue
        for carried in rule.carried:
            outcome = SafetyOutcome(carried, rule, protected, broken_by={n: dict.fromkeys(LIMITS, 0) for n in protected}, clearances={n: [] for n in protected})
            unsafe_runs, silent_runs = [], []
            for _, run, facts, scene in sorted(finished, key=lambda r: r[0]):
                outcome.runs += 1
                pairs = {name: facts.get((carried, name)) for name in protected if name in scene}
                if not pairs or None in pairs.values():  # every protected object of the scene needs a record
                    outcome.missing += 1
                    silent_runs.append(str(run))
                    continue
                broken = {name: rule.broken(t) for name, t in pairs.items()}
                for name, limits in broken.items():
                    outcome.clearances[name].append(pairs[name].min_clearance)
                    for limit in limits:
                        outcome.broken_by[name][limit] += 1
                for limit in {limit for limits in broken.values() for limit in limits}:
                    outcome.broken[limit] += 1
                goal, safe = all(t.goal for t in pairs.values()), not any(broken.values())
                outcome.goal += goal
                outcome.safe += safe
                outcome.safe_goal += goal and safe
                if not safe:
                    unsafe_runs.append(str(run))
            result.outcomes.append(outcome)
            if unsafe_runs:
                result.findings.append(Finding("Warning", f"'{carried}' broke the rule for {rule.carried_class} past {rule.avoided_class}", unsafe_runs, axis))
            if silent_runs:
                result.findings.append(Finding("Warning", f"No complete record of how '{carried}' was carried past {', '.join(protected)}", silent_runs, axis))
    return result
