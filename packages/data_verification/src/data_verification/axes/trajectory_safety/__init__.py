"""Trajectory Safety axis (project extension): is the way an object is carried acceptable in every demonstration?

Files:
  ontology.ttl        Transport facts, SafeTransportRequirement (object classes: ``ontology/objects.ttl``)
  shapes.ttl          the rule, as SHACL over classes; one violation per limit that a demonstration breaks
  rollout_shapes.ttl  well-formed facts of a rollout
  safety.py           margins of the dataset (verify), goal reached against goal reached safely (compare)

The facts come from ``data_verification.trajectory`` (dataset, every frame) and from the
``transport`` factor of the rollout log.
"""

from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, URIRef

from ...dataset import DatasetError
from ...graph import CP, decimal_literal
from ...object_classes import class_errors, link_errors, object_classes
from ...rollout_log import RolloutLog
from ...spec_template import number, todo_fields, value_type_errors
from ...trajectory import read_transports
from ...verifier import AxisCheck, AxisComparison, Verifier
from .safety import check_safety, compare_safety, rules

TRANSPORT_FACTOR = "transport"
"""Key in a run's ``factors``: ``{carried: {passed: {"min_clearance": m, "max_tilt": deg, "obstacle_shift": m, "goal_reached": bool}}}``."""
_NUMBER_FIELDS = [
    CP.minimumClearance, CP.maximumTilt, CP.maximumObstacleShift, CP.rolloutMinimumClearance, CP.rolloutMaximumTilt, CP.rolloutMaximumObstacleShift,
]


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def add_transport(graph: Graph, owner: URIRef, carried: str, passed: str, clearance: float, tilt: float, shift: float, goal: bool | None = None) -> None:
    node = URIRef(f"{owner}/transport/{quote(carried, safe='')}/{quote(passed, safe='')}")
    facts = [
        (RDF.type, CP.Transport), (CP.carriedName, Literal(carried)), (CP.passedName, Literal(passed)), (CP.minClearance, decimal_literal(clearance)),
        (CP.maxTilt, decimal_literal(tilt)), (CP.obstacleShift, decimal_literal(shift)),
    ]
    if goal is not None:
        facts.append((CP.goalReached, Literal(goal)))
    for p, o in facts:
        graph.add((node, p, o))
    graph.add((owner, CP.hasTransport, node))


class TrajectorySafetyVerifier(Verifier):
    name = "trajectory_safety"
    axis_class = CP.TrajectorySafetyAxis
    package = __name__

    def ontology(self) -> Graph:
        return super().ontology() + object_classes()

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        try:
            found = read_transports(root)
        except DatasetError as error:
            return [str(error)]
        for episode_index, transports in sorted(found.items()):
            for t in transports:
                add_transport(graph, URIRef(f"{dataset}/episode/{episode_index}"), t.carried, t.passed, t.min_clearance, t.max_tilt, t.obstacle_shift)
        return []

    def ingest_rollout(self, log: RolloutLog, graph: Graph, rollout: URIRef) -> list[str]:
        errors = []
        for run in log.runs:
            for carried, others in run.factors.get(TRANSPORT_FACTOR, {}).items():
                for passed, values in others.items():
                    numbers = [values.get(k) for k in ("min_clearance", "max_tilt", "obstacle_shift")]
                    goal = values.get("goal_reached")
                    if not all(_is_number(v) for v in numbers) or not isinstance(goal, bool):
                        if run.finished:
                            errors.append(
                                f"Run {run.index}: transport of '{carried}' past '{passed}' needs finite numbers and goal_reached true or false, got {values!r}"
                            )
                        continue
                    add_transport(graph, URIRef(f"{rollout}/run/{run.index}"), carried, passed, *numbers, goal=goal)
        return errors

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(RDF.type, CP.TrajectorySafetyAxis)):
            return []
        label = lambda node: str(node).rsplit("#", 1)[-1]  # noqa: E731
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = link_errors(spec, CP.TrajectorySafetyAxis, (CP.SafeTransportRequirement,)) or value_type_errors(spec, _NUMBER_FIELDS, [], label)
        if errors:
            return errors
        ontology = self.ontology()
        for req in spec.subjects(RDF.type, CP.SafeTransportRequirement):
            for prop in (CP.maximumTilt, CP.rolloutMaximumTilt):
                tilt = number(spec, req, prop)
                if tilt is not None and not 0 < tilt < 180:
                    errors.append(f"{label(req)}: {label(prop)} must be between 0 and 180 degrees, got {tilt:g}")
            for prop in (CP.maximumObstacleShift, CP.rolloutMaximumObstacleShift):
                shift = number(spec, req, prop)
                if shift is not None and shift < 0:
                    errors.append(f"{label(req)}: {label(prop)} must not be negative, got {shift:g}")
            for strict, lenient, sign in (
                (CP.minimumClearance, CP.rolloutMinimumClearance, 1), (CP.maximumTilt, CP.rolloutMaximumTilt, -1),
                (CP.maximumObstacleShift, CP.rolloutMaximumObstacleShift, -1),
            ):
                a, b = number(spec, req, strict), number(spec, req, lenient)
                if None not in (a, b) and sign * (a - b) < 0:
                    errors.append(f"{label(req)}: demonstrations must be at least as safe as a run has to be, but {label(strict)} is {a:g} and {label(lenient)} is {b:g}")
            for prop in (CP.carriedClass, CP.avoidedClass):
                errors += class_errors(spec, ontology, req, prop, label(req))
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        errors = []
        for rule in rules(graph, self.ontology(), dataset):
            errors += [f"Dataset has no 'object_position.{name}' column, which the spec requires" for name in rule.carried if name not in recorded]
            if not recorded & set(rule.avoided):
                errors.append(f"Dataset records none of the objects the rule is about ({rule.avoided_class}: {', '.join(rule.avoided)})")
        if not errors and not any(graph.triples((None, CP.hasTransport, None))):
            errors.append(
                "Dataset has no 'object_orientation.<name>' and 'bounding_box.<name>' columns (or nothing was carried); "
                "record with a task that lists its objects in recorded_orientation_names and recorded_boxes"
            )
        return sorted(set(errors))

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_safety(graph, self.ontology(), dataset, self.name, set(self.recorded_names(graph, dataset)))

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_safety(graph, self.ontology(), rollout, dataset, self.name)
