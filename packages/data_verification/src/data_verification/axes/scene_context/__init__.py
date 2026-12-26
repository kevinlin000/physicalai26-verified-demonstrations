"""Scene Context axis (project extension; STAR-Gen VB-ISC): do the demonstrations show every situation that asks for a different way?

Files:
  ontology.ttl  SceneContextAxis, BlockedWayRequirement, FreeWayRequirement (object classes: ``ontology/objects.ttl``)
  shapes.ttl    SHACL rules on the spec
  context.py    what stands on the way per episode (verify) and per run (compare)
"""

from __future__ import annotations

from rdflib import RDF, Graph, URIRef

from ...graph import CP
from ...object_classes import class_errors, link_errors, object_classes
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .context import KINDS, check_context, compare_context, requirements, unknown_object

_WHOLE_FIELDS = [CP.minEpisodes, CP.minKinds]
_OFFSETS = [CP.maximumOffset, CP.minimumOffset]


class SceneContextVerifier(Verifier):
    name = "scene_context"
    axis_class = CP.SceneContextAxis
    package = __name__

    def ontology(self) -> Graph:
        return super().ontology() + object_classes()

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(RDF.type, CP.SceneContextAxis)):
            return []
        label = lambda node: str(node).rsplit("#", 1)[-1]  # noqa: E731
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = link_errors(spec, CP.SceneContextAxis, KINDS) or value_type_errors(spec, _OFFSETS, _WHOLE_FIELDS, label)
        if errors:
            return errors
        ontology = self.ontology()
        for req in {node for kind in KINDS for node in spec.subjects(RDF.type, kind)}:
            for prop in _OFFSETS:
                offset = number(spec, req, prop)
                if offset is not None and offset <= 0:
                    errors.append(f"{label(req)}: {label(prop)} must be positive, got {offset:g}")
            for prop in _WHOLE_FIELDS:
                value = number(spec, req, prop)
                if value is not None and value < 1:
                    errors.append(f"{label(req)}: {label(prop)} must be at least 1, got {value:g}")
            errors += class_errors(spec, ontology, req, CP.betweenClass, label(req))
        way = lambda req: (spec.value(req, CP.carriedObject), spec.value(req, CP.goalObject))  # noqa: E731
        for free in spec.subjects(RDF.type, CP.FreeWayRequirement):
            for blocked in spec.subjects(RDF.type, CP.BlockedWayRequirement):
                clear, near = number(spec, free, CP.minimumOffset), number(spec, blocked, CP.maximumOffset)
                if way(free) == way(blocked) and None not in (clear, near) and clear <= near:
                    errors.append(f"{label(free)}: minimumOffset {clear:g} must be above the maximumOffset {near:g} of {label(blocked)}: an object cannot be on the way and clear of it")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        errors = set()
        for req in requirements(graph, self.ontology(), dataset):
            errors |= {f"Dataset has no 'object_position.{name}' column, which the spec requires" for name in (req.carried, req.goal) if name not in recorded}
            if not recorded & set(req.known):
                errors.add(f"Dataset records none of the objects that could stand on the way: {', '.join(req.known)}")
            errors |= {unknown_object("dataset", name) for name in recorded - {req.carried, req.goal, *req.known}}
        return sorted(errors)

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_context(graph, self.ontology(), dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_context(graph, self.ontology(), rollout, dataset, comparison, self.name)
