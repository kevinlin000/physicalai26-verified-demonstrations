"""Scene Relation axis (project extension; STAR-Gen VB-ISC and the joint part of VB-POSE): are the relations between objects covered?

Files:
  ontology.ttl  SceneRelationAxis, its two kinds of requirement, cells and run placements
  shapes.ttl    SHACL rules on the spec
  coverage.py   the relations, episodes per cell (verify) and run placements (compare)
"""

from __future__ import annotations

from rdflib import RDF, Graph, URIRef

from ...graph import CP
from ...object_classes import link_errors
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import OBJECT_PROPERTIES, check_relations, compare_relations, requirements

_NUMBER_FIELDS = [CP.relationMin, CP.relationMax, CP.maximumOffset]
_WHOLE_FIELDS = [CP.numBins, CP.minEpisodesPerCell]


class SceneRelationVerifier(Verifier):
    name = "scene_relation"
    axis_class = CP.SceneRelationAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        nodes = {n for kind in OBJECT_PROPERTIES for n in spec.subjects(RDF.type, kind)}
        if not any(spec.subjects(RDF.type, CP.SceneRelationAxis)):
            return []

        def label(node) -> str | None:
            names = [str(spec.value(node, p)) for properties, _ in OBJECT_PROPERTIES.values() for p in properties if spec.value(node, p) is not None]
            return " / ".join(names) or None

        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = link_errors(spec, CP.SceneRelationAxis, tuple(OBJECT_PROPERTIES))
        if errors:
            return errors
        relevant = Graph()
        for node in nodes:
            relevant += spec.triples((node, None, None))
        errors = value_type_errors(relevant, _NUMBER_FIELDS, _WHOLE_FIELDS, label)
        if errors:
            return errors
        for node in nodes:
            names = [str(value) for properties, _ in OBJECT_PROPERTIES.values() for p in properties for value in spec.objects(node, p)]
            if len(set(names)) < len(names):
                errors.append(f"{label(node)}: the objects of a relation must be different")
            offset = number(spec, node, CP.maximumOffset)
            if offset is not None and offset <= 0:
                errors.append(f"{label(node)}: maximumOffset must be positive, got {offset:g}")
            low, high = number(spec, node, CP.relationMin), number(spec, node, CP.relationMax)
            if None not in (low, high) and not low < high:
                errors.append(f"{label(node)}: relationMin must be < relationMax, got {low:g}..{high:g}")
            for prop in _WHOLE_FIELDS:
                value = number(spec, node, prop)
                if value is not None and value < 1:
                    errors.append(f"{label(node)}: {prop.split('#')[-1]} must be at least 1, got {value:g}")
        return sorted(errors)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = set(self.recorded_names(graph, dataset))
        needed = {name for req in requirements(graph, dataset) for name in req.objects}
        return [f"Dataset has no 'object_position.{name}' column, which the spec requires" for name in sorted(needed - recorded)]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_relations(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_relations(graph, rollout, dataset, comparison, self.name)
