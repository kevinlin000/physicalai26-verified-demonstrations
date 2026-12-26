"""The class hierarchy of the things in a scene (``ontology/objects.ttl``), used by the axes that are written for classes."""

from __future__ import annotations

from rdflib import RDF, RDFS, Graph, URIRef

from .graph import CP
from .verifier import core_graph


def object_classes() -> Graph:
    return core_graph("ontology", "objects.ttl")


def subclasses(ontology: Graph, cls: URIRef) -> set[URIRef]:
    """``cls`` and everything below it."""
    return set(ontology.transitive_subjects(RDFS.subClassOf, cls))


def objects_of(graph: Graph, ontology: Graph, requirement: URIRef, cls: URIRef) -> tuple[str, ...]:
    """Scene names of the requirement's task objects that are a ``cls``."""
    family = subclasses(ontology, cls)
    typed = [o for o in graph.objects(requirement, CP.hasTaskObject) if any(t in family for t in graph.objects(o, RDF.type))]
    return tuple(sorted({str(graph.value(o, CP.name)) for o in typed}))


def class_errors(graph: Graph, ontology: Graph, requirement: URIRef, prop: URIRef, label: str) -> list[str]:
    """Problems with a requirement's class: unknown to the ontology, or no object of the spec has it."""
    cls = graph.value(requirement, prop)
    if cls is None:
        return []
    short = lambda node: str(node).rsplit("#", 1)[-1]  # noqa: E731
    if (cls, RDFS.subClassOf, None) not in ontology:
        return [f"{label}: {short(prop)} {short(cls)} is not a class of the ontology"]
    if not objects_of(graph, ontology, requirement, cls):
        return [f"{label}: no cp:hasTaskObject is a {short(cls)}, so the requirement would apply to nothing"]
    return []


def link_errors(spec: Graph, axis_class: URIRef, kinds: tuple[URIRef, ...]) -> list[str]:
    """An axis without a requirement, or a requirement that no axis lists: its checks would silently do nothing."""
    short = lambda node: str(node).rsplit("#", 1)[-1]  # noqa: E731
    names = " or ".join(f"cp:{short(kind)}" for kind in kinds)
    axes = list(spec.subjects(RDF.type, axis_class))
    declared = {node for kind in kinds for node in spec.subjects(RDF.type, kind)}
    linked = {node for axis in axes for node in spec.objects(axis, CP.hasRequirement)}
    errors = [f"{short(axis)} has no cp:hasRequirement; list its {names} there" for axis in axes if not any(spec.objects(axis, CP.hasRequirement))]
    errors += [f"{short(node)} is not listed under cp:hasRequirement of a cp:{short(axis_class)}, so it would not be checked" for node in declared - linked]
    errors += [f"{short(node)}, listed under cp:hasRequirement, is not a {names}" for node in linked - declared]
    return sorted(errors)
