from pathlib import Path
from rdflib import Graph, RDF, RDFS, OWL, URIRef


BASE_DIR = Path(__file__).resolve().parent
ONTOLOGY_PATH = BASE_DIR / "ontology" / "mcdonalds.owl"


def get_name(graph, entity):
    """Return a readable name for an ontology entity."""
    label = graph.value(entity, RDFS.label)

    if label is not None:
        return str(label)

    if isinstance(entity, URIRef):
        return str(entity).split("#")[-1].split("/")[-1]

    return str(entity)


def load_ontology():
    """Load the OWL ontology and convert entities into text."""
    graph = Graph()
    graph.parse(ONTOLOGY_PATH, format="xml")

    entity_types = {
        "Class": OWL.Class,
        "Object Property": OWL.ObjectProperty,
        "Data Property": OWL.DatatypeProperty,
        "Individual": OWL.NamedIndividual
    }

    documents = []

    print("Ontology loaded successfully.")
    print(f"Total RDF triples: {len(graph)}")

    for entity_type, rdf_type in entity_types.items():

        entities = sorted(
            set(graph.subjects(RDF.type, rdf_type)),
            key=lambda entity: get_name(graph, entity)
        )

        print(f"{entity_type}: {len(entities)}")

        for entity in entities:
            name = get_name(graph, entity)

            lines = [
                "Domain: McDonald's",
                f"Entity: {name}",
                f"Category: {entity_type}"
            ]

            for predicate, value in graph.predicate_objects(entity):

                if predicate == RDFS.label:
                    continue

                predicate_name = get_name(graph, predicate)
                value_name = get_name(graph, value)

                lines.append(
                    f"{name} {predicate_name} {value_name}."
                )

            documents.append("\n".join(lines))

    return documents


if __name__ == "__main__":
    documents = load_ontology()

    print(f"\nGenerated knowledge records: {len(documents)}")

    print("\nExample ontology records:")

    for document in documents[:3]:
        print("-" * 50)
        print(document)