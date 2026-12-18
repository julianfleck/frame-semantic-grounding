"""Build a constrained prompt and validate saved responses locally. No client or transport."""

from copy import deepcopy

from frame_annotation_records import ABSTAIN, Source

from .grounding import validate_extraction


def structured_request(source: Source, spans, candidates, schemas) -> dict:
    """Build an offline request using the caller's framenet-schemas catalog mapping."""
    choices = sorted(set(candidates))
    if not spans or set(choices).intersection(ABSTAIN):
        raise ValueError("expected target intervals and ordinary frame names")
    branches = []
    for frame in [*choices, *sorted(ABSTAIN)]:
        role_schema = (
            {"type": "object", "maxProperties": 0} if frame in ABSTAIN else deepcopy(schemas[frame])
        )
        branches.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["frame", "roles", "score"],
                "properties": {
                    "frame": {"const": frame},
                    "roles": role_schema,
                    "score": {"type": "number", "minimum": 0, "maximum": 1},
                },
            }
        )
    return {
        "instructions": (
            "Classify the target in the supplied text. Each target interval uses half-open "
            "UTF-8 byte offsets from the checkpoint. Subtract base to index this text. "
            "Return role values as lists of exact source quotes. "
            "Choose NO_FRAME for a non-trigger and UNKNOWN_FRAME for an uncovered situation. "
            "For either abstention return an empty roles object. Include a score from 0 to 1."
        ),
        "input": {
            "text": source.text,
            "base": source.base,
            "target": [source.anchor(s) for s in spans],
        },
        "schema": {"$schema": "https://json-schema.org/draft/2020-12/schema", "oneOf": branches},
    }


def ground_response(
    request, response, source: Source, registry, *, component, version, occurrence="0"
):
    """Check a recorded response against its exact request, then ground the role quotes."""
    from jsonschema import Draft202012Validator
    from referencing import Registry

    if request["input"]["text"] != source.text or request["input"]["base"] != source.base:
        raise ValueError("wrong source text for this request")
    spans = [source.interval(anchor) for anchor in request["input"]["target"]]
    schema = request["schema"]
    # An empty registry prevents the validator from downloading remote references.
    Draft202012Validator(schema, registry=Registry()).validate(response)
    choices = [branch["properties"]["frame"]["const"] for branch in schema["oneOf"]]
    return validate_extraction(
        source,
        spans,
        [name for name in choices if name not in ABSTAIN],
        response,
        registry,
        component=component,
        version=version,
        occurrence=occurrence,
    )
