"""Check source evidence, constraints, role states and offline structured responses."""

from copy import deepcopy

import pytest
from frame_annotation_records import make_record
from jsonschema import ValidationError

from frame_semantic_grounding import (
    align_roles,
    ground_response,
    structured_request,
    validate_extraction,
    validate_record,
)

TARGET = [(4, 8)]
PROVENANCE = {"component": "fixture", "version": "1"}


def _ground(source, registry, roles, frame="Send"):
    return validate_extraction(
        source,
        TARGET,
        ["Send"],
        {"frame": frame, "score": 0.9, "roles": roles},
        registry,
        **PROVENANCE,
    )


def test_plain_output_preserves_repeats_and_unicode(source, registry):
    row, issues = _ground(source, registry, {"Sender": "Zoë", "Item": ["books", "books"]})
    assert not issues
    assert row["spans"][0]["start"] == 22
    sender, first, second, omitted = row["bindings"]
    assert sender["spans"][0]["end"] == 21
    assert [source.interval(b["spans"][0]) for b in (first, second)] == [(9, 14), (19, 24)]
    assert first["id"] != second["id"]
    assert omitted["role"] == "Items" and omitted["state"] == "inapplicable"
    assert row["tier"] == "candidate"


def test_alignment_is_conservative(source, registry):
    row, issues = _ground(source, registry, {"Item": ["books", "book", "absent"]})
    assert [i["severity"] for i in issues] == ["warning"] * 3
    assert [r["unaligned"] for r in row["bindings"][:3]] == ["books", "book", "absent"]
    assert row["bindings"][3]["state"] == "unobserved"
    roles = [{"role": "Sender", "text": "books"}, {"role": "Item", "text": "books"}]
    assert all(r["unaligned"] == "books" for r in align_roles(source.text, roles))
    roles[0]["spans"] = [(19, 24)]
    assert align_roles(source.text, roles)[0]["spans"] == [(19, 24)]
    with pytest.raises(ValueError, match="disagrees"):
        align_roles(source.text, [{"role": "Item", "text": "books", "spans": [(0, 3)]}])


@pytest.mark.parametrize("field", ["entity", "ref", "sameAs"])
@pytest.mark.parametrize(
    "state",
    [
        "implicit-resolved",
        "implicit-unresolved",
        "constructionally-omitted",
        "unobserved",
        "inapplicable",
    ],
)
def test_unexpressed_roles_cannot_link(source, registry, field, state):
    row, issues = _ground(source, registry, [{"role": "Sender", "state": state, field: "id"}])
    assert [i["code"] for i in issues] == ["implicit_identity"]
    assert row["tier"] == "rejected"


def test_inherited_role_and_semantic_type(source, registry):
    roles = [
        {"role": "Sender", "text": "Zoë", "semantic_type": "Child"},
        {"role": "Time", "text": "sent"},
    ]
    _, issues = _ground(source, registry, roles)
    assert not issues
    roles[0]["semantic_type"] = "Building"
    row, issues = _ground(source, registry, roles)
    assert row["tier"] == "candidate"
    assert [(i["code"], i["severity"]) for i in issues] == [("semantic_type", "warning")]


def test_requires_and_excludes(source, registry):
    row, issues = _ground(source, registry, {"Route": "Zoë", "Pickup": "sent"})
    assert [i["code"] for i in issues] == ["requires", "excludes"]
    assert all(i["binding_id"] == row["bindings"][0]["id"] for i in issues)
    _, issues = _ground(source, registry, {"Route": "Zoë", "Destination": "sent"})
    assert not issues


def test_core_state_missing_or_conflicting(source, registry):
    row, issues = _ground(
        source,
        registry,
        [{"role": "Sender", "text": "Zoë"}, {"role": "Sender", "state": "unobserved"}],
    )
    assert [i["code"] for i in issues] == ["core_state"]
    row["bindings"].pop()
    assert {i["role"] for i in validate_record(row, source, registry)} == {"Sender", "Items"}


@pytest.mark.parametrize(
    ("frame", "role", "code"),
    [
        ("Missing", "Item", "unknown_frame"),
        ("Act", "Time", "not_candidate"),
        ("Send", "Alien", "unknown_role"),
        ("UNKNOWN_FRAME", "Item", "abstention_roles"),
    ],
)
def test_forbidden_decision_or_role(source, registry, frame, role, code):
    row, issues = _ground(source, registry, {role: "Zoë"}, frame)
    assert [i["code"] for i in issues] == [code]
    assert row["tier"] == "rejected"


def test_provisional_names_ancestor_and_gap(source, registry):
    row = make_record(
        source,
        TARGET,
        "local:Send",
        [],
        candidates=[],
        provisional={"ancestor": "Send", "gap": "gap-01"},
        frame_type=registry.frames["Send"],
        **PROVENANCE,
    )
    assert not validate_record(row, source, registry)
    for proposal in ({"ancestor": "Send"}, {"ancestor": "Missing", "gap": "gap-01"}):
        assert (
            validate_record(dict(row, provisional=proposal), source, registry)[0]["code"]
            == "provisional"
        )


def test_bad_provenance_or_evidence_fails_closed(source, registry):
    row, _ = _ground(source, registry, {"Sender": "Zoë"})
    for key in ["version", "component", "score", "tier"]:
        broken = deepcopy(row)
        del broken[key]
        with pytest.raises(ValueError):
            validate_record(broken, source, registry)
    for key, value in [
        ("revision", "another"),
        ("end", 20),
        ("end", 100),
        ("range_coordinate", "utf16"),
    ]:
        broken = deepcopy(row)
        broken["bindings"][0]["spans"][0][key] = value
        with pytest.raises(ValueError):
            validate_record(broken, source, registry)


def test_structured_response(source, registry):
    schemas = {
        "Send": {
            "type": "object",
            "additionalProperties": False,
            "properties": {"Item": {"type": "array", "items": {"type": "string"}}},
        }
    }
    request = structured_request(source, TARGET, ["Send"], schemas)
    assert request["input"]["base"] == 17
    schemas["Send"]["properties"].clear()

    def replay(frame, roles):
        return ground_response(
            request, {"frame": frame, "roles": roles, "score": 0.9}, source, registry, **PROVENANCE
        )

    assert replay("Send", {"Item": ["books", "books"]}) == _ground(
        source, registry, {"Item": ["books", "books"]}
    )
    for abstention in ["NO_FRAME", "UNKNOWN_FRAME"]:
        assert replay(abstention, {})[0]["bindings"] == []
        with pytest.raises(ValidationError):
            replay(abstention, {"Item": ["books"]})
    for frame, roles in [("Act", {}), ("Send", {"Time": ["sent"]}), ("Send", {"Item": "books"})]:
        with pytest.raises(ValidationError):
            replay(frame, roles)
    request["input"]["base"] = 0
    with pytest.raises(ValueError):
        replay("NO_FRAME", {})


def test_malformed_role_data_is_not_silently_discarded(source, registry):
    for value in ([], {"quote": "Zoë"}, None):
        with pytest.raises(ValueError):
            _ground(source, registry, {"Sender": value})
    with pytest.raises(ValueError):
        align_roles("Zoë", [{"role": "Sender", "text": "Zoë", "spans": [(0, 100)]}])


def test_structured_adapter_refuses_remote_references(source, registry):
    from referencing.exceptions import Unresolvable

    schemas = {"Send": {"$ref": "https://example.invalid/roles.json"}}
    request = structured_request(source, TARGET, ["Send"], schemas)
    with pytest.raises(Unresolvable):
        ground_response(
            request, {"frame": "Send", "roles": {}, "score": 1.0}, source, registry, **PROVENANCE
        )
