"""Test lexical lookup locally and audit a caller-supplied release when available."""

import os

import pytest
from jsonschema import Draft202012Validator

from frame_semantic_grounding import (
    CATALOG_SHA256,
    Candidate,
    CandidateGenerator,
    load_registry,
)


def test_candidate_lookup_retains_overlaps_and_inflections(registry):
    assert CandidateGenerator(registry).find("🌼 Send off, sent!") == (
        Candidate(((2, 6),), ("Act", "Send"), ("send.v",)),
        Candidate(((2, 6), (7, 10)), ("Send",), ("send off.v",)),
        Candidate(((12, 16),), ("Send",), ("send.v",)),
    )


def test_damaged_archive_never_parsed(tmp_path):
    path = tmp_path / "damaged.zip"
    path.write_bytes(b"not the expected release")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_registry(path)


def test_binding_fragment(registry):
    catalog = registry.catalog()
    assert set(catalog) == {"framenet:Send", "framenet:Act"}
    schema = catalog["framenet:Send"]["schema"]
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"bindings": [{"role": "Item"}]})
    assert not validator.is_valid({"bindings": [{"role": "Unknown"}]})
    assert schema["x-framenet-terminals"]["Items"]["core"]


@pytest.mark.skipif(not os.getenv("FRAMENET_ZIP"), reason="supply the pinned FrameNet 1.7 archive")
def test_release_index():
    registry = load_registry(os.environ["FRAMENET_ZIP"])
    assert registry.digest == CATALOG_SHA256
    assert len(registry.frames) == 1221
    assert sum(map(len, registry.lu_to_frames.values())) == 13572
    assert registry.lu_to_frames["buy.v"] == ("Commerce_buy",)
    assert registry.frames["Commerce_buy"].core_roles == ("Buyer", "Goods")
    assert sum(bool(f.core_sets) for f in registry.frames.values()) == 319
    assert any(
        r.kind == "Perspective_on"
        and r.child == "Commerce_buy"
        and r.parent == "Commerce_goods-transfer"
        for r in registry.relations
    )
    assert CandidateGenerator(registry).find("bought") == (
        Candidate(((0, 6),), ("Commerce_buy",), ("buy.v",)),
    )
    for entry in registry.catalog().values():
        Draft202012Validator.check_schema(entry["schema"])
