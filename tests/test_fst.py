"""Replay synthetic task beams with no parser, tokenizer, network or GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from frame_semantic_grounding import LocalFST, annotate, verify_snapshot


@pytest.fixture
def model():
    """A recorded trigger with both out-of-inventory and legal continuations."""
    adapter = Mock(version="fixture-1")
    adapter.triggers.return_value = [
        {"raw": "Zoë *sent books and books.", "starts": [4], "score": 0.9}
    ]
    adapter.frames.return_value = [("Act", 0.6), ("Send", 0.3), ("UNKNOWN_FRAME", 0.1)]
    adapter.arguments.return_value = [
        ("Time = Zoë | Item = books", 0.7),
        ("sender = Zoë | Item = books | Item = books", 0.3),
    ]
    return adapter


def test_replay_restricts_frames_and_local_roles(source, registry, model):
    row, trace = annotate(source, [(4, 8)], ["Send"], registry, model)
    model.frames.assert_called_once_with(source.text, 4, ("Send", "NO_FRAME", "UNKNOWN_FRAME"))
    model.arguments.assert_called_once_with(source.text, 4, registry.frames["Send"])
    assert trace["frames"] == model.frames.return_value
    assert trace["arguments"]["selected"] == 1
    assert trace["arguments"]["beams"][0]["rejected"] == ["Time = Zoë "]
    assert not trace["diagnostics"]
    assert row["version"] == "fixture-1"
    assert row["decision"] == "Send" and row["score"] == 0.3
    assert row["alternatives"] == [
        {"decision": "NO_FRAME", "score": 0.0},
        {"decision": "UNKNOWN_FRAME", "score": 0.1},
    ]
    assert [b["role"] for b in row["bindings"]] == ["Sender", "Item", "Item", "Items"]
    assert [b["spans"][0]["start"] for b in row["bindings"][:3]] == [17, 27, 37]


def test_partial_argument_beam_keeps_unaligned(source, registry, model):
    model.arguments.return_value = [("Other = X | Sender = Y", 0.8), ("unparseable", 0.2)]
    row, trace = annotate(source, [(4, 8)], ["Send"], registry, model)
    assert row["bindings"][0]["unaligned"] == "Y"
    assert trace["diagnostics"][0]["code"] == "unaligned"
    assert trace["arguments"]["beams"][0]["rejected"] == ["Other = X "]


def test_trigger_and_frame_abstentions(source, registry, model):
    row, trace = annotate(source, [(0, 3)], ["Send"], registry, model)
    assert row["decision"] == "NO_FRAME" and trace["target_start"] is None
    model.frames.assert_not_called()
    for label in ["NO_FRAME", "UNKNOWN_FRAME", "Unknown"]:
        model.frames.return_value = [(label, 1.0)]
        row, trace = annotate(source, [(0, 3), (4, 8)], ["Send"], registry, model)
        assert row["decision"] == ("NO_FRAME" if label == "NO_FRAME" else "UNKNOWN_FRAME")
        assert trace["target_start"] == 4 and trace["arguments"] is None
        assert not row["bindings"]
    model.arguments.assert_not_called()


def test_refuse_invalid_inputs(source, registry, model):
    for spans, frames in [([], []), ([(-1, 2)], ["Send"]), ([(4, 8)], ["missing"])]:
        with pytest.raises(ValueError):
            annotate(source, spans, frames, registry, model)
    model.triggers.assert_not_called()
    for invalid in [[], [("Send", float("nan"))], [("Send", -1.0)]]:
        model.frames.return_value = invalid
        with pytest.raises(ValueError):
            annotate(source, [(4, 8)], ["Send"], registry, model)


def test_snapshot_integrity_and_opt_in(tmp_path):
    with pytest.raises(PermissionError):
        LocalFST(tmp_path)
    (tmp_path / "pytorch_model.bin").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="asset hash"):
        verify_snapshot(tmp_path)
    (tmp_path / "extra.json").write_text("{}")
    with pytest.raises(ValueError, match="unverified"):
        verify_snapshot(tmp_path)


def test_overlong_prompt_is_never_clipped():
    adapter = object.__new__(LocalFST)
    adapter.tokenizer = Mock(
        return_value=SimpleNamespace(input_ids=SimpleNamespace(shape=(1, 513)))
    )
    with pytest.raises(ValueError, match="exceeds"):
        adapter._encode("TRIGGER: test")
    adapter.tokenizer.assert_called_once_with(
        "TRIGGER: test", truncation=False, return_tensors="pt"
    )
