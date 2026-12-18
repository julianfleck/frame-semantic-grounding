"""Small invented inventories and pinned blocks for offline tests."""

import pytest
from frame_annotation_records import Source

from frame_semantic_grounding import FrameType, Registry, Relation, Role


@pytest.fixture
def source():
    """A block with nonzero base and unequal character and UTF-8 byte lengths."""
    return Source("demo", "checkpoint", "block", "revision", "Zoë sent books and books.", 17)


@pytest.fixture
def registry():
    """A two-frame inventory with inheritance, a CoreSet and role constraints."""
    roles = [
        Role("Sender", "Core", ("Person",)),
        Role("Item", "Core"),
        Role("Items", "Core-Unexpressed"),
        Role("Route", "Peripheral", requires=("Destination",), excludes=("Pickup",)),
        Role("Destination", "Peripheral"),
        Role("Pickup", "Peripheral"),
    ]
    send = FrameType("Send", {r.name: r for r in roles}, (("Item", "Items"),))
    act = FrameType("Act", {"Time": Role("Time", "Peripheral")})
    return Registry(
        {"Send": send, "Act": act},
        {"send.v": ("Send", "Act"), "send off.v": ("Send",)},
        (Relation("Inheritance", "Send", "Act"),),
        {"Child": ("Person",)},
        {("send.v", "Send"): (("send", "sent"),)},
    )
