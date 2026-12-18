"""Verify input data and ground frame-semantic annotations against a pinned source."""

from .candidates import Candidate, CandidateGenerator
from .fst import LocalFST, annotate, verify_snapshot
from .grounding import align_roles, validate_extraction, validate_record
from .registry import (
    ARCHIVE_SHA256,
    CATALOG_SHA256,
    FrameType,
    Registry,
    Relation,
    Role,
    load_registry,
    open_archive,
)
from .structured import ground_response, structured_request

__all__ = [
    "ARCHIVE_SHA256",
    "CATALOG_SHA256",
    "Candidate",
    "CandidateGenerator",
    "FrameType",
    "LocalFST",
    "Registry",
    "Relation",
    "Role",
    "align_roles",
    "annotate",
    "ground_response",
    "load_registry",
    "open_archive",
    "structured_request",
    "validate_extraction",
    "validate_record",
    "verify_snapshot",
]
