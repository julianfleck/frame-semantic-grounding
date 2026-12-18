"""Convert quoted role fillers to FAR and check decisions against FrameNet and the source."""

import re
from collections import defaultdict

from frame_annotation_records import ABSTAIN, Source, check_record, make_record

from .registry import Registry


def align_roles(text: str, assignments) -> list[dict]:
    """Align exact quotes to Unicode intervals or retain their unaligned text.

    A repeated quote can be assigned in source order only when the role is
    identical and the number of predictions equals the number of occurrences.
    Optional caller-supplied intervals must identify the exact quote.
    """
    result = [dict(item) for item in assignments]
    groups = defaultdict(list)
    for item in result:
        if "text" not in item:
            continue
        quote = item.pop("text")
        if (
            not isinstance(quote, str)
            or not quote.strip()
            or item.get("state", "explicit") != "explicit"
        ):
            raise ValueError("expected a nonempty explicit role quote")
        if item.get("spans"):
            if len(item["spans"]) != 1:
                raise ValueError("a quoted filler must identify a single interval")
            lo, hi = item["spans"][0]
            if not (
                type(lo) is int
                and type(hi) is int
                and 0 <= lo < hi <= len(text)
                and text[lo:hi] == quote
            ):
                raise ValueError("quote disagrees with supplied source interval")
        else:
            groups[quote].append(item)
    for quote, items in groups.items():
        left = r"(?<!\w)" if re.match(r"\w", quote[0]) else ""
        right = r"(?!\w)" if re.match(r"\w", quote[-1]) else ""
        pattern = left + re.escape(quote) + right
        starts = [m.start() for m in re.finditer(f"(?={pattern})", text)]
        unique = len({item["role"] for item in items}) == 1
        if unique and len(starts) == len(items):
            for start, item in zip(starts, items, strict=True):
                item["spans"] = [(start, start + len(quote))]
        else:
            for item in items:
                item.update(spans=[], unaligned=quote)
    return result


def _compatible(actual, required, hierarchy):
    stack = [actual]
    seen = set()
    while stack:
        node = stack.pop()
        if node in required:
            return True
        if node not in seen:
            stack.extend(hierarchy.get(node, ()))
            seen.add(node)
    return False


def validate_record(record: dict, source: Source, registry: Registry) -> list[dict]:
    """Return local diagnostics with record and binding IDs, without mutating FAR.

    A malformed record or unverifiable source anchor raises ValueError.
    Graph-level links and extension policies belong to the consumer.
    """
    check_record(record, source)

    name = record["decision"]
    frame = registry.frames.get(name)
    issues = []

    def report(code, message, binding=None, severity="violation"):
        issue = {"id": record["id"], "severity": severity, "code": code, "message": message}
        if binding:
            issue.update(binding_id=binding["id"], role=binding["role"])
        issues.append(issue)

    if frame is None and name not in ABSTAIN:
        if "provisional" in record:
            proposal = record["provisional"]
            ancestor = proposal.get("ancestor")
            gap = proposal.get("gap")
            if isinstance(ancestor, str):
                frame = registry.frames.get(ancestor)
            if not frame or not isinstance(gap, str) or not gap.strip():
                report("provisional", "Expected a known ancestor and a gap-log reference")
        else:
            report("unknown_frame", f"Unknown frame {name}")
    elif frame and name not in record["candidates"]:
        report("not_candidate", f"{name} is missing from the candidates")
    if name in ABSTAIN and record["bindings"]:
        report("abstention_roles", "An abstention cannot assign roles")

    states = defaultdict(set)
    overt = {b["role"] for b in record["bindings"] if b["state"] == "explicit"}
    for assignment in record["bindings"]:
        role = assignment["role"]
        states[role].add(assignment["state"])
        if assignment["state"] != "explicit" and any(
            key in assignment for key in ("entity", "ref", "sameAs")
        ):
            report("implicit_identity", "Non-explicit roles cannot identify a filler", assignment)
        if assignment["state"] == "explicit" and assignment.get("unaligned"):
            report("unaligned", "No unique source alignment", assignment, "warning")
        if not frame:
            continue
        terminal = registry.role(frame.name, role)
        if not terminal:
            report("unknown_role", f"{name} does not declare or inherit {role}", assignment)
            continue
        if assignment["state"] != "explicit":
            continue
        for other in terminal.requires:
            if other not in overt:
                report("requires", f"{role} requires {other}", assignment)
        for other in terminal.excludes:
            if other in overt:
                report("excludes", f"{role} excludes {other}", assignment)
        actual = assignment.get("semantic_type")
        if (
            actual
            and terminal.sem_types
            and not _compatible(actual, terminal.sem_types, registry.sem_parents)
        ):
            report("semantic_type", f"{actual} outside {terminal.sem_types}", assignment, "warning")

    if frame:
        for role in frame.core_roles:
            if len(states[role]) != 1:
                report("core_state", f"Expected exactly one state for {role}")
                issues[-1]["role"] = role
    return issues


def validate_extraction(
    source: Source,
    spans,
    candidates,
    extraction: dict,
    registry: Registry,
    *,
    component: str,
    version: str,
    occurrence="0",
) -> tuple[dict, list[dict]]:
    """Ground a plain extractor response and return FAR plus validation diagnostics.

    Supply a frame, score and a list of role assignments. Each assignment can
    contain an exact quote or source-relative Unicode intervals. Repeated roles
    are distinct assignments. An invalid prediction is kept with tier rejected.
    """
    frame = extraction["frame"]
    raw = extraction.get("roles", ())
    if isinstance(raw, dict):
        if any(not isinstance(value, (str, list, tuple)) or not value for value in raw.values()):
            raise ValueError("each role requires a quote or nonempty list of quotes")
        raw = [
            {"role": name, "text": quote}
            for name, value in raw.items()
            for quote in ([value] if isinstance(value, str) else value)
        ]
    roles = align_roles(source.text, raw)
    record = make_record(
        source,
        spans,
        frame,
        roles,
        candidates=candidates,
        component=component,
        version=version,
        score=extraction["score"],
        frame_type=registry.frames.get(frame),
        alternatives=extraction.get("alternatives", ()),
        occurrence=occurrence,
    )
    findings = validate_record(record, source, registry)
    if any(f["severity"] == "violation" for f in findings):
        record["tier"] = "rejected"
    return record, findings
