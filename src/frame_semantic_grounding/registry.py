"""Read the caller's verified Berkeley FrameNet 1.7 archive and index its vocabulary."""

import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

ARCHIVE_SHA256 = "22f6aad6fb799ba4dbed0440714e1118442ad7d7345351de37428581284f471c"
CATALOG_SHA256 = "41abf14fa7632efb147b94ecacde1c38b3a09ea134e80929e8d3a464315460a4"


def _hash(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@contextmanager
def open_archive(path):
    """Yield a ZipFile on the same descriptor that passed the release checksum."""
    with Path(path).open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != ARCHIVE_SHA256:
            raise ValueError(f"FrameNet 1.7 SHA-256 mismatch: {checksum}")
        stream.seek(0)
        with ZipFile(stream, "r") as release:
            yield release


@dataclass(frozen=True)
class Role:
    """One named frame element with its realization constraints."""

    name: str
    core_type: str
    sem_types: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    description: str = ""

    @property
    def is_core(self):
        """Include normally unexpressed elements in the inventory of core states."""
        return self.core_type in {"Core", "Core-Unexpressed"}


@dataclass(frozen=True)
class FrameType:
    """Roles and alternatives as declared on a single frame."""

    name: str
    roles: dict[str, Role]
    core_sets: tuple[tuple[str, ...], ...] = ()
    description: str = ""
    sem_types: tuple[str, ...] = ()

    @property
    def type_id(self):
        """Return a namespaced catalog key."""
        return "framenet:" + self.name

    @property
    def core_roles(self):
        """Return all required role state names in declaration order."""
        return tuple(key for key, spec in self.roles.items() if spec.is_core)


@dataclass(frozen=True)
class Relation:
    """An oriented relation from subframe to superframe with FE correspondences."""

    kind: str
    child: str
    parent: str
    role_pairs: tuple[tuple[str, str], ...] = ()


@dataclass
class Registry:
    """Names, role constraints, relations and lexical entries for one release."""

    frames: dict[str, FrameType]
    lu_to_frames: dict[str, tuple[str, ...]] = field(default_factory=dict)
    relations: tuple[Relation, ...] = ()
    sem_parents: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Allowed surface strings for each ordered component of an LU sense.
    forms: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = field(default_factory=dict)

    @cached_property
    def parents(self):
        """Index inheritance separately from relations such as Using and Perspective_on."""
        result = defaultdict(list)
        for link in self.relations:
            if link.kind == "Inheritance":
                result[link.child].append(link.parent)
        return dict(result)

    def role(self, frame, name):
        """Look up a terminal by name on this frame and then its ancestors."""
        queue, seen = [frame], set()
        for key in queue:
            if key not in seen:
                seen.add(key)
                if name in self.frames[key].roles:
                    return self.frames[key].roles[name]
                queue.extend(self.parents.get(key, ()))
        return None

    def catalog(self):
        """Return namespaced JSON Schema binding fragments and terminal metadata."""
        result = {}
        for frame in self.frames.values():
            metadata = {
                name: {"core": role.is_core, **asdict(role)} for name, role in frame.roles.items()
            }
            binding = {
                "type": "object",
                "properties": {"role": {"enum": list(metadata)}},
                "required": ["role"],
            }
            body = {
                "description": frame.description or frame.name,
                "coined_by": "Berkeley FrameNet 1.7",
                "schema": {
                    "type": "object",
                    "properties": {"bindings": {"type": "array", "items": binding}},
                    "x-framenet-terminals": metadata,
                    "x-framenet-core-sets": frame.core_sets,
                    "x-sem-types": frame.sem_types,
                },
            }
            result[frame.type_id] = {**body, "revision": _hash(body)}
        return result

    @property
    def digest(self):
        """Return SHA-256 over compact sorted-key UTF-8 catalog JSON."""
        return _hash(self.catalog())


def _description(node):
    definition = node.findtext("{*}definition", "").split("<ex>", 1)[0]
    return " ".join(re.sub("<[^>]+>", "", definition).split())


def _members(node, element):
    return tuple(child.attrib["name"] for child in node.findall("{*}" + element))


def _spec(node):
    elements = {}
    for item in node.findall("{*}FE"):
        name = item.attrib["name"]
        elements[name] = Role(
            name,
            item.attrib["coreType"],
            _members(item, "semType"),
            _members(item, "requiresFE"),
            _members(item, "excludesFE"),
            _description(item),
        )
    sets = tuple(_members(group, "memberFE") for group in node.findall("{*}FEcoreSet"))
    return FrameType(
        node.attrib["name"], elements, sets, _description(node), _members(node, "semType")
    )


def load_registry(archive: str | Path) -> Registry:
    """Build all indexes from a pinned, caller-supplied zip without network access."""
    with open_archive(archive) as release:

        def xml(path):
            return ElementTree.fromstring(release.read("framenet_v17/" + path))

        senses = {
            lu.attrib["ID"]: (lu.attrib["name"], lu.attrib["frameName"])
            for lu in xml("luIndex.xml").findall("{*}lu")
        }
        surface = defaultdict(set)
        for entry in xml("miscXML/lexeme_to_wordformR1.7.xml"):
            key = entry.attrib["Name"], entry.attrib["POS"]
            surface[key].update(item.text for item in entry if item.text)
        frames, forms = {}, {}
        mapping = defaultdict(set)
        for filename in sorted(release.namelist()):
            if not re.fullmatch(r"framenet_v17/frame/[^/]+\.xml", filename):
                continue
            node = ElementTree.fromstring(release.read(filename))
            spec = _spec(node)
            frames[spec.name] = spec
            for lu in node.findall("{*}lexUnit"):
                # Frame XML also lists problem senses outside the official LU index.
                if lu.attrib["ID"] not in senses:
                    continue
                sense = (lu.attrib["name"], spec.name)
                if sense != senses.pop(lu.attrib["ID"]):
                    raise ValueError(f"inconsistent lexical unit {sense}")
                mapping[sense[0]].add(spec.name)
                variants = []
                for item in sorted(lu.findall("{*}lexeme"), key=lambda x: int(x.attrib["order"])):
                    lemma = item.attrib["name"]
                    variants.append(tuple(sorted(surface[lemma, item.attrib["POS"]] | {lemma})))
                forms[sense] = tuple(variants)
        if senses:
            raise ValueError("unresolved lexical unit IDs")

        links = tuple(
            Relation(
                kind.attrib["name"],
                pair.attrib["subFrameName"],
                pair.attrib["superFrameName"],
                tuple((fe.attrib["subFEName"], fe.attrib["superFEName"]) for fe in pair),
            )
            for kind in xml("frRelation.xml")
            for pair in kind
        )
        hierarchy = {
            sem.attrib["name"]: tuple(
                s.attrib["superTypeName"] for s in sem.findall("{*}superType")
            )
            for sem in xml("semTypes.xml")
        }
        registry = Registry(
            frames, {k: tuple(sorted(v)) for k, v in mapping.items()}, links, hierarchy, forms
        )
        if registry.digest != CATALOG_SHA256:
            raise ValueError("unexpected FrameNet terminal catalog")
        return registry
