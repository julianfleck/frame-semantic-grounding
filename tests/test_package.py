"""Enforce standalone import and packaging boundaries."""

import ast
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "Unofficial. Not affiliated with or endorsed by the FrameNet project at ICSI Berkeley."


def test_standalone_imports():
    allowed = sys.stdlib_module_names | {
        "frame_annotation_records",
        "frame_semantic_grounding",
        "torch",
        "transformers",
        "frame_semantic_transformer",
        "jsonschema",
        "referencing",
        "pytest",
    }
    for directory in ["src", "tests"]:
        for path in (ROOT / directory).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module]
                else:
                    continue
                assert all(name.split(".")[0] in allowed for name in names), (path, names)


def test_distribution():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT"
    assert project["dependencies"] == ["frame-annotation-records==0.1.0"]
    assert DISCLAIMER in project["description"]
    for path in [ROOT, ROOT / "tests", ROOT / "src", ROOT / "src/frame_semantic_grounding"]:
        assert DISCLAIMER in (path / "README.md").read_text()
