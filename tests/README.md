# Offline tests

Unofficial. Not affiliated with or endorsed by the FrameNet project at ICSI Berkeley.

Run `python -m pytest` from the package root after installing the test extra.
`conftest.py` provides a small invented vocabulary and a Unicode block.
`test_grounding.py` covers evidence, role constraints and saved responses.
`test_fst.py` replays synthetic beams, including illegal labels and repeated
roles, without loading model weights. `test_package.py` checks import boundaries
and metadata. `test_registry.py` adds an inventory and JSON Schema audit when
`FRAMENET_ZIP` points to the pinned local release.
