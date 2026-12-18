# frame_semantic_grounding

Unofficial. Not affiliated with or endorsed by the FrameNet project at ICSI Berkeley.

| Module | Responsibility |
| --- | --- |
| `__init__` | Public entry points with lazy optional dependencies |
| `registry` | Verify a local 1.7 archive, index frame elements, relations and lexical senses, emit binding schemas |
| `candidates` | Match contiguous lexical units at original character positions |
| `grounding` | Align exact quotes and check source-pinned FAR against the registry |
| `fst` | Verify local weights and record constrained choices, alternative beams and diagnostics |
| `structured` | Build requests from supplied schemas and validate saved responses locally |
