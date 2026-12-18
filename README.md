# frame-semantic-grounding

Unofficial. Not affiliated with or endorsed by the FrameNet project at ICSI Berkeley.

Turn a parser decision or a plain extraction into a source-anchored
Frame Annotation Record (FAR).
The toolkit checks frame membership, role constraints and evidence positions.
An exact quote can still name the wrong participant. Assess meaning separately.

## Install from a checkout

Use Python 3.12 or later. Install frame-annotation-records 0.1.0 from its
checkout if it is unavailable in your package index.

```sh
python -m pip install /path/to/frame-annotation-records
python -m pip install '.[test]'
```

Bring your own [FrameNet 1.7 archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/framenet_v17.zip).
The loader reads the NLTK zip in place. It checks SHA-256 before parsing any XML.

| Resource | SHA-256 |
| --- | --- |
| framenet_v17.zip | `22f6aad6fb799ba4dbed0440714e1118442ad7d7345351de37428581284f471c` |
| Binding catalog | `41abf14fa7632efb147b94ecacde1c38b3a09ea134e80929e8d3a464315460a4` |

## Ground a prediction

Set `FRAMENET_ZIP` to the archive path. The following example needs no parser.

```python
import os

from frame_annotation_records import Source
from frame_semantic_grounding import CandidateGenerator, load_registry, validate_extraction

registry = load_registry(os.environ["FRAMENET_ZIP"])
source = Source.from_text("example", "Zoë bought tea and coffee.")
hit = next(c for c in CandidateGenerator(registry).find(source.text) if "buy.v" in c.lus)
prediction = {
    "frame": "Commerce_buy",
    "score": 0.85,
    "roles": {"Buyer": ["Zoë"], "Goods": ["tea", "coffee"]},
}
row, issues = validate_extraction(
    source,
    hit.spans,
    hit.frames,
    prediction,
    registry,
    component="example",
    version="1",
)
assert not issues
assert [source.resolve(b["spans"][0]) for b in row["bindings"]] == ["Zoë", "tea", "coffee"]
```

- `CandidateGenerator.find` retains overlaps, alternative senses and contiguous
  multiword matches using lemmas and attested forms. It does no POS filtering
  or discontinuous matching. Candidate names retain FrameNet spelling.
- Input spans are nonempty half-open Python character intervals within a
  block. FAR stores half-open UTF-8 byte intervals in its pinned checkpoint.
  To pin a distinct occurrence, pass `occurrence` explicitly.
- You can also supply `roles` as a list of assignments, for example
  `[{"role": "Buyer", "spans": [(0, 3)]}]`. Exact quotes require a unique match
  at word boundaries. Identical quotes for one role align in source order
  when their count equals the occurrence count. Otherwise the quote remains
  in `unaligned` with a warning.
- FAR preserves explicit, implicit-resolved, implicit-unresolved,
  constructionally-omitted, unobserved and inapplicable states. Missing core
  roles default to unobserved, or inapplicable if another CoreSet member was
  observed. A missing prediction provides no basis to infer an implicit role.

Use `validate_record(row, source, registry)` to check existing FAR. Malformed
records and invalid anchors raise errors. Diagnostics identify the record
and, where applicable, the binding. Violations include undeclared roles,
missing or conflicting core states, identity links on non-explicit roles,
failed role dependencies and exclusions, and invalid provisional ancestors
or gap references. Inherited roles count. Incompatible supplied semantic
types and unaligned quotes produce warnings. `validate_extraction` marks
violating rows rejected for inspection. Consumers check links across records.

`registry.catalog()` emits namespaced `framenet:` binding fragments with
per-entry revisions. `registry.digest` hashes compact sorted-key UTF-8 JSON.
These fragments describe arrays of bindings. The optional structured adapter
uses the separate quote-list schemas supplied by the caller.

## Optional adapters

### Structured responses

Install `.[structured]`. Supply a mapping of bare frame names to JSON Schemas
from `framenet-schemas` as data. For example, load its `schemas-1.7.json` file.
The request contains source text, target anchors and a one-of schema restricted
to candidates plus `NO_FRAME` and `UNKNOWN_FRAME`. The adapter has no model client.
Use the same trusted request to check a saved response.

```python
import json
from pathlib import Path
from frame_semantic_grounding import ground_response, structured_request

schemas = json.loads(Path("schemas-1.7.json").read_bytes())
request = structured_request(source, hit.spans, hit.frames, schemas)
checked, warnings = ground_response(
    request,
    prediction,
    source,
    registry,
    component="example",
    version="1",
)
assert checked == row and not warnings
```

### Local Frame Semantic Transformer

Install `.[fst]` for live inference. Provide the five model assets listed in
`fst.MODEL_FILES` from the [pinned base checkpoint](https://huggingface.co/chanind/frame-semantic-transformer-base/tree/1bec94a380e67b6275a4d23887e596354a0640ab).
The adapter verifies each file before loading. Run in a dedicated process
because initialization enables offline mode and deterministic Torch settings.

```python
from frame_semantic_grounding import LocalFST, annotate

model = LocalFST(Path("snapshot"), live=True, device="cpu")
record, trace = annotate(source, hit.spans, hit.frames, registry, model)
```

Save `model.manifest` alongside records and traces for checkpoint hashes,
library versions, device and decoding settings. A target absent from the top
trigger beam gets `NO_FRAME`. Otherwise the parser scores each legal frame and
both abstentions by mean token log likelihood, normalized across choices.
The abstention labels are additional choices and scores are uncalibrated.
For arguments the parser prefers the highest scoring beam containing only
the frame's roles. If all beams contain errors it keeps the best beam with
legal assignments, logging invalid elements. Beam scores are task-local.
Inputs over 512 tokens including task prefixes and incomplete generations
raise errors. Supply a shorter pinned source block if needed.

## Tests and license

Run `python -m pytest` for offline tests with synthetic beams. Set
`FRAMENET_ZIP` for the additional inventory and catalog checks. Build locally
with `python -m build` after installing the Python build frontend.

Original code is [MIT licensed](LICENSE). No release data or model assets are
included. FrameNet 1.7 data and definitions are credited to the
[Berkeley FrameNet project](https://framenet.icsi.berkeley.edu/) and licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep attribution
when distributing catalogs derived from the archive.
