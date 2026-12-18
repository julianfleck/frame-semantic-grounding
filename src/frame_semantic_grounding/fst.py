"""Constrained inference with local Frame Semantic Transformer or recorded task outputs."""

import hashlib
import math
import os
from importlib.metadata import version
from pathlib import Path

from frame_annotation_records import Source

from .grounding import validate_extraction
from .registry import Registry

# The upstream v0.2.0 base snapshot identifies LFS objects by SHA-256
# and ordinary metadata files by their Git blob IDs.
MODEL_REVISION = "1bec94a380e67b6275a4d23887e596354a0640ab"
MODEL_FILES = {
    "pytorch_model.bin": "61b52d2f3f6c43718a842d69d51566fe5f34135694f3766a38b086ca1a8d4cd9",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "config.json": "56a555aa4fa4758c9ef72844bdf9665c7ecd9f56",
    "special_tokens_map.json": "2c19eb6e3b583f52d34b903b5978d3d30b6b7682",
    "tokenizer_config.json": "050570295f4ea99cec604eb1cc5e7a66d64de8a7",
}
DECODE = {
    "num_beams": 5,
    "num_return_sequences": 5,
    "do_sample": False,
    "early_stopping": True,
    "repetition_penalty": 2.5,
    "length_penalty": 1.0,
    "max_length": 512,
}


def verify_snapshot(directory: Path) -> dict[str, str]:
    """Check all local assets before loading and return their individual SHA-256s."""
    unexpected = set(os.listdir(directory)).difference(MODEL_FILES, {"README.md", ".gitattributes"})
    if unexpected:
        raise ValueError(f"unverified snapshot contents {sorted(unexpected)}")
    hashes = {}
    for filename, pin in MODEL_FILES.items():
        path = directory / filename
        if len(pin) == 40:
            body = path.read_bytes()
            git_object = b"blob %d\0" % len(body) + body
            actual = hashlib.sha1(git_object).hexdigest()
            hashes[filename] = hashlib.sha256(body).hexdigest()
        else:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            hashes[filename] = actual
        if actual != pin:
            raise ValueError(f"wrong FST asset hash for {filename}")
    return hashes


class LocalFST:
    """Load verified T5-base weights on an explicit opt-in, without network lookups."""

    def __init__(self, directory: Path, *, live=False, device="cuda"):
        if not live:
            raise PermissionError("local model execution requires live=True")
        directory = Path(directory)
        hashes = verify_snapshot(directory)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        from frame_semantic_transformer.data import data_utils
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        torch.use_deterministic_algorithms(True)
        torch.manual_seed(0)
        self._torch = torch
        self._utils = data_utils
        self._last_text = None
        self.tokenizer = T5Tokenizer.from_pretrained(
            directory, local_files_only=True, legacy=False, model_max_length=512
        )
        self.model = (
            T5ForConditionalGeneration.from_pretrained(
                directory,
                local_files_only=True,
                use_safetensors=False,
                weights_only=True,
                attn_implementation="eager",
            )
            .eval()
            .to(device)
        )
        self.version = f"0.1.0+fst.{MODEL_REVISION}.{hashes['pytorch_model.bin']}"
        self.manifest = {
            "checkpoint": "chanind/frame-semantic-transformer-base",
            "revision": MODEL_REVISION,
            "sha256": hashes,
            "decode": DECODE,
            "device": device,
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "cuda": torch.version.cuda,
            "seed": 0,
            "attention": "eager",
            "accelerator": torch.cuda.get_device_name(device)
            if str(device).startswith("cuda")
            else None,
            "versions": {
                dep: version(dep)
                for dep in (
                    "transformers",
                    "frame-semantic-transformer",
                    "tokenizers",
                    "sentencepiece",
                    "protobuf",
                )
            },
        }

    def _encode(self, prompt):
        batch = self.tokenizer(prompt, truncation=False, return_tensors="pt")
        if batch.input_ids.shape[1] > 512:
            raise ValueError("FST input including task prefix exceeds 512 tokens")
        return batch.to(self.model.device)

    def _generate(self, prompt):
        with self._torch.inference_mode():
            output = self.model.generate(
                **self._encode(prompt),
                **DECODE,
                output_scores=True,
                return_dict_in_generate=True,
            )
            if not (output.sequences == self.tokenizer.eos_token_id).any(dim=1).all().item():
                raise ValueError("incomplete FST generation at token limit")
            raw = self.tokenizer.batch_decode(
                output.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )
            relative = output.sequences_scores.softmax(dim=0).tolist()
            return list(zip(raw, relative, strict=True))

    def triggers(self, text):
        """Return marked-text beams and trigger starts, reusing one sentence's result."""
        if self._last_text != text:
            self._last_triggers = [
                {"raw": raw, "score": score, "starts": self._utils.marked_string_to_locs(text, raw)}
                for raw, score in self._generate("TRIGGER: " + text)
            ]
            self._last_text = text
        return self._last_triggers

    def _marked(self, text, start):
        return self._utils.standardize_punct(text[:start] + "*" + text[start:])

    def frames(self, text, start, choices):
        """Enumerate legal labels, scoring each fixed sequence by mean log likelihood."""
        torch = self._torch
        with torch.inference_mode():
            prompt = f"FRAME {' '.join(choices)} : {self._marked(text, start)}"
            encoded = self._encode(prompt)
            outputs = self.tokenizer(
                list(choices), padding=True, truncation=False, return_tensors="pt"
            ).to(self.model.device)
            if outputs.input_ids.shape[1] > 512:
                raise ValueError("FST frame label exceeds 512 tokens")
            labels = outputs.input_ids.masked_fill(outputs.attention_mask == 0, -100)
            inputs = {k: v.repeat(len(choices), 1) for k, v in encoded.items()}
            logits = self.model(**inputs, labels=labels, use_cache=False).logits
            nll = torch.nn.functional.cross_entropy(logits.movedim(2, 1), labels, reduction="none")
            mean_logp = -nll.sum(1) / outputs.attention_mask.sum(1)
            return list(zip(choices, mean_logp.softmax(0).tolist(), strict=True))

    def arguments(self, text, start, frame):
        """Generate ARGS beams with only this frame's elements in the prompt."""
        roles = sorted(frame.roles, key=lambda r: frame.roles[r].core_type != "Core")
        prompt = f"ARGS {frame.name} | {' '.join(roles)} : {self._marked(text, start)}"
        return self._generate(prompt)


def _rank(pairs):
    if not pairs or any(not 0 <= score <= 1 or not math.isfinite(score) for _, score in pairs):
        raise ValueError("expected at least one beam with finite scores in [0,1]")
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)


def _parse(frame, beams):
    normalize = {name.lower().replace("_", ""): name for name in frame.roles}
    parsed = []
    for raw, score in _rank(beams):
        assignments, errors = [], []
        for element in raw.split("|") if raw.strip() else ():
            key, _, value = element.partition("=")
            name = normalize.get(key.strip().lower().replace("_", ""))
            if not name or not value.strip():
                errors.append(element)
            else:
                assignments.append({"role": name, "text": value.strip(), "score": score})
        parsed.append({"raw": raw, "score": score, "rejected": errors, "roles": assignments})
    # Prefer the highest scoring wholly legal beam (including a genuine
    # empty response). Salvage one partial beam only when none is legal.
    complete = [i for i, b in enumerate(parsed) if not b["rejected"]]
    partial = [i for i, b in enumerate(parsed) if b["roles"]]
    chosen = (complete or partial or [0])[0]
    return {"selected": chosen, "beams": parsed}


def annotate(
    source: Source, spans, candidates, registry: Registry, model, *, occurrence="0"
) -> tuple[dict, dict]:
    """Return a constrained FAR and a trace of task-local beams for one lexical hit.

    Pass half-open Unicode intervals and bare frame names. Trigger marking runs
    once per sentence in LocalFST. No unsupported frame is sent to ARGS.
    """
    if not spans:
        raise ValueError("missing target")
    for pair in spans:
        source.anchor(pair)
    names = tuple(sorted(set(candidates)))
    if not set(names).issubset(registry.frames):
        raise ValueError("unknown candidate frame")
    choices = (*names, "NO_FRAME", "UNKNOWN_FRAME")
    triggers = model.triggers(source.text)
    start = next((lo for lo, _ in spans if lo in triggers[0]["starts"]), None)
    if start is None:
        beams = [("NO_FRAME", triggers[0]["score"])]
    else:
        beams = _rank(model.frames(source.text, start, choices))

    scores = dict.fromkeys(choices, 0.0)
    for proposal, value in beams:
        if proposal in scores:
            scores[proposal] = max(scores[proposal], value)
    decision = next((key for key, _ in beams if key in scores), "UNKNOWN_FRAME")
    roles, arguments = [], None
    if decision in names:
        spec = registry.frames[decision]
        arguments = _parse(spec, model.arguments(source.text, start, spec))
        roles = arguments["beams"][arguments["selected"]]["roles"]

    prediction = {
        "frame": decision,
        "score": scores[decision],
        "roles": roles,
        "alternatives": [
            {"decision": label, "score": value}
            for label, value in scores.items()
            if label != decision
        ],
    }
    record, issues = validate_extraction(
        source,
        spans,
        names,
        prediction,
        registry,
        component="fst-constrained",
        version=model.version,
        occurrence=occurrence,
    )
    return record, {
        "id": record["id"],
        "target_start": start,
        "triggers": triggers,
        "frames": beams,
        "decision": decision,
        "arguments": arguments,
        "diagnostics": issues,
    }
