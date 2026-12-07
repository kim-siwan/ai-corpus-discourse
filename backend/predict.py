"""Sentence-type predictions: fact / policy / testimony / value.

Loads one trained model once, when the server starts, and labels each
sentence of a text. Which model is chosen with the RFI_MODEL environment
variable:

    ft-tapt  (default, HW4) MiniLM adapted to RFI text by masked-word training
             (training/tapt.py), then fine-tuned end to end on CDCP
             (training/hw4_finetune.py). Weights: training/artifacts_hw4/ft_tapt_seed0/
             (a copy of training/runs/hw4/ft_tapt_seed0) -- the seed with the lowest
             CDCP dev loss of the six HW3/HW4 runs.
    hw2      frozen MiniLM + the MLP from training/artifacts/ (HW2)

    RFI_MODEL=hw2 training/.venv/bin/uvicorn app:app --app-dir backend --port 8000

Endpoints:

    POST /predict                      {"text": "..."}  -> any pasted text
    GET  /predict/segment/{segment_id}                  -> one RFI paragraph
    GET  /predict/document/{doc_id}                     -> every paragraph of one submission
    GET  /predict/status                                -> can this server predict?

Offsets are code points into the text that was sent (or into the paragraph,
for a segment) — the same convention as the annotations table, so a
prediction can sit beside a hand-coded tag.

The model needs torch and sentence-transformers, which live in
training/.venv, so run the server from there to get predictions:

    training/.venv/bin/uvicorn app:app --app-dir backend --reload --port 8000

Started from backend/.venv instead, everything from HW1 works as before and
these two endpoints answer 503.

Predictions on RFI text are unvalidated: the networks were trained on CDCP,
citizen comments on a CFPB rule, not on organizational submissions.
"""

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "training" / "artifacts"
FT_TAPT_RUN = ROOT / "training" / "artifacts_hw4" / "ft_tapt_seed0"
SEGMENTS = ROOT / "pipeline" / "data" / "segments.json"
FULLTEXT = ROOT / "pipeline" / "data" / "fulltext"

MODELS = {
    "hw2": {
        "name": "minilm-mlp",
        "scheme": "cdcp-pred-v1",
        "coder": "model:minilm-mlp",
        "trained_on": "CDCP (citizen comments, CFPB debt-collection rule)",
        "validated_on_rfi": False,
    },
    "ft-tapt": {
        "name": "minilm-tapt-ft",
        "scheme": "cdcp-pred-v2",
        "coder": "model:minilm-tapt-ft",
        "trained_on": "CDCP (citizen comments, CFPB debt-collection rule); "
                      "encoder first adapted to unlabeled RFI text (pool documents only)",
        "validated_on_rfi": False,
    },
}
MODEL_KEY = os.environ.get("RFI_MODEL", "ft-tapt")
if MODEL_KEY not in MODELS:
    raise SystemExit(f"RFI_MODEL must be one of {sorted(MODELS)}, not {MODEL_KEY!r}")
MODEL_INFO = MODELS[MODEL_KEY]


class _Base:
    """What both models share: sentences in, one label + probabilities per sentence out.
    A subclass sets self.labels and implements predict_proba(texts) -> (n, 4) array."""

    def predict(self, text: str) -> dict:
        return {"model": MODEL_INFO, **self.predict_many([text])[0]}

    def predict_many(self, texts: list[str]) -> list[dict]:
        """Several texts — e.g. every paragraph of a document — in one encoder
        pass, which is much faster than one call per paragraph. Offsets in
        each result point into its own text."""
        spans = [split_sentences(t) for t in texts]
        inputs = [model_text(t[start:end]) for t, sp in zip(texts, spans) for start, end in sp]
        probs = self.predict_proba(inputs).tolist() if inputs else []

        out, k = [], 0
        for text, sp in zip(texts, spans):
            sentences = []
            for start, end in sp:
                p = probs[k]
                k += 1
                best = max(range(len(self.labels)), key=lambda i: p[i])
                sentences.append({
                    "start": start, "end": end, "text": text[start:end],
                    "label": self.labels[best],
                    "probs": {label: round(v, 4) for label, v in zip(self.labels, p)},
                })
            found = {s["label"] for s in sentences}
            out.append({
                "sentences": sentences,
                "labels": [label for label in self.labels if label in found],  # fixed order
                "contains_demand": "policy" in found,
            })
        return out


class Predictor(_Base):
    """HW2: the frozen encoder and the trained MLP, loaded together so they cannot drift apart."""

    def __init__(self, artifacts: Path):
        import torch
        from sentence_transformers import SentenceTransformer

        # The network class comes from training/, not from a copy, so the
        # shape served here is the shape that was trained.
        sys.path.insert(0, str(artifacts.parent))
        from model import SentenceTypeMLP

        label_map = json.loads((artifacts / "label_map.json").read_text())
        config = json.loads((artifacts / "config.json").read_text())
        self.labels = label_map["labels"]
        self.model = SentenceTypeMLP(in_dim=label_map["input_dim"], hidden=config["hidden"],
                                     n_classes=len(self.labels), activation=config["activation"],
                                     dropout=config["dropout"])
        self.model.load_state_dict(torch.load(artifacts / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self.encoder = SentenceTransformer(label_map["encoder_model"], device="cpu")
        self.torch = torch

    def predict_proba(self, texts: list[str], batch_size: int = 64):
        # Same encoder and normalization as in training (embed.py).
        X = self.encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return self.model.predict_proba(self.torch.from_numpy(X)).numpy()


class FineTunePredictor(_Base):
    """HW4: encoder and classifier head trained together (training/finetune.py),
    so the whole network comes from one model.pt."""

    def __init__(self, run_dir: Path):
        import torch

        sys.path.insert(0, str(ROOT / "training"))
        from cdcp import LABELS
        from finetune import ENCODER_MODEL, FineTuneModel

        config = json.loads((run_dir / "config.json").read_text())
        # model.pt holds every weight, encoder included, so the encoder is built
        # from the base MiniLM (same shape, same tokenizer) and then overwritten.
        # Serving does not need the TAPT checkpoint folder itself.
        config["encoder_path"] = ENCODER_MODEL
        self.labels = LABELS
        self.model = FineTuneModel(config)
        self.model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    def predict_proba(self, texts: list[str], batch_size: int = 64):
        return self.model.predict_proba(texts, batch_size)


# ---------------------------------------------------------------- sentences

_segmenter = None


def split_sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) code-point offsets of each sentence in `text`.

    pdftotext leaves the PDF's line breaks inside sentences, and pysbd treats
    a newline as a boundary. So pysbd reads a copy in which every whitespace
    character is replaced by one space. The copy has the same length as the
    original, so an offset found in it is valid in the original too.

    Offsets come from finding each sentence in the copy, left to right, rather
    than from pysbd's own char_span, which can misplace repeated sentences.
    """
    global _segmenter
    if _segmenter is None:
        import pysbd
        _segmenter = pysbd.Segmenter(language="en", clean=False)

    flat = re.sub(r"\s", " ", text)
    spans, cursor = [], 0
    for piece in _segmenter.segment(flat):
        piece = piece.strip()
        if not piece:
            continue
        at = flat.find(piece, cursor)
        if at < 0:  # pysbd changed the text; skip it rather than guess an offset
            continue
        spans.append((at, at + len(piece)))
        cursor = at + len(piece)
    return spans


def model_text(sentence: str) -> str:
    """What the encoder sees: a word broken across lines joined again
    ("regu-\\nlation" -> "regulation", as the viewer hides that hyphen), and
    every run of whitespace collapsed to one space. Offsets are not affected:
    they always point into the original."""
    sentence = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", sentence)
    return " ".join(sentence.split())


# ---------------------------------------------------------------- loading


def _load() -> tuple[_Base | None, str | None]:
    try:
        return (Predictor(ARTIFACTS) if MODEL_KEY == "hw2" else FineTunePredictor(FT_TAPT_RUN)), None
    except ImportError as e:
        return None, f"prediction needs training/.venv ({e.name} is not installed here)"
    except FileNotFoundError as e:
        return None, f"no trained model: {e.filename} is missing"


# Once, when the server imports this module at startup.
predictor, unavailable = _load()


def _require() -> _Base:
    if predictor is None:
        raise HTTPException(503, unavailable)
    return predictor


@lru_cache(maxsize=1)
def _segments() -> dict[str, dict]:
    """segment_id -> paragraph record. 31,384 entries, read on first use."""
    return {s["segment_id"]: s for s in json.loads(SEGMENTS.read_text())}


@lru_cache(maxsize=1)
def _segments_by_doc() -> dict[str, list[dict]]:
    """doc_id -> its paragraph records, in document order."""
    by_doc = {}
    for seg in _segments().values():
        by_doc.setdefault(seg["doc_id"], []).append(seg)
    for segs in by_doc.values():
        segs.sort(key=lambda s: s["char_offset_in_doc"])
    return by_doc


def _corpus_ready() -> None:
    if not SEGMENTS.exists() or not FULLTEXT.exists():
        raise HTTPException(503, "no corpus data on this machine")


# ---------------------------------------------------------------- endpoints

router = APIRouter()


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


@router.get("/predict/status")
def predict_status() -> dict:
    """Whether this server can predict. /health answers from either environment; this tells them apart."""
    return {"available": predictor is not None, "reason": unavailable, "model": MODEL_INFO}


@router.post("/predict")
def predict_text(body: PredictRequest) -> dict:
    return _require().predict(body.text)


@router.get("/predict/segment/{segment_id}")
def predict_segment(segment_id: str) -> dict:
    p = _require()
    _corpus_ready()
    seg = _segments().get(segment_id)
    if seg is None:
        raise HTTPException(404, f"unknown segment_id {segment_id!r}")
    doc = (FULLTEXT / f"{seg['doc_id']}.txt").read_text(encoding="utf-8")
    paragraph = doc[seg["char_offset_in_doc"]:seg["char_end_in_doc"]]
    return {"segment_id": segment_id, "doc_id": seg["doc_id"], **p.predict(paragraph)}


@router.get("/predict/document/{doc_id}")
def predict_document(doc_id: str) -> dict:
    """Every paragraph of one submission, in one pass. Offsets are per paragraph."""
    p = _require()
    _corpus_ready()
    segs = _segments_by_doc().get(doc_id)
    if segs is None:
        raise HTTPException(404, f"unknown doc_id {doc_id!r}")
    doc = (FULLTEXT / f"{doc_id}.txt").read_text(encoding="utf-8")
    results = p.predict_many([doc[s["char_offset_in_doc"]:s["char_end_in_doc"]] for s in segs])
    return {
        "doc_id": doc_id,
        "model": MODEL_INFO,
        "n_sentences": sum(len(r["sentences"]) for r in results),
        "segments": {s["segment_id"]: r for s, r in zip(segs, results)},
    }
