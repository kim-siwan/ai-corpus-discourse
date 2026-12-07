"""HW4 "Voices" view: submission map and action rings (design: docs/drafts/hw4_voices_design.md).

Two models, two questions:
    is this sentence a demand?      the served model (FT-TAPT seed 0); its labels are
                                    already in training/predictions/cdcp-pred-v2.jsonl
    what is the demand about?       the base sentence encoder all-MiniLM-L6-v2 (not
                                    fine-tuned). The fine-tuned encoder was retrained to
                                    separate sentence *types*, so in its space demands
                                    sit close together whatever their topic.

    demand sentences (tag == policy, >= 4 words)
      -> base MiniLM embedding (unit length)
      -> map:   one dot per submission = mean of its demand embeddings -> t-SNE (cosine)
      -> rings: per action, score(doc) = highest cosine between the action text and one
                of the doc's demand sentences; the 10 highest-scoring docs get a ring,
                with that sentence as the evidence

      -> reading: per submission, its 3 demand sentences closest to its own mean vector
                (what its demands are mostly about) and its 5 nearest submissions by
                cosine of the mean vectors (the embedding space, not the 2-D map)

No clusters and no threshold (Siwan, 2026-12-06): the map shows dots only, and 10 is
the number of rings shown, not a cut-off on similarity.
Respondent type is org_type_official only; IFP fields are never read.

Run:    training/.venv/bin/python training/hw4_voices.py
Writes: viewer/public/voices/voices.json           everything the viewer needs
        training/results/hw4/voices_report.json    settings, checks, all scores
"""

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "pipeline" / "data"
PRED = ROOT / "training" / "predictions" / "cdcp-pred-v2.jsonl"
ACTIONS = ROOT / "hw4" / "actions" / "worker_actions.json"
OUT_VIEWER = ROOT / "viewer" / "public" / "voices" / "voices.json"
OUT_REPORT = ROOT / "training" / "results" / "hw4" / "voices_report.json"

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MIN_WORDS = 4          # same rule as the evaluation sample
N_RINGS = 10
N_REP = 3              # representative demand sentences shown per submission
N_NEIGHBOURS = 5       # nearest submissions offered for comparison
TSNE = {"metric": "cosine", "perplexity": 30, "init": "pca", "random_state": 0}
TRUST_K = 10


def model_text(s: str) -> str:
    """Same normalization as backend/predict.py."""
    s = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", s)
    return " ".join(s.split())


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ENCODER, device="cpu")
    return enc.encode(texts, batch_size=128, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=True)


def project(X: np.ndarray) -> np.ndarray:
    from sklearn.manifold import TSNE as T
    Y = T(n_components=2, **TSNE).fit_transform(X)
    Y = Y - Y.mean(axis=0)
    return Y / np.abs(Y).max()          # into [-1, 1], aspect kept


def main() -> None:
    from scipy.stats import spearmanr
    from sklearn.manifold import trustworthiness

    # ---- inputs
    actions = json.loads(ACTIONS.read_text())
    docs_meta = {d["doc_id"]: d for d in json.loads((DATA / "documents.json").read_text())}
    sents = []                                   # one row per demand sentence
    with PRED.open() as f:
        for line in f:
            r = json.loads(line)
            if r["tag"] != "policy":
                continue
            t = model_text(r["quote"])
            if len(t.split()) < MIN_WORDS:
                continue
            sents.append({"doc_id": r["doc_id"], "segment_id": r["segment_id"], "start": r["start"],
                          "end": r["end"], "quote": r["quote"], "text": t})
    print(f"{len(sents):,} demand sentences")

    # ---- embeddings (sentences and actions in one encoder)
    E = embed([s["text"] for s in sents] + [a["text"] for a in actions["actions"]])
    S, A = E[:len(sents)], E[len(sents):]

    # ---- one vector per submission
    by_doc: dict[str, list[int]] = {}
    for i, s in enumerate(sents):
        by_doc.setdefault(s["doc_id"], []).append(i)
    doc_ids = sorted(by_doc)
    D = np.stack([S[by_doc[d]].mean(axis=0) for d in doc_ids])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    excluded = sorted(set(docs_meta) - set(doc_ids))
    n_policy = {d: len(by_doc[d]) for d in doc_ids}

    # ---- map
    Y = project(D)
    Y2 = project(D)                                   # same seed again: must be identical
    trust = float(trustworthiness(D, Y, n_neighbors=TRUST_K, metric="cosine"))

    # ---- paragraphs: the viewer cuts a sentence's paragraph out of the full text,
    # so every evidence sentence carries its paragraph's offsets in the document
    paragraphs = {s["segment_id"]: s for s in json.loads((DATA / "segments.json").read_text())}

    def paragraph(seg_id: str) -> str:
        s = paragraphs[seg_id]
        doc = (DATA / "fulltext" / f"{s['doc_id']}.txt").read_text(encoding="utf-8")
        return doc[s["char_offset_in_doc"]:s["char_end_in_doc"]]

    def evidence(i: int) -> dict:
        """A demand sentence as the viewer needs it (offsets: code points)."""
        s = sents[i]
        p = paragraphs[s["segment_id"]]
        return {"segment_id": s["segment_id"], "para_index": p["para_index"],
                "p_start": p["char_offset_in_doc"], "p_end": p["char_end_in_doc"],
                "start": s["start"], "end": s["end"], "quote": s["quote"]}

    # ---- reading aids: representative demands and nearest submissions
    reps = {}
    for k, d in enumerate(doc_ids):
        idx = by_doc[d]
        order = sorted(idx, key=lambda i: -float(S[i] @ D[k]))
        reps[d] = [evidence(i) for i in order[:N_REP]]
    DD = D @ D.T
    np.fill_diagonal(DD, -np.inf)
    neighbours = {d: [{"doc_id": doc_ids[m], "sim": round(float(DD[k, m]), 4)}
                      for m in np.argsort(-DD[k])[:N_NEIGHBOURS]]
                  for k, d in enumerate(doc_ids)}

    # ---- rings

    sims = S @ A.T                                    # cosine (unit vectors)
    type_all = Counter(docs_meta[d]["org_type_official"] for d in doc_ids)
    actions_out, checks_actions, all_scores = [], {}, {}
    for j, a in enumerate(actions["actions"]):
        best = {d: max(by_doc[d], key=lambda i: sims[i, j]) for d in doc_ids}
        score = {d: float(sims[best[d], j]) for d in doc_ids}
        ranked = sorted(doc_ids, key=lambda d: -score[d])
        rings = []
        for rank, d in enumerate(ranked[:N_RINGS], 1):
            s = sents[best[d]]
            assert paragraph(s["segment_id"])[s["start"]:s["end"]] == s["quote"], (a["id"], d)
            rings.append({"rank": rank, "doc_id": d, **evidence(best[d]), "score": round(score[d], 4),
                          "n_policy": n_policy[d]})
        actions_out.append({**a, "section": actions["section"], "rings": rings})
        rho, p = spearmanr([n_policy[d] for d in doc_ids], [score[d] for d in doc_ids])
        top = ranked[:N_RINGS]
        checks_actions[a["id"]] = {
            "score_rank1": round(score[ranked[0]], 4), "score_rank10": round(score[ranked[9]], 4),
            "score_median_all_docs": round(float(median(score.values())), 4),
            "spearman_n_policy_vs_score": {"rho": round(float(rho), 3), "p": float(p)},
            "n_policy_median_top10": median(n_policy[d] for d in top),
            "types_top10": dict(Counter(docs_meta[d]["org_type_official"] for d in top)),
        }
        all_scores[a["id"]] = {d: round(score[d], 4) for d in ranked}

    ids = [a["id"] for a in actions["actions"]]
    tops = {a["id"]: {r["doc_id"] for r in a["rings"]} for a in actions_out}
    overlap = {f"{x}-{y}": len(tops[x] & tops[y]) for k, x in enumerate(ids) for y in ids[k + 1:]}

    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {"created": created, "demand_model": "minilm-tapt-ft (training/predictions/cdcp-pred-v2.jsonl, tag policy)",
            "topic_encoder": ENCODER, "min_words": MIN_WORDS,
            "projection": f"t-SNE {TSNE}", "n_rings": N_RINGS,
            "n_docs_plotted": len(doc_ids), "n_demand_sentences": len(sents),
            "excluded_no_demand_sentence": excluded,
            "rule": "ring = the 10 submissions whose closest demand sentence is most similar to the action text"}
    viewer = {
        "meta": meta,
        "types": [t for t, _ in type_all.most_common()],
        "docs": [{"doc_id": d, "org": docs_meta[d]["org"], "type": docs_meta[d]["org_type_official"],
                  "x": round(float(x), 4), "y": round(float(y), 4), "n_policy": n_policy[d],
                  "reps": reps[d], "neighbours": neighbours[d]}
                 for d, (x, y) in zip(doc_ids, Y)],
        "actions": actions_out,
    }
    report = {
        "meta": meta,
        "checks": {
            "offsets_ok": True,      # asserted above for every ring sentence
            "rep_offsets_ok": all(paragraph(r["segment_id"])[r["start"]:r["end"]] == r["quote"]
                                  for d in doc_ids[::25] for r in reps[d]),   # every 25th submission
            "tsne_reproducible": bool(np.allclose(Y, Y2)),
            "trustworthiness_k10": round(trust, 4),
            "n_policy_all_docs": {"median": median(n_policy.values()), "min": min(n_policy.values()),
                                  "max": max(n_policy.values())},
            "types_all_docs": dict(type_all),
            "per_action": checks_actions,
            "top10_overlap_between_actions": overlap,
        },
        "scores_all_docs": all_scores,
    }
    OUT_VIEWER.parent.mkdir(parents=True, exist_ok=True)
    OUT_VIEWER.write_text(json.dumps(viewer, ensure_ascii=False, separators=(",", ":")))
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report["checks"], indent=1, ensure_ascii=False))
    print(f"wrote {OUT_VIEWER.relative_to(ROOT)} ({OUT_VIEWER.stat().st_size // 1024} KB), "
          f"{OUT_REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
