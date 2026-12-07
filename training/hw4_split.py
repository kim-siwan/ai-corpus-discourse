"""HW4: fix which RFI documents are held out for evaluation, before anything
else (TAPT, pilots, error analysis) looks at RFI text.

    eval  ~30% of documents  -> the blind RFI test sample is drawn only from here;
                                TAPT never sees these documents
    pool  ~70% of documents  -> TAPT text, coding pilot, development

Split by document, not by sentence, so one organization's wording never sits
on both sides. Stratified by `org_type_official` (docket metadata; IFP fields
are never used), so every respondent type is on both sides in proportion.

Run once:  training/.venv/bin/python training/hw4_split.py
Writes:    training/results/hw4/doc_split.json   (refuses to overwrite)
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "pipeline" / "data"
OUT = ROOT / "training" / "results" / "hw4" / "doc_split.json"

SEED = 4
EVAL_FRACTION = 0.30


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; the split is fixed once. Delete it by hand to redo.")

    docs = {d["doc_id"]: d for d in json.loads((DATA / "documents.json").read_text())}
    with_text = sorted({s["doc_id"] for s in json.loads((DATA / "segments.json").read_text())})

    by_type = defaultdict(list)
    for doc_id in with_text:
        by_type[docs[doc_id]["org_type_official"]].append(doc_id)

    rng = random.Random(SEED)
    eval_ids, counts = [], {}
    for org_type in sorted(by_type):
        ids = sorted(by_type[org_type])
        rng.shuffle(ids)
        k = round(len(ids) * EVAL_FRACTION)
        eval_ids += ids[:k]
        counts[org_type] = {"eval": k, "pool": len(ids) - k}

    eval_set = set(eval_ids)
    split = {
        "seed": SEED,
        "eval_fraction": EVAL_FRACTION,
        "rule": "by document, stratified by org_type_official; documents without paragraphs excluded",
        "n_documents": len(with_text),
        "counts_by_org_type": counts,
        "eval": sorted(eval_set),
        "pool": [d for d in with_text if d not in eval_set],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(split, indent=1))
    print(f"eval {len(split['eval'])} / pool {len(split['pool'])} documents -> {OUT}")
    for t, c in counts.items():
        print(f"  {t:50s} eval {c['eval']:3d}  pool {c['pool']:3d}")


if __name__ == "__main__":
    main()
