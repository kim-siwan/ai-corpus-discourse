"""HW4 main RFI evaluation sample: 300 sentences, coded blind with codebook v1.

Drawn only from the *eval* documents of training/results/hw4/doc_split.json
(held out from TAPT and from the pilot). Two samples, reported separately:

    random  240  uniform over eval sentences with >= 4 words
                 -> overall precision / recall / F1 on the RFI distribution
    hard     60  sentences with should/must/need to/require..., three groups of 20:
                   HW2 says policy, HW3 FT-all (seed 2) does not
                   FT-all says policy, HW2 does not
                   neither says policy
                 -> error analysis; never pooled with `random` into one F1

Units and offsets as in hw4_pilot_sample.py (HW2 serving sentences).

Outputs (refuses to overwrite):
    hw4/coding/eval_300.html      blind coding sheet (y / n / x), works offline, exports CSV
    hw4/coding/eval_300.csv       same items as a plain sheet
    hw4/coding/eval_300_key.json  stratum + model probabilities. Do not open before coding is done.

Run:  training/.venv/bin/python training/hw4_eval_sample.py
"""

import csv
import json
import random

from hw4_pilot_sample import (DATA, DEONTIC, LABELS, OUT, PRED, ROOT, SPLIT, ft_all_probs,
                              model_text, render_html)

SEED = 11
N_RANDOM = 240
N_PER_HARD_GROUP = 20
CODEBOOK = OUT / "codebook_v1.md"


def main() -> None:
    outs = [OUT / "eval_300.html", OUT / "eval_300.csv", OUT / "eval_300_key.json"]
    if any(p.exists() for p in outs):
        raise SystemExit("eval files already exist; not overwriting.")

    eval_docs = set(json.loads(SPLIT.read_text())["eval"])
    rows, n_short = [], 0
    with PRED.open() as f:
        for line in f:
            r = json.loads(line)
            if r["doc_id"] not in eval_docs:
                continue
            if len(model_text(r["quote"]).split()) >= 4:
                rows.append(r)
            else:
                n_short += 1
    rng = random.Random(SEED)

    random_rows = rng.sample(rows, N_RANDOM)
    taken = {r["ann_id"] for r in random_rows}
    deontic = [r for r in rows if r["ann_id"] not in taken and DEONTIC.search(r["quote"])]

    scored = random_rows + deontic
    ft = {r["ann_id"]: p for r, p in zip(scored, ft_all_probs([model_text(r["quote"]) for r in scored]))}

    def ft_policy(r): return LABELS[max(range(4), key=lambda k: ft[r["ann_id"]][k])] == "policy"
    def hw2_policy(r): return r["tag"] == "policy"

    groups = {
        "hard_hw2_only": [r for r in deontic if hw2_policy(r) and not ft_policy(r)],
        "hard_ft_only": [r for r in deontic if ft_policy(r) and not hw2_policy(r)],
        "hard_neither": [r for r in deontic if not ft_policy(r) and not hw2_policy(r)],
    }
    available = {g: len(v) for g, v in groups.items()}
    items = [("random", r) for r in random_rows]
    for g, cands in groups.items():
        items += [(g, r) for r in rng.sample(cands, min(N_PER_HARD_GROUP, len(cands)))]
    rng.shuffle(items)

    segs = {s["segment_id"]: s for s in json.loads((DATA / "segments.json").read_text())}
    texts = {}

    def paragraph(seg_id: str) -> str:
        s = segs[seg_id]
        if s["doc_id"] not in texts:
            texts[s["doc_id"]] = (DATA / "fulltext" / f"{s['doc_id']}.txt").read_text(encoding="utf-8")
        return texts[s["doc_id"]][s["char_offset_in_doc"]:s["char_end_in_doc"]]

    sheet, key = [], []
    for i, (stratum, r) in enumerate(items, 1):
        para = paragraph(r["segment_id"])
        assert para[r["start"]:r["end"]] == r["quote"], r["ann_id"]
        eid = f"E{i:03d}"
        sheet.append({"id": eid, "segment_id": r["segment_id"], "start": r["start"], "end": r["end"],
                      "before": model_text(para[:r["start"]]), "sentence": model_text(r["quote"]),
                      "after": model_text(para[r["end"]:])})
        key.append({"id": eid, "stratum": stratum, "ann_id": r["ann_id"], "doc_id": r["doc_id"],
                    "hw2": {k: r["probs"][k] for k in LABELS},
                    "ft_all_seed2": dict(zip(LABELS, ft[r["ann_id"]]))})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "eval_300.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "segment_id", "start", "end", "sentence", "paragraph",
                    "demand (y/n/x)", "unsure (y)", "note", "seconds"])
        for s in sheet:
            w.writerow([s["id"], s["segment_id"], s["start"], s["end"], s["sentence"],
                        f"{s['before']} [[ {s['sentence']} ]] {s['after']}", "", "", "", ""])
    (OUT / "eval_300_key.json").write_text(json.dumps({
        "note": "Open only after coding is finished.",
        "seed": SEED, "codebook": "codebook_v1.md",
        "n_eval_documents": len(eval_docs), "n_eval_sentences_ge4_words": len(rows),
        "n_eval_sentences_lt4_words_excluded": n_short,
        "n_deontic_candidates": len(deontic), "hard_groups_available": available,
        "items": key}, indent=1))
    (OUT / "eval_300.html").write_text(
        render_html(sheet, CODEBOOK.read_text(encoding="utf-8"), "HW4 RFI evaluation coding (300)",
                    "hw4-eval300-v1", "eval_300_coded.csv"), encoding="utf-8")
    print(f"eval sentences {len(rows)} (+{n_short} short excluded); deontic {len(deontic)}; "
          f"hard available {available}; items {len(items)} -> {OUT}")


if __name__ == "__main__":
    main()
