"""HW4: score models against Siwan's blind RFI demand coding.

Gold: demand y -> 1, n -> 0, x (unreadable PDF text) -> excluded and counted.
Prediction: the model's argmax is `policy`.

Reported separately (never pooled):
    random  precision / recall / F1, 95% bootstrap CI resampled by document,
            and a paired comparison of every model pair on the same sentences
            (McNemar: sentences only one of the two gets right)
    hard_*  per selection group: how many each model gets right, and the errors.
            Groups were selected with HW2 and FT-all predictions, so they show
            *where* models fail, not which is better.

Models: `hw2` and `ft_all_seed2` probabilities come from the key file. More
models are scored from saved weights with --run NAME=RUN_DIR (a folder with
config.json + model.pt, as written by finetune-based scripts).

Run (pilot, to test the script):
    training/.venv/bin/python training/hw4_score_rfi.py \
        --coded hw4/coding/pilot_30_coded.csv --key hw4/coding/pilot_30_key.json --out-tag pilot
Run (main):
    training/.venv/bin/python training/hw4_score_rfi.py \
        --coded hw4/coding/eval_300_coded.csv --key hw4/coding/eval_300_key.json --out-tag eval \
        --run ft_tapt_seed0=training/runs/hw4/ft_tapt_seed0 ...
Writes training/results/hw4/rfi_score_<tag>.json and .md
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "training" / "results" / "hw4"
LABELS = ["fact", "policy", "testimony", "value"]
N_BOOT = 2000


def prf(gold: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((gold & pred).sum()); fp = int((~gold & pred).sum())
    fn = int((gold & ~pred).sum()); tn = int((~gold & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r, "f1": f}


def boot_ci(gold, pred, docs, seed=0) -> dict:
    """Resample documents (a document's sentences are not independent)."""
    rng = random.Random(seed)
    by_doc = {}
    for i, d in enumerate(docs):
        by_doc.setdefault(d, []).append(i)
    keys = list(by_doc)
    stats = {"precision": [], "recall": [], "f1": []}
    for _ in range(N_BOOT):
        idx = [i for d in (rng.choice(keys) for _ in keys) for i in by_doc[d]]
        m = prf(gold[idx], pred[idx])
        for k in stats:
            if not math.isnan(m[k]):
                stats[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
            for k, v in stats.items() if v}


def mcnemar(gold, a, b) -> dict:
    ca, cb = a == gold, b == gold
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    n = only_a + only_b
    # exact two-sided binomial test, p = 0.5
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return {"only_first_right": only_a, "only_second_right": only_b, "p_exact": round(p, 4)}


def run_probs(run_dir: Path, texts: list[str]) -> list[dict]:
    import torch
    from finetune import FineTuneModel
    cfg = json.loads((run_dir / "config.json").read_text())
    m = FineTuneModel(cfg)
    m.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    return [dict(zip(LABELS, p)) for p in m.predict_proba(texts).round(3).tolist()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coded", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--run", action="append", default=[], help="NAME=RUN_DIR (repeatable)")
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    coded = [r for r in csv.DictReader(open(ROOT / args.coded, encoding="utf-8-sig")) if r["demand"]]
    key = {k["id"]: k for k in json.loads((ROOT / args.key).read_text())["items"]}
    all_ids = sorted(key)
    ids = [r["id"] for r in coded]
    prefix_ok = ids == all_ids[:len(ids)]

    n_x = sum(r["demand"] == "x" for r in coded)
    rows = [r for r in coded if r["demand"] in ("y", "n")]
    models = {"hw2": [key[r["id"]]["hw2"] for r in rows],
              "ft_all_seed2": [key[r["id"]]["ft_all_seed2"] for r in rows]}
    for spec in args.run:
        name, path = spec.split("=", 1)
        models[name] = run_probs(ROOT / path, [r["sentence"] for r in rows])

    gold_all = np.array([r["demand"] == "y" for r in rows])
    unsure = np.array([r["unsure"] == "y" for r in rows])
    stratum = np.array([key[r["id"]]["stratum"] for r in rows])
    docs = [r["segment_id"].split("#")[0] for r in rows]
    pred_all = {m: np.array([max(LABELS, key=p.get) == "policy" for p in ps]) for m, ps in models.items()}

    out = {"coded_file": args.coded, "n_coded": len(coded), "coded_is_prefix": prefix_ok,
           "last_id": ids[-1] if ids else None, "n_x_excluded": n_x,
           "n_unsure": int(unsure.sum()), "random": {}, "random_without_unsure": {},
           "paired_random": {}, "hard": {}}

    r_mask = stratum == "random"
    g = gold_all[r_mask]
    out["random_n"] = int(r_mask.sum()); out["random_n_demand"] = int(g.sum())
    for m, p in pred_all.items():
        out["random"][m] = {**prf(g, p[r_mask]),
                            "ci95": boot_ci(g, p[r_mask], [d for d, k in zip(docs, r_mask) if k])}
        keep = r_mask & ~unsure
        out["random_without_unsure"][m] = prf(gold_all[keep], p[keep])
    names = list(pred_all)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            out["paired_random"][f"{a} vs {b}"] = mcnemar(g, pred_all[a][r_mask], pred_all[b][r_mask])

    for s in sorted(set(stratum) - {"random"}):
        mask = stratum == s
        out["hard"][s] = {"n": int(mask.sum()), "n_demand": int(gold_all[mask].sum()),
                          "correct": {m: int((p[mask] == gold_all[mask]).sum()) for m, p in pred_all.items()}}

    errors = []
    for k, r in enumerate(rows):
        wrong = [m for m in names if pred_all[m][k] != gold_all[k]]
        if wrong:
            errors.append({"id": r["id"], "stratum": stratum[k], "gold": r["demand"],
                           "unsure": bool(unsure[k]), "wrong": wrong,
                           "p_policy": {m: models[m][k]["policy"] for m in names},
                           "sentence": r["sentence"], "note": r["note"]})
    out["errors"] = errors

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"rfi_score_{args.out_tag}.json").write_text(json.dumps(out, indent=1, default=float))
    (out_dir / f"rfi_score_{args.out_tag}.md").write_text(markdown(out, names))
    print(markdown(out, names))


def markdown(o: dict, names: list[str]) -> str:
    f = lambda x: "–" if isinstance(x, float) and math.isnan(x) else f"{x:.2f}"
    L = [f"# RFI demand scoring — {o['coded_file']}", "",
         f"coded {o['n_coded']} (last {o['last_id']}, prefix {'ok' if o['coded_is_prefix'] else 'NOT a prefix'}), "
         f"x excluded {o['n_x_excluded']}, unsure {o['n_unsure']}", "",
         f"## Random sample (n = {o['random_n']}, demands = {o['random_n_demand']})", "",
         "| model | P | R | F1 | F1 95% CI (by document) | TP | FP | FN | F1 without unsure |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in names:
        r, w = o["random"][m], o["random_without_unsure"][m]
        ci = r["ci95"].get("f1", ["–", "–"])
        L.append(f"| {m} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | {ci[0]}–{ci[1]} | "
                 f"{r['tp']} | {r['fp']} | {r['fn']} | {f(w['f1'])} |")
    L += ["", "Paired (random sample): sentences only one model gets right; exact McNemar p.", "",
          "| pair | only first | only second | p |", "|---|---|---|---|"]
    for k, v in o["paired_random"].items():
        L.append(f"| {k} | {v['only_first_right']} | {v['only_second_right']} | {v['p_exact']} |")
    L += ["", "## Hard groups (error analysis only; selected with HW2 / FT-all predictions)", "",
          "| group | n | demands | " + " | ".join(f"{m} right" for m in names) + " |",
          "|---|---|---|" + "---|" * len(names)]
    for s, v in o["hard"].items():
        L.append(f"| {s} | {v['n']} | {v['n_demand']} | " + " | ".join(str(v['correct'][m]) for m in names) + " |")
    L += ["", f"## Errors ({len(o['errors'])} sentences wrong for at least one model)", ""]
    for e in o["errors"]:
        pp = ", ".join(f"{m} {e['p_policy'][m]:.2f}" for m in names)
        L.append(f"- **{e['id']}** [{e['stratum']}] gold {e['gold']}{' (unsure)' if e['unsure'] else ''}; "
                 f"wrong: {', '.join(e['wrong'])}; p_policy {pp} — {e['sentence']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
