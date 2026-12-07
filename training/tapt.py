"""HW4: task-adaptive pre-training (TAPT) of MiniLM on RFI text.

Idea (Gururangan et al., ACL 2020, "Don't Stop Pretraining"): before the
classifier is trained on CDCP (citizen comments), let the encoder keep doing
its pre-training job -- guessing masked-out words -- on unlabeled text from
the corpus it will be used on (organizational RFI submissions). Then fine-tune
exactly as HW3's FT-all. If the CDCP -> RFI shift is partly a vocabulary /
register shift, the adapted encoder should transfer better.

    RFI sentences (pool documents only; eval documents never seen)
      -> mask 15% of tokens -> MiniLM -> MLM head -> predict the masked tokens
    save the MiniLM body -> finetune.py with {"encoder_path": <saved folder>}

all-MiniLM-L6-v2 is distributed as a sentence encoder: its MLM head is not in
the checkpoint. The output matrix is tied to the input word embeddings (that
part exists); the transform layer (dense + LayerNorm) and the output bias are
new. So training runs in two stages:

    stage A  head warm-up   encoder (incl. the tied word embeddings) frozen;
                            only the new transform + bias learn
    stage B  TAPT           every weight learns, small lr, one epoch

Settings were fixed before the first run and are not tuned on RFI data:
stage A 300 steps at lr 1e-3; stage B 1 epoch at lr 5e-5 with 6% linear warmup
and linear decay; AdamW, weight decay 0.01; batch 32; max 128 tokens
(RFI p99 = 114); masking 15% (BERT's 80/10/10 rule). 1,000 pool sentences are
held out to watch the MLM loss (fixed masks). Which encoder is finally used is
decided on CDCP dev, never on the RFI evaluation sample.

Run:
    training/.venv/bin/python training/tapt.py --limit 5000 --name tapt_smoke   # smoke test
    training/.venv/bin/python training/tapt.py --name tapt                       # full
Writes training/runs/hw4/<name>/encoder/ (gitignored) and tapt_log.json.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from hw4_pilot_sample import PRED, SPLIT, model_text

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "training" / "runs" / "hw4"
BASE = "sentence-transformers/all-MiniLM-L6-v2"

SETTINGS = {
    "seed": 0, "batch_size": 32, "max_length": 128, "mlm_probability": 0.15,
    "head_steps": 300, "head_lr": 1e-3,
    "epochs": 1, "lr": 5e-5, "warmup_fraction": 0.06, "weight_decay": 0.01,
    "n_monitor": 1000,
}


def pool_sentences() -> list[str]:
    pool = set(json.loads(SPLIT.read_text())["pool"])
    out = []
    with PRED.open() as f:
        for line in f:
            r = json.loads(line)
            if r["doc_id"] in pool:
                t = model_text(r["quote"])
                if len(t.split()) >= 4:
                    out.append(t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: use only n training sentences")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    cfg = {**SETTINGS, "limit": args.limit, "device": args.device, "base": BASE}

    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

    out_dir = RUNS / args.name
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose another --name")
    device = torch.device(args.device)
    t0 = time.time()

    # [1] Initialize -------------------------------------------------------
    texts = pool_sentences()
    rng = random.Random(cfg["seed"])
    rng.shuffle(texts)
    monitor, train = texts[:cfg["n_monitor"]], texts[cfg["n_monitor"]:]
    if args.limit:
        train = train[:args.limit]

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForMaskedLM.from_pretrained(BASE).to(device)
    collator = DataCollatorForLanguageModeling(tok, mlm_probability=cfg["mlm_probability"])
    bert, head = model.bert, model.cls.predictions
    assert head.decoder.weight is bert.embeddings.word_embeddings.weight, "expected tied output matrix"

    def batches(sents, shuffle_seed=None):
        idx = list(range(len(sents)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(idx)
        for s in range(0, len(idx), cfg["batch_size"]):
            enc = [tok(sents[i], truncation=True, max_length=cfg["max_length"]) for i in idx[s:s + cfg["batch_size"]]]
            yield {k: v.to(device) for k, v in collator(enc).items()}   # masks drawn here

    # fixed masks for the monitor set, drawn once
    torch.manual_seed(12345)
    monitor_batches = [{k: v.cpu() for k, v in b.items()} for b in batches(monitor)]

    @torch.no_grad()
    def monitor_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        for b in monitor_batches:
            b = {k: v.to(device) for k, v in b.items()}
            k = int((b["labels"] != -100).sum())
            tot += model(**b).loss.item() * k
            n += k
        return tot / n

    torch.manual_seed(cfg["seed"])
    log = {"config": cfg, "n_pool_sentences": len(texts), "n_train": len(train), "n_monitor": len(monitor),
           "monitor_loss": {"start": monitor_loss()}}
    print(f"train {len(train)} sentences, monitor {len(monitor)}; monitor MLM loss at start "
          f"{log['monitor_loss']['start']:.3f}")

    # ---- stage A: head warm-up, encoder frozen --------------------------------
    for p in bert.parameters():
        p.requires_grad = False          # also freezes the tied output matrix
    new_params = [p for n_, p in head.named_parameters() if p.requires_grad]
    snap = {"word_emb": bert.embeddings.word_embeddings.weight.detach().clone(),
            "layer0_q": bert.encoder.layer[0].attention.self.query.weight.detach().clone(),
            "transform": head.transform.dense.weight.detach().clone()}
    opt = torch.optim.AdamW(new_params, lr=cfg["head_lr"], weight_decay=cfg["weight_decay"])
    model.train()
    bert.eval()                          # frozen part: no dropout
    step, ta = 0, time.time()
    while step < cfg["head_steps"]:
        for b in batches(train, shuffle_seed=step):
            loss = model(**b).loss       # [2] forward + [3] loss on masked tokens only
            opt.zero_grad()
            loss.backward()              # [4-5] gradients reach only the new head weights
            opt.step()                   # [6] update
            step += 1
            if step >= cfg["head_steps"]:
                break
    with torch.no_grad():
        checks = {
            "max_abs_change_word_embeddings": float((bert.embeddings.word_embeddings.weight - snap["word_emb"]).abs().max()),
            "max_abs_change_layer0_query": float((bert.encoder.layer[0].attention.self.query.weight - snap["layer0_q"]).abs().max()),
            "max_abs_change_head_transform": float((head.transform.dense.weight - snap["transform"]).abs().max()),
            "n_trainable_stage_A": sum(p.numel() for p in new_params),
        }
    log["checks_after_stage_A"] = checks
    log["monitor_loss"]["after_stage_A"] = monitor_loss()
    log["seconds_stage_A"] = round(time.time() - ta, 1)
    print("stage A checks:", log["checks_after_stage_A"])
    print(f"monitor MLM loss after stage A {log['monitor_loss']['after_stage_A']:.3f} ({log['seconds_stage_A']} s)")
    assert log["checks_after_stage_A"]["max_abs_change_word_embeddings"] == 0.0
    assert log["checks_after_stage_A"]["max_abs_change_layer0_query"] == 0.0
    assert log["checks_after_stage_A"]["max_abs_change_head_transform"] > 0.0

    # ---- stage B: TAPT, every weight learns ------------------------------------
    for p in model.parameters():
        p.requires_grad = True
    n_steps = cfg["epochs"] * math.ceil(len(train) / cfg["batch_size"])
    warm = max(1, int(cfg["warmup_fraction"] * n_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (n_steps - s) / (n_steps - warm)))
    model.train()
    tb, step, curve = time.time(), 0, []
    for epoch in range(cfg["epochs"]):
        for b in batches(train, shuffle_seed=1000 + epoch):
            loss = model(**b).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 200 == 0 or step == n_steps:
                curve.append({"step": step, "train_loss": round(loss.item(), 4)})
                print(f"  step {step}/{n_steps}  train MLM loss {loss.item():.3f}  "
                      f"{(time.time() - tb) / 60:.1f} min")
    log["monitor_loss"]["after_stage_B"] = monitor_loss()
    log["seconds_stage_B"] = round(time.time() - tb, 1)
    log["stage_B_steps"] = n_steps
    log["stage_B_curve"] = curve
    print(f"monitor MLM loss after stage B {log['monitor_loss']['after_stage_B']:.3f} ({log['seconds_stage_B']} s)")

    # [7] Save the encoder body (what finetune.py loads) ----------------------
    enc_dir = out_dir / "encoder"
    enc_dir.mkdir(parents=True)
    bert.save_pretrained(enc_dir)
    tok.save_pretrained(enc_dir)
    log["seconds_total"] = round(time.time() - t0, 1)
    (out_dir / "tapt_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {enc_dir}  total {log['seconds_total'] / 60:.1f} min")


if __name__ == "__main__":
    main()
