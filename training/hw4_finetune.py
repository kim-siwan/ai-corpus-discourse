"""HW4: fine-tune on CDCP with the TAPT encoder, and check HW3's lr grid edge.

    grid  HW3 chose encoder lr 1e-5, the lowest value of its grid. Extend the grid
          downward with the same protocol (FT-all, seed 0, 4 epochs, lowest dev
          loss wins) to see whether the optimum lies below it. Decided before the
          run: whatever this shows, FT-all and FT-TAPT are compared at the same lr
          (1e-5), so that the encoder is the only difference. The grid result is
          reported, not used to retune.
    tapt  FT-all recipe of HW3 unchanged (AdamW, encoder lr 1e-5, head lr 1e-3,
          wd 0.01, warmup 50, patience 3, max 15, CPU), seeds 0-2, only the
          encoder's starting weights differ: training/runs/hw4/<tapt>/encoder.
          Test scored once per seed, at the end.

Run:
    training/.venv/bin/python training/hw4_finetune.py grid
    training/.venv/bin/python training/hw4_finetune.py tapt --encoder training/runs/hw4/tapt/encoder
Writes training/results/hw4/{lr_grid_ext.json, ft_tapt_seed*/}; weights to training/runs/hw4/ft_tapt_seed*/
"""

import argparse
import json
from pathlib import Path

import torch

import finetune as ft

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "training" / "results" / "hw4"
RUNS = ROOT / "training" / "runs" / "hw4"
GRID_EXT = [3e-6, 5e-6]
GRID_EPOCHS = 4
SEEDS = [0, 1, 2]
LR = 1e-5


def jdump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def grid(data) -> None:
    hw3 = json.loads((ROOT / "training" / "results" / "hw3" / "lr_grid.json").read_text())
    runs = [{k: r[k] for k in ("encoder_lr", "min_dev_loss", "at_epoch", "dev_error_at_min",
                               "dev_policy_f1_at_min")} for r in hw3["runs"]]
    for lr in GRID_EXT:
        res = ft.finetune({"mode": "ft_all", "seed": 0, "encoder_lr": lr, "max_epochs": GRID_EPOCHS,
                           "patience": 99}, data, evaluate_test=False)
        best = min(res["history"][1:], key=lambda r: r["dev_loss"])
        runs.append({"encoder_lr": lr, "min_dev_loss": best["dev_loss"], "at_epoch": best["epoch"],
                     "dev_error_at_min": best["dev_error"], "dev_policy_f1_at_min": best["dev_policy_f1"],
                     "history": res["history"], "new_in_hw4": True})
        print(f"lr {lr:g}: min dev loss {best['dev_loss']:.4f} at epoch {best['epoch']}")
    win = min(runs, key=lambda r: r["min_dev_loss"])
    jdump({"rule": hw3["rule"], "hw3_chosen": hw3["chosen_lr"], "extended_with": GRID_EXT,
           "lowest_dev_loss_lr": win["encoder_lr"],
           "note": "reported only; FT-all and FT-TAPT are both run at 1e-5 (decided before this run)",
           "runs": sorted(runs, key=lambda r: r["encoder_lr"])}, OUT / "lr_grid_ext.json")
    print(f"lowest dev loss at lr {win['encoder_lr']:g}")


def tapt(data, encoder: str) -> None:
    for seed in SEEDS:
        name = f"ft_tapt_seed{seed}"
        if (RUNS / name).exists():
            raise SystemExit(f"{RUNS / name} exists")
        res = ft.finetune({"mode": "ft_all", "seed": seed, "encoder_lr": LR, "encoder_path": encoder},
                          data, evaluate_test=True)
        meta = {k: res[k] for k in ["optimizer", "n_parameters_total", "n_parameters_trainable",
                                    "best_epoch", "last_epoch", "stop_reason", "under_trained"]}
        jdump({**res["config"], **meta}, OUT / name / "config.json")
        jdump(res["history"], OUT / name / "history.json")
        jdump({**meta, "train": res["train"], "dev": res["dev"], "test": res["test"]}, OUT / name / "metrics.json")
        (RUNS / name).mkdir(parents=True)
        torch.save(res["model"].state_dict(), RUNS / name / "model.pt")
        jdump(res["config"], RUNS / name / "config.json")
        print(f"{name}: best epoch {res['best_epoch']} ({res['stop_reason']}), dev loss {res['dev']['loss']:.4f} "
              f"err {res['dev']['error']:.3f}; test err {res['test']['error']:.3f} "
              f"macro-F1 {res['test']['macro_f1']:.3f} policy F1 {res['test']['per_class']['policy']['f1']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["grid", "tapt"])
    ap.add_argument("--encoder", default=str(RUNS / "tapt" / "encoder"))
    args = ap.parse_args()
    data = ft.load_splits()
    grid(data) if args.what == "grid" else tapt(data, str(ROOT / args.encoder) if not Path(args.encoder).is_absolute() else args.encoder)


if __name__ == "__main__":
    main()
