"""HW4 coding pilot: 30 RFI sentences for testing the "demand" coding rule.

Drawn only from the *pool* documents of training/results/hw4/doc_split.json,
so the pilot never touches the held-out evaluation documents. The pilot is
for refining the rule and timing the coding; it is excluded from every final
number.

    random  20  uniform over pool sentences with >= 4 words
    hard    10  sentences with should/must/need to/... where the HW2 model and
                HW3 FT-all (seed 2) disagree on whether it is policy

Units are the HW2 serving sentences (training/predictions/cdcp-pred-v1.jsonl):
same pysbd split, code-point offsets into the paragraph.

Outputs (refuses to overwrite):
    hw4/coding/pilot_30.html      blind coding sheet, works offline; exports CSV
    hw4/coding/pilot_30.csv       same items as a plain sheet (fallback)
    hw4/coding/pilot_30_key.json  stratum + model probabilities. Do not open
                                  before coding is finished.

Run:  training/.venv/bin/python training/hw4_pilot_sample.py
"""

import csv
import html
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

DATA = ROOT / "pipeline" / "data"
SPLIT = ROOT / "training" / "results" / "hw4" / "doc_split.json"
PRED = ROOT / "training" / "predictions" / "cdcp-pred-v1.jsonl"
FT_ALL = ROOT / "training" / "runs" / "hw3" / "ft_all_seed2"
OUT = ROOT / "hw4" / "coding"
CODEBOOK = OUT / "codebook_v0.md"

SEED = 4
N_RANDOM, N_HARD = 20, 10
N_HARD_HW2_ONLY = 3          # at most this many where only HW2 says policy (rare)
N_FT_CANDIDATES = 2500       # deontic candidates scored with FT-all
DEONTIC = re.compile(r"\b(should|must|ought to|needs? to|requires?|required)\b", re.I)
LABELS = ["fact", "policy", "testimony", "value"]


def model_text(s: str) -> str:
    """Identical to backend/predict.py:model_text (what the encoder sees)."""
    s = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", s)
    return " ".join(s.split())


def ft_all_probs(texts: list[str]) -> list[list[float]]:
    import torch
    from finetune import FineTuneModel
    cfg = json.loads((FT_ALL / "config.json").read_text())
    m = FineTuneModel(cfg)
    m.load_state_dict(torch.load(FT_ALL / "model.pt", map_location="cpu", weights_only=True))
    return m.predict_proba(texts).round(3).tolist()


def main() -> None:
    outs = [OUT / "pilot_30.html", OUT / "pilot_30.csv", OUT / "pilot_30_key.json"]
    if any(p.exists() for p in outs):
        raise SystemExit("pilot files already exist; not overwriting.")

    pool = set(json.loads(SPLIT.read_text())["pool"])
    rows = []
    with PRED.open() as f:
        for line in f:
            r = json.loads(line)
            if r["doc_id"] in pool and len(model_text(r["quote"]).split()) >= 4:
                rows.append(r)
    rng = random.Random(SEED)

    # random 20
    random_rows = rng.sample(rows, N_RANDOM)
    taken = {r["ann_id"] for r in random_rows}

    # hard 10: HW2 vs FT-all disagree on policy, among deontic sentences
    deontic = [r for r in rows if r["ann_id"] not in taken and DEONTIC.search(r["quote"])]
    cands = rng.sample(deontic, min(N_FT_CANDIDATES, len(deontic)))
    probs = ft_all_probs([model_text(r["quote"]) for r in random_rows + cands])
    ft = {r["ann_id"]: p for r, p in zip(random_rows + cands, probs)}

    def hw2_policy(r): return r["tag"] == "policy"
    def ft_policy(r): return LABELS[max(range(4), key=lambda k: ft[r["ann_id"]][k])] == "policy"

    hw2_only = [r for r in cands if hw2_policy(r) and not ft_policy(r)]
    ft_only = [r for r in cands if ft_policy(r) and not hw2_policy(r)]
    b = hw2_only[:N_HARD_HW2_ONLY]
    hard_rows = b + ft_only[:N_HARD - len(b)]

    items = [("random", r) for r in random_rows] + [("hard", r) for r in hard_rows]
    rng.shuffle(items)

    segs = {s["segment_id"]: s for s in json.loads((DATA / "segments.json").read_text())}
    fulltext_cache = {}

    def paragraph(seg_id: str) -> str:
        s = segs[seg_id]
        if s["doc_id"] not in fulltext_cache:
            fulltext_cache[s["doc_id"]] = (DATA / "fulltext" / f"{s['doc_id']}.txt").read_text(encoding="utf-8")
        return fulltext_cache[s["doc_id"]][s["char_offset_in_doc"]:s["char_end_in_doc"]]

    sheet, key = [], []
    for i, (stratum, r) in enumerate(items, 1):
        para = paragraph(r["segment_id"])
        assert para[r["start"]:r["end"]] == r["quote"], r["ann_id"]
        pid = f"P{i:02d}"
        sheet.append({
            "id": pid, "segment_id": r["segment_id"], "start": r["start"], "end": r["end"],
            "before": model_text(para[:r["start"]]), "sentence": model_text(r["quote"]),
            "after": model_text(para[r["end"]:]),
        })
        key.append({
            "id": pid, "stratum": stratum, "ann_id": r["ann_id"],
            "hw2": dict(zip(LABELS, [r["probs"][k] for k in LABELS])),
            "ft_all_seed2": dict(zip(LABELS, ft[r["ann_id"]])),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pilot_30.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "segment_id", "start", "end", "sentence", "paragraph",
                    "demand (y/n)", "unsure (y)", "note", "seconds"])
        for s in sheet:
            w.writerow([s["id"], s["segment_id"], s["start"], s["end"], s["sentence"],
                        f"{s['before']} [[ {s['sentence']} ]] {s['after']}", "", "", "", ""])
    (OUT / "pilot_30_key.json").write_text(json.dumps({
        "note": "Open only after coding is finished.",
        "seed": SEED, "n_pool_sentences": len(rows), "n_deontic_candidates_scored": len(cands),
        "hard_rule": f"deontic; HW2 vs FT-all seed 2 disagree on policy; up to {N_HARD_HW2_ONLY} HW2-only, rest FT-all-only",
        "n_hw2_only_available": len(hw2_only), "n_ft_only_available": len(ft_only),
        "items": key}, indent=1))
    codebook = CODEBOOK.read_text(encoding="utf-8") if CODEBOOK.exists() else ""
    (OUT / "pilot_30.html").write_text(render_html(sheet, codebook, "HW4 pilot coding (30)",
                                                    "hw4-pilot30-v1", "pilot_30_coded.csv"), encoding="utf-8")
    print(f"pool sentences {len(rows)}; deontic scored {len(cands)}; "
          f"HW2-only {len(hw2_only)}, FT-all-only {len(ft_only)} -> {OUT}")


def render_html(sheet: list[dict], codebook_md: str, title: str, storage_key: str, csv_name: str) -> str:
    """Blind one-item-at-a-time sheet. Codes: y demand, n not a demand, x cannot judge."""
    data = json.dumps([{k: s[k] for k in ("id", "segment_id", "start", "end", "before", "sentence", "after")}
                       for s in sheet], ensure_ascii=False)
    return (HTML.replace("__DATA__", data.replace("</", "<\\/"))
                .replace("__CODEBOOK__", html.escape(codebook_md))
                .replace("__TITLE__", html.escape(title)).replace("__KEY__", storage_key)
                .replace("__CSV__", csv_name))


HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
 :root { --ink:#1d1d1f; --mute:#6e6e73; --line:#d2d2d7; --hl:#fff3b0; --acc:#0a5bd3; }
 body { font: 17px/1.6 -apple-system, "Apple SD Gothic Neo", sans-serif; color:var(--ink);
        max-width: 760px; margin: 0 auto; padding: 20px; }
 header { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }
 .mute { color: var(--mute); font-size: 14px; }
 .para { border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:16px 0; }
 .para .ctx { color:#555; }
 .para mark { background: var(--hl); padding: 1px 2px; font-weight: 600; color: var(--ink); }
 .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin: 10px 0; }
 button { font: inherit; padding: 8px 16px; border-radius: 8px; border:1px solid var(--line);
          background:#fff; cursor:pointer; }
 button.on { background: var(--acc); color:#fff; border-color: var(--acc); }
 textarea { width:100%; font:inherit; font-size:15px; min-height:60px; border:1px solid var(--line);
            border-radius:8px; padding:8px; box-sizing:border-box; }
 nav { display:flex; flex-wrap:wrap; gap:4px; margin-top: 18px; }
 nav a { font-size:12px; padding:3px 6px; border-radius:5px; border:1px solid var(--line);
         text-decoration:none; color:var(--ink); }
 nav a.done { background:#e8f0fe; } nav a.cur { outline:2px solid var(--acc); }
 details { margin-top: 24px; } pre { white-space: pre-wrap; font-size:14px; background:#f5f5f7;
           padding:12px; border-radius:8px; }
</style></head><body>
<header><h2 id="title">P01</h2><span class="mute" id="progress"></span></header>
<p class="mute">노란 문장 하나만 판정하세요. 문단은 문맥으로만 읽어요.
 단축키: <b>1</b> 요구 · <b>2</b> 비요구 · <b>3</b> 판정 불가(PDF 깨짐) · <b>u</b> 확신 없음 · <b>←/→</b> 이동.
 입력은 이 브라우저에 자동 저장돼요.</p>
<div class="para" id="para"></div>
<div class="row">
 <button id="b-y">1 · 요구</button><button id="b-n">2 · 비요구</button><button id="b-x">3 · 판정 불가</button>
 <label><input type="checkbox" id="unsure"> 확신 없음 (u)</label>
</div>
<textarea id="note" placeholder="메모: 왜 그렇게 판정했나, 기준이 모호했던 점"></textarea>
<div class="row">
 <button id="prev">← 이전</button><button id="next">다음 →</button>
 <span style="flex:1"></span><button id="export">CSV 내보내기</button>
</div>
<nav id="nav"></nav>
<details><summary>코딩 기준 초안 (codebook_v0)</summary><pre>__CODEBOOK__</pre></details>
<script>
const ITEMS = __DATA__;
const KEY = "__KEY__";
let store = null;
try { localStorage.setItem(KEY + "-t", "1"); store = localStorage; } catch (e) {}
const st = JSON.parse((store && store.getItem(KEY)) || "{}");
ITEMS.forEach(it => st[it.id] = st[it.id] || {demand:"", unsure:false, note:"", ms:0});
let cur = 0, shownAt = performance.now();
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function save(){ if (store) store.setItem(KEY, JSON.stringify(st)); }
if (!store) document.querySelector("p.mute").insertAdjacentHTML("beforeend",
  " <b style='color:#b00'>이 창에서는 자동 저장이 안 돼요. 끝내기 전에 CSV 내보내기를 누르거나, Safari/Chrome에서 파일을 직접 여세요.</b>");
function tick(){ const now = performance.now(); st[ITEMS[cur].id].ms += now - shownAt; shownAt = now; save(); }
function render(){
  const it = ITEMS[cur], s = st[it.id];
  $("title").textContent = it.id;
  $("para").innerHTML = `<span class="ctx">${esc(it.before)}</span> <mark>${esc(it.sentence)}</mark> <span class="ctx">${esc(it.after)}</span>`;
  $("b-y").classList.toggle("on", s.demand === "y"); $("b-n").classList.toggle("on", s.demand === "n"); $("b-x").classList.toggle("on", s.demand === "x");
  $("unsure").checked = s.unsure; $("note").value = s.note;
  const done = ITEMS.filter(i => st[i.id].demand).length;
  $("progress").textContent = `${cur+1} / ${ITEMS.length} · 판정 ${done}개`;
  $("nav").innerHTML = ITEMS.map((i,k) => `<a href="#" data-k="${k}" class="${st[i.id].demand?'done':''} ${k===cur?'cur':''}">${i.id}</a>`).join("");
}
function go(k){ if (k<0 || k>=ITEMS.length) return; tick(); cur = k; render(); window.scrollTo(0,0); }
function setDemand(v){ st[ITEMS[cur].id].demand = v; tick(); render(); }
$("b-y").onclick = () => setDemand("y"); $("b-n").onclick = () => setDemand("n"); $("b-x").onclick = () => setDemand("x");
$("unsure").onchange = e => { st[ITEMS[cur].id].unsure = e.target.checked; save(); };
$("note").oninput = e => { st[ITEMS[cur].id].note = e.target.value; save(); };
$("prev").onclick = () => go(cur-1); $("next").onclick = () => go(cur+1);
$("nav").onclick = e => { if (e.target.dataset.k) { e.preventDefault(); go(+e.target.dataset.k); } };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setDemand("y"); else if (e.key === "2") setDemand("n"); else if (e.key === "3") setDemand("x");
  else if (e.key === "u") { const s = st[ITEMS[cur].id]; s.unsure = !s.unsure; save(); render(); }
  else if (e.key === "ArrowRight") go(cur+1); else if (e.key === "ArrowLeft") go(cur-1);
});
document.addEventListener("visibilitychange", () => { if (document.hidden) tick(); else shownAt = performance.now(); });
$("export").onclick = () => {
  tick();
  const q = v => `"${String(v).replace(/"/g,'""')}"`;
  const lines = [["id","segment_id","start","end","sentence","demand","unsure","note","seconds"].join(",")];
  ITEMS.forEach(it => { const s = st[it.id];
    lines.push([it.id, it.segment_id, it.start, it.end, q(it.sentence), s.demand, s.unsure?"y":"", q(s.note), (s.ms/1000).toFixed(0)].join(",")); });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\n")], {type:"text/csv"}));
  a.download = "__CSV__"; a.click();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
