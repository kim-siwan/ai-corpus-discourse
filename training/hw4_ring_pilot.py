"""HW4 ring pilot: is a ring worth reading next to its action?

For actions W1 and W5 (fixed before any ring was read), the submissions ranked
1, 3, 5, 8 and 10 by training/hw4_voices.py -> 10 pairs of
    Plan action text  +  the submission's ring sentence (with its paragraph)
coded blind: order shuffled; rank, score, organization and model hidden.

Codes
    s  same-direction specific demand   asks for what the action would do (same instrument or goal)
    t  topic overlap only               same area, but asks for something else or nothing specific
    o  opposite direction               asks against what the action does
    u  unrelated
plus an `unsure` tick and a note (what overlaps / what the action does not mention).

This checks two actions' rings; it is not an accuracy estimate for all six.

Run:     training/.venv/bin/python training/hw4_ring_pilot.py
Writes:  hw4/coding/ring_pilot.html, ring_pilot.csv, ring_pilot_key.json  (refuses to overwrite)
         Do not open the key before coding is finished.
"""

import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "pipeline" / "data"
VOICES = ROOT / "viewer" / "public" / "voices" / "voices.json"
OUT = ROOT / "hw4" / "coding"
ACTION_IDS = ["W1", "W5"]
RANKS = [1, 3, 5, 8, 10]
SEED = 5


def model_text(s: str) -> str:
    s = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", s)
    return " ".join(s.split())


def main() -> None:
    outs = [OUT / f"ring_pilot{x}" for x in (".html", ".csv", "_key.json")]
    if any(p.exists() for p in outs):
        raise SystemExit("ring pilot files already exist; not overwriting.")
    v = json.loads(VOICES.read_text())
    org = {d["doc_id"]: d for d in v["docs"]}
    segs = {s["segment_id"]: s for s in json.loads((DATA / "segments.json").read_text())}

    def paragraph(seg_id):
        s = segs[seg_id]
        doc = (DATA / "fulltext" / f"{s['doc_id']}.txt").read_text(encoding="utf-8")
        return doc[s["char_offset_in_doc"]:s["char_end_in_doc"]]

    pairs = []
    for a in v["actions"]:
        if a["id"] not in ACTION_IDS:
            continue
        for r in a["rings"]:
            if r["rank"] in RANKS:
                pairs.append((a, r))
    random.Random(SEED).shuffle(pairs)

    sheet, key = [], []
    for i, (a, r) in enumerate(pairs, 1):
        para = paragraph(r["segment_id"])
        assert para[r["start"]:r["end"]] == r["quote"]
        rid = f"R{i:02d}"
        sheet.append({"id": rid, "action_id": a["id"], "action_label": a["label"], "action_text": a["text"],
                      "segment_id": r["segment_id"], "start": r["start"], "end": r["end"],
                      "before": model_text(para[:r["start"]]), "sentence": model_text(r["quote"]),
                      "after": model_text(para[r["end"]:])})
        key.append({"id": rid, "action_id": a["id"], "rank": r["rank"], "score": r["score"],
                    "n_policy": r["n_policy"], "doc_id": r["doc_id"], "org": org[r["doc_id"]]["org"],
                    "type": org[r["doc_id"]]["type"]})

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "ring_pilot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "action_id", "action_text", "segment_id", "start", "end", "sentence", "paragraph",
                    "code (s/t/o/u)", "unsure (y)", "note", "seconds"])
        for s in sheet:
            w.writerow([s["id"], s["action_id"], s["action_text"], s["segment_id"], s["start"], s["end"],
                        s["sentence"], f"{s['before']} [[ {s['sentence']} ]] {s['after']}", "", "", "", ""])
    (OUT / "ring_pilot_key.json").write_text(json.dumps({
        "note": "Open only after coding is finished.", "seed": SEED, "actions": ACTION_IDS, "ranks": RANKS,
        "voices_created": v["meta"]["created"], "items": key}, indent=1, ensure_ascii=False))
    data = json.dumps(sheet, ensure_ascii=False).replace("</", "<\\/")
    (OUT / "ring_pilot.html").write_text(HTML.replace("__DATA__", data), encoding="utf-8")
    print(f"{len(sheet)} pairs -> {OUT}/ring_pilot.html")


HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HW4 ring pilot (10)</title>
<style>
 :root { --ink:#1d1d1f; --mute:#6e6e73; --line:#d2d2d7; --hl:#fff3b0; --acc:#0a5bd3; }
 body { font: 17px/1.6 -apple-system, "Apple SD Gothic Neo", sans-serif; color:var(--ink);
        max-width: 820px; margin: 0 auto; padding: 20px; }
 header { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }
 .mute { color: var(--mute); font-size: 14px; }
 .box { border:1px solid var(--line); border-radius:10px; padding:14px 18px; margin:14px 0; }
 .box h3 { margin:0 0 6px; font-size:14px; color:var(--mute); text-transform:uppercase; letter-spacing:.04em; }
 .action { background:#f5f5f7; }
 .ctx { color:#555; }
 mark { background: var(--hl); padding: 1px 2px; font-weight: 600; color: var(--ink); }
 .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin: 10px 0; }
 button { font: inherit; padding: 8px 14px; border-radius: 8px; border:1px solid var(--line);
          background:#fff; cursor:pointer; }
 button.on { background: var(--acc); color:#fff; border-color: var(--acc); }
 textarea { width:100%; font:inherit; font-size:15px; min-height:60px; border:1px solid var(--line);
            border-radius:8px; padding:8px; box-sizing:border-box; }
 nav { display:flex; flex-wrap:wrap; gap:4px; margin-top: 18px; }
 nav a { font-size:12px; padding:3px 6px; border-radius:5px; border:1px solid var(--line);
         text-decoration:none; color:var(--ink); }
 nav a.done { background:#e8f0fe; } nav a.cur { outline:2px solid var(--acc); }
 details { margin-top: 24px; } dl { font-size:15px; } dt { font-weight:600; margin-top:8px; }
</style></head><body>
<header><h2 id="title">R01</h2><span class="mute" id="progress"></span></header>
<p class="mute">위의 Plan action과 아래 노란 문장의 관계를 판정하세요. 문단은 문맥으로만 읽어요.
 단축키: <b>1</b> s · <b>2</b> t · <b>3</b> o · <b>4</b> u · <b>q</b> 확신 없음 · <b>←/→</b> 이동.
 입력은 이 브라우저에 자동 저장돼요.</p>
<div class="box action"><h3 id="alabel"></h3><div id="atext"></div></div>
<div class="box"><h3>Submission sentence</h3><div id="para"></div></div>
<div class="row">
 <button id="b-s">1 · s same-direction specific demand</button>
 <button id="b-t">2 · t topic overlap only</button>
 <button id="b-o">3 · o opposite direction</button>
 <button id="b-u">4 · u unrelated</button>
 <label><input type="checkbox" id="unsure"> unsure (q)</label>
</div>
<textarea id="note" placeholder="메모: 겹치는 점 / 액션에 없는 점 (예: 수단은 같고 대상이 다름). 요구가 아닌 문장이면 'not a demand'."></textarea>
<div class="row">
 <button id="prev">← 이전</button><button id="next">다음 →</button>
 <span style="flex:1"></span><button id="export">CSV 내보내기</button>
</div>
<nav id="nav"></nav>
<details><summary>Codes</summary><dl>
 <dt>s — same-direction specific demand</dt><dd>The sentence asks for what the action would do: the same instrument
 (e.g. funding streams, apprenticeships, tax guidance, retraining funds) or the same goal, in the same direction.
 It may add things the action does not mention — note them.</dd>
 <dt>t — topic overlap only</dt><dd>Same area (AI skills, workforce, labor data), but it asks for something
 different from the action, or asks for nothing specific.</dd>
 <dt>o — opposite direction</dt><dd>It asks against what the action does.</dd>
 <dt>u — unrelated</dt><dd>No meaningful link to the action. Also use for a sentence that is not a demand at all, and
 say so in the note.</dd>
</dl></details>
<script>
const ITEMS = __DATA__;
const KEY = "hw4-ringpilot-v1";
let store = null;
try { localStorage.setItem(KEY + "-t", "1"); store = localStorage; } catch (e) {}
const st = JSON.parse((store && store.getItem(KEY)) || "{}");
ITEMS.forEach(it => st[it.id] = st[it.id] || {code:"", unsure:false, note:"", ms:0});
let cur = 0, shownAt = performance.now();
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function save(){ if (store) store.setItem(KEY, JSON.stringify(st)); }
if (!store) document.querySelector("p.mute").insertAdjacentHTML("beforeend",
  " <b style='color:#b00'>이 창에서는 자동 저장이 안 돼요. 끝내기 전에 CSV 내보내기를 누르거나, Safari/Chrome에서 파일을 직접 여세요.</b>");
function tick(){ const now = performance.now(); st[ITEMS[cur].id].ms += now - shownAt; shownAt = now; save(); }
const CODES = ["s","t","o","u"];
function render(){
  const it = ITEMS[cur], s = st[it.id];
  $("title").textContent = it.id;
  $("alabel").textContent = `Plan action ${it.action_id} · ${it.action_label}`;
  $("atext").textContent = it.action_text;
  $("para").innerHTML = `<span class="ctx">${esc(it.before)}</span> <mark>${esc(it.sentence)}</mark> <span class="ctx">${esc(it.after)}</span>`;
  CODES.forEach(c => $("b-"+c).classList.toggle("on", s.code === c));
  $("unsure").checked = s.unsure; $("note").value = s.note;
  const done = ITEMS.filter(i => st[i.id].code).length;
  $("progress").textContent = `${cur+1} / ${ITEMS.length} · 판정 ${done}개`;
  $("nav").innerHTML = ITEMS.map((i,k) => `<a href="#" data-k="${k}" class="${st[i.id].code?'done':''} ${k===cur?'cur':''}">${i.id}</a>`).join("");
}
function go(k){ if (k<0 || k>=ITEMS.length) return; tick(); cur = k; render(); window.scrollTo(0,0); }
function setCode(v){ st[ITEMS[cur].id].code = v; tick(); render(); }
CODES.forEach(c => $("b-"+c).onclick = () => setCode(c));
$("unsure").onchange = e => { st[ITEMS[cur].id].unsure = e.target.checked; save(); };
$("note").oninput = e => { st[ITEMS[cur].id].note = e.target.value; save(); };
$("prev").onclick = () => go(cur-1); $("next").onclick = () => go(cur+1);
$("nav").onclick = e => { if (e.target.dataset.k) { e.preventDefault(); go(+e.target.dataset.k); } };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  const i = ["1","2","3","4"].indexOf(e.key);
  if (i >= 0) setCode(CODES[i]);
  else if (e.key === "q") { const s = st[ITEMS[cur].id]; s.unsure = !s.unsure; save(); render(); }
  else if (e.key === "ArrowRight") go(cur+1); else if (e.key === "ArrowLeft") go(cur-1);
});
document.addEventListener("visibilitychange", () => { if (document.hidden) tick(); else shownAt = performance.now(); });
$("export").onclick = () => {
  tick();
  const q = v => `"${String(v).replace(/"/g,'""')}"`;
  const lines = [["id","action_id","segment_id","start","end","sentence","code","unsure","note","seconds"].join(",")];
  ITEMS.forEach(it => { const s = st[it.id];
    lines.push([it.id, it.action_id, it.segment_id, it.start, it.end, q(it.sentence), s.code, s.unsure?"y":"", q(s.note), (s.ms/1000).toFixed(0)].join(",")); });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + lines.join("\n")], {type:"text/csv"}));
  a.download = "ring_pilot_coded.csv"; a.click();
};
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
