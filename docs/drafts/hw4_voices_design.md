# HW4 — "Voices" view: design draft

Draft for Siwan's review, 2026-12-06. Decisions of 2026-12-06 applied (section 10).
UI copy is in English (final product); explanations are in Korean.

## 1. 한 줄 요약

새 탭 **Voices**를 추가한다. 점 하나는 제출문 하나이고, 위치는 *모델이 찾은 요구 문장들의 주제*로
정한다. **Compare with AI Action Plan**을 켜고 액션을 하나 고르면, 그 액션과 가장 가까운 요구 문장을
가진 제출문 10개에 링이 생긴다. 링을 누르면 액션 원문과 조직의 문장을 나란히 읽고, 기존 Corpus 리더의
해당 문단으로 이동한다.

화면이 답하는 질문은 두 개다.

- 점의 위치: **"이 조직은 전반적으로 누구와 비슷한 것을 요구했나?"**
- 링: **"그런데 이 액션에 대해서는 누구와 함께 나타나나?"**

답하지 않는 질문(화면에도 적는다): 어떤 액션이 더 많은 지지를 받았는지, 어떤 요구가 Plan에
반영(uptake)되었는지.

## 2. 역할 분담: 두 모델

| 질문 | 모델 | 이유 |
|---|---|---|
| 이 문장이 요구인가? | 서비스 모델 **FT-TAPT seed 0** (이미 계산됨: `training/predictions/cdcp-pred-v2.jsonl`의 `tag == "policy"`) | RFI 블라인드 평가 P 0.86 / R 0.51 |
| 무엇에 대한 요구인가? (점 위치, 링 유사도) | **기본 `all-MiniLM-L6-v2`** (학습하지 않은 원래 문장 임베딩, HW2 encoder) | FT-TAPT encoder는 문장 *유형*을 구분하도록 다시 학습되어, 주제가 달라도 요구 문장끼리 가까워진다. 주제 유사도에는 원래 검색용 공간이 맞다 |

## 3. 데이터

### 3.1 입력 (읽기만 함)

- `training/predictions/cdcp-pred-v2.jsonl` — 문장별 `doc_id`, `segment_id`, `start`, `end`(문단 기준
  code point), `quote`, `tag`, `probs`. policy 문장 22,492개, 749개 문서.
  문서당 policy 문장 수: 중앙값 21, p10 6, p90 68, 최대 213. policy 문장이 없는 문서 3개, 3개 미만 19개.
- `pipeline/data/documents.json` — `org`, `org_type_official`만 사용.
  **`org_type_ifp`, `topics`(IFP)는 쓰지 않는다** (IFP 데이터는 모델에 쓰지 않는다는 규칙, README 참조).
- 액션 원문 — 새 파일 `hw4/actions/worker_actions.json` (아래 3.2). `pipeline/data/`는 건드리지 않는다.

### 3.2 `hw4/actions/worker_actions.json` (새 파일, Siwan 확인 필요)

```json
{
  "source": "America's AI Action Plan (July 2025), Pillar I, 'Empower American Workers in the Age of AI', printed pp. 6-7",
  "actions": [
    {"id": "W1", "section": "Empower American Workers in the Age of AI", "page": "6",
     "label": "AI skills in education and workforce funding",
     "text": "Led by the Department of Labor (DOL), ... other federally supported skills initiatives."},
    ...
  ]
}
```

`text`는 PDF 원문 그대로(줄바꿈만 합침). `label`은 드롭다운에 보일 짧은 이름으로, 제안은 아래와 같다.

| id | label (제안) |
|---|---|
| W1 | Prioritize AI Skills in Education and Workforce Funding |
| W2 | Clarify Tax Rules for Employer-Funded AI Training |
| W3 | Track AI's Labor Market Effects |
| W4 | Establish an AI Workforce Research Hub |
| W5 | Fund Retraining for Workers Facing AI Displacement |
| W6 | Pilot New Approaches to AI Workforce Transitions |

(label은 Siwan 확정, 2026-12-06. 범위는 W1–W6만. Train a Skilled Workforce 섹션은 넣지 않는다.)

### 3.3 출력

| 파일 | 내용 | git |
|---|---|---|
| `viewer/public/voices/voices.json` | 뷰어가 읽는 전부 (아래 스키마). 수백 KB 예상 | 커밋 |
| `training/results/hw4/voices_report.json` | 계산 설정, 점검 수치(5절), 액션별 전체 문서 점수 | 커밋 |

`voices.json` 스키마:

```json
{
  "meta": {"created": "...", "demand_model": "minilm-tapt-ft (cdcp-pred-v2)",
           "topic_encoder": "sentence-transformers/all-MiniLM-L6-v2",
           "projection": "t-SNE, cosine, perplexity 30, seed 0",
           "n_docs_plotted": 749, "excluded_no_policy": ["doc_id", "..."]},
  "types": ["Private sector", "Non-profit", "Industry/professional/scientific association",
            "Academia", "Non-federal government"],
  "docs": [{"doc_id": "...", "org": "...", "type": "Academia",
            "x": 0.12, "y": -0.40, "n_policy": 21}],
  "actions": [{"id": "W1", "label": "...", "text": "...", "page": "6", "section": "...",
               "rings": [{"rank": 1, "doc_id": "...", "segment_id": "...", "start": 120, "end": 245,
                          "quote": "...", "score": 0.61, "n_policy": 34}]}]
}
```

## 4. 계산 방법 (`training/hw4_voices.py`, 새 스크립트)

1. **요구 문장**: `cdcp-pred-v2.jsonl`에서 `tag == "policy"`인 문장. 4단어 미만은 제외(평가 표본과 같은
   기준). 임베딩 입력은 `model_text(quote)` (서빙과 같은 정규화).
2. **임베딩**: 기본 MiniLM, `normalize_embeddings=True`. CPU 약 1–2분.
3. **문서 벡터(점 위치)**: 문서의 요구 문장 임베딩 평균 → 다시 정규화. policy 문장이 없는 문서는 지도에서
   빼고 `excluded_no_policy`에 기록.
4. **2차원 배치**: `sklearn.manifold.TSNE(metric="cosine", perplexity=30, init="pca", random_state=0)`.
   새 설치 없음(sklearn 1.9.1). 좌표는 JSON에 고정 저장 → 필터·토글을 바꿔도 점이 움직이지 않는다.
5. **군집은 만들지 않는다** (Siwan 결정, 2026-12-06). 지도는 점만 보여 주고, 어디에 모이는지는
   사용자가 읽는다. 군집 수를 정하는 일과 군집 이름을 해석하는 일이 모두 없어진다.
6. **링**: 액션 a, 문서 d에 대해
   `score(d, a) = max over d's policy sentences s of cos(e_s, e_a)`.
   - 문서 평균이 아니라 **가장 가까운 문장 하나** → 다른 주제가 중심인 조직의 한 문단짜리 요구도 잡힌다.
   - `policy` 확률을 유사도에 다시 곱하지 않는다 (요구 여부는 이미 1단계에서 정했음).
   - 점수순 **상위 10개 문서**에 링. 대표 문장 위치·점수·`n_policy`를 함께 저장.
   - 임계값은 정하지 않는다. 10은 화면에 보여 줄 개수다.

## 5. 점검 (스크립트가 `voices_report.json`에 기록)

| 점검 | 방법 | 쓰임 |
|---|---|---|
| 오프셋 | 모든 링 문장에 대해 `paragraph[start:end] == quote` assert | Corpus 이동 정확성 |
| 재현성 | 같은 seed로 두 번 돌려 좌표·링이 같은지 | 고정 좌표 |
| t-SNE 보존도 | `sklearn.manifold.trustworthiness` (k=10) | 지도가 원래 거리를 얼마나 지키는지 보고서에 한 줄 |
| **문서 길이 편향** | 액션별 Spearman(`n_policy`, `score`), 상위 10개의 `n_policy` 중앙값 vs 전체 중앙값(21) | 링이 긴 제출문에 몰리는지 |
| 조직 유형 분포 | 상위 10개의 유형 구성 vs 전체 구성 | 기술 통계만. 해석은 길이 편향과 함께 |
| 액션 간 겹침 | 액션 쌍별 상위 10개 공통 문서 수 (특히 W5–W6) | 화면 설명 한 줄 |

## 6. 링 파일럿 (Siwan 판정, 약 20–30분)

- 액션 **W1, W5**(결과를 보기 전에 고정), 각 액션의 **1·3·5·8·10위** → 10쌍.
- 새 스크립트 `training/hw4_ring_pilot.py` → `hw4/coding/ring_pilot.html`(+ `.csv`, `_key.json`).
  E150 시트와 같은 오프라인 HTML. 순위·점수·모델 정보는 숨기고 순서를 섞는다.
- 한 쌍 = 액션 원문 + 조직 문장 + 앞뒤 문단.
- 코드: `s` same-direction specific demand · `t` topic overlap only · `o` opposite direction · `u` unrelated.
  메모 칸에 "겹치는 점 / 액션에 없는 점"(예: 수단은 같고 대상이 다름)을 자유롭게 적는다.
- 보고: 순위별 결과 표. "두 액션을 점검했고, 6개 전체의 정확도는 검증하지 않았다."
  8·10위가 대부분 `t`/`u`면 표시 개수를 줄이거나 해당 액션에 "few close candidates"를 표시한다.

## 7. 화면 (기존 데모 스타일 그대로)

새 탭: `Corpus | Model | Voices`. 기존 패널·글꼴·색 변수(`index.css`)를 쓰고 새 스타일은 최소화한다.

**지도 (SVG)**
- 점 = 제출문, 색 = `org_type_official` 5종. **문장 유형 색(`--pred-*`)과 겹치지 않는 새 변수 5개**를
  `index.css`에 추가(라이트/다크 둘 다). 군집 이름표는 없다.
- `Organization type` 드롭다운: 선택하지 않은 유형은 흐리게. **좌표는 그대로.**
- 점에 마우스: 조직명, 유형, 요구 문장 수. 점 클릭: 옆 패널에 조직명 + `Open submission in Corpus`.

**Compare with AI Action Plan 토글**
- 켜면 섹션 제목 + 액션 드롭다운(`1 of 6 · Prioritize AI Skills in Education and Workforce Funding`).
- 선택한 액션의 상위 10개 문서에 같은 모양의 링. 링 클릭 → 근거 패널:

| Plan action (W1, p. 6) | Submission sentence — University of …, Academia |
|---|---|
| 액션 원문 전체 | 대표 문장 (+ `Open paragraph in Corpus →`) |

- 사람이 판정한 파일럿 쌍에만 "What overlaps / what the action does not mention" 한 줄을 붙인다
  (자동 생성하지 않음).

**화면 설명 (지도 아래, 항상 보임)**

> Each dot is one submission, placed by the topics of the sentences the model labels as demands
> (MiniLM sentence embeddings, t-SNE). Nearby dots made similar demands overall.
> Rings mark the 10 submissions whose closest demand sentence is most similar to the selected action —
> sentences to read next to the action, not evidence that the action took up their demand.
> Candidates come only from sentences the model labels policy; on held-out submissions it finds about
> half of the demands, and misses necessity statements and list items more often.

**Corpus로 이동**
- `App.jsx`에 `openParagraph(docId, segmentId)` 콜백 하나 추가: `setView('corpus')` → 문서 열기 →
  해당 문단으로 이동. 기존 Corpus 동작은 바꾸지 않는다.
- 문장 강조가 필요하면 기존 `toUtf16()`로 code point → UTF-16 변환.

## 8. 만들거나 바꿀 파일

| 파일 | 새/수정 | 내용 |
|---|---|---|
| `hw4/actions/worker_actions.json` | 새 | 액션 6개 원문·label·쪽 |
| `training/hw4_voices.py` | 새 | 4–5절 계산 → `voices.json`, `voices_report.json` |
| `training/hw4_ring_pilot.py` | 새 | 6절 판정 시트 (`hw4_pilot_sample.render_html` 재사용, 코드 선택지만 인자로) |
| `viewer/src/components/VoicesView.jsx` | 새 | 지도, 필터, 토글, 근거 패널 |
| `viewer/src/lib/voices.js` | 새 | `voices.json` 읽기 |
| `viewer/src/App.jsx` | 수정 (+탭 1개, +콜백 1개) | 기존 동작 유지 |
| `viewer/src/index.css`, `App.css` | 수정 (추가만) | 조직 유형 색 변수, Voices 레이아웃 |
| `hw4_pilot_sample.py` | 수정 (선택 사항) | `render_html`에 코드 선택지 인자 추가, 기본값은 지금과 같음 |

백엔드는 바꾸지 않는다. 지도는 정적 JSON이라 서버가 꺼져 있어도 동작한다.

## 9. 순서와 시간

| 단계 | 내용 | 누가 | 예상 |
|---|---|---|---|
| 0 | 이 설계안 검토, 액션 범위(6/12)와 label 확정 | Siwan | 15분 |
| 1 | `worker_actions.json`, `hw4_voices.py`, 점검 수치 | Claude | 2–3시간 |
| 3 | 링 파일럿 시트 → 판정 | Claude → Siwan | 30분 → 20–30분 |
| 4 | `VoicesView` + App 연결, 테스트 포트에서 확인 | Claude | 4–6시간 |
| 5 | 실제 서버(8000/5173)에서 확인 | Siwan | 15분 |

## 10. 결정 (Siwan, 2026-12-06)

1. 액션 범위: **W1–W6**.
2. label: 3.2절 표 (Siwan 문구).
3. **군집 없음.** 지도는 점만 (4절 5번).
4. 링: **액션별 상위 10개 제출문으로 고정.**
5. 파일럿 액션: **W1, W5.**
6. **문서 길이 편향: A — 보정하지 않고 밝힌다** (계산 후 결정). 액션별 Spearman(요구 문장 수, 점수)
   ρ = 0.46–0.57, 상위 10개의 요구 문장 수 중앙값 38–66 (전체 21). 링이 "비교해서 읽을 후보"라는 뜻은
   유지되고, 수치는 화면 설명·보고서에 그대로 쓴다. 파일럿 key에 후보별 `n_policy`를 기록한다.
7. **링 파일럿 결과** (블라인드 판정, `training/results/hw4/ring_pilot_score.json`):

   | | s 같은 방향 요구 | t 주제만 겹침 | u 무관 | o 반대 |
   |---|---|---|---|---|
   | W1 | 2 (1·10위) | 2 (5·8위) | 1 (3위) | 0 |
   | W5 | 4 (3·5·8·10위) | 1 (1위, unsure) | 0 | 0 |
   | 합계 | **6/10** | 3 | 1 | 0 |

   - W1 3위 u는 **인용 줄이 policy로 예측된 경우** — 오류 유형 P1(문장이 아닌 잔해)이 링까지 올라왔다.
   - 8·10위 4개 중 3개가 s → 10위까지 링을 치는 것은 유지한다.
   - 보고서 문구: 링은 "이 액션과 가장 가까운 문장을 가진 제출문"이지 지지가 아니다. 파일럿 10개 중 6개가
     같은 방향의 요구였고, 반대는 없었다. 두 액션 × 5개 순위뿐이라 W1–W6 전체의 정확도 추정은 아니다.

## 11. 한계 (보고서에 그대로)

- 점 위치와 링은 모델이 찾은 요구(재현율 ≈ 0.5)만으로 만든다. 필요성 진술·목록 항목으로 요구를 쓰는
  조직은 덜 보인다.
- 문서 단위 집계(점 위치)는 검증하지 않았다. 문장 단위 평가는 분류기를 검증할 뿐이다.
- t-SNE는 가까운 이웃은 잘 지키지만, 멀리 떨어진 무리 사이의 거리와 무리의 크기는 해석하지 않는다.
- 링은 비교 후보이지 uptake의 증거가 아니다. 링 품질은 두 액션 10쌍으로만 점검했다.
- 긴 제출문이 링에 유리할 수 있다(5절 수치로 보고).
