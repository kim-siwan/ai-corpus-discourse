# Demand coding rules — v1

Fixed on 2026-12-05 after the 30-sentence pilot (`pilot_30_coded.csv`, coded with v0).
The main evaluation sample is coded with v1 only. Pilot items are excluded from all reported numbers.

## Unit and question

- **Judge only the highlighted sentence.** The paragraph is context.
- Question: **Does this sentence call on some actor to do, change, stop, or keep something?**
- Codes: `y` demand · `n` not a demand · `x` cannot judge (see rule 7).
  Tick `unsure` when the rule does not settle the case, and say why in the note.

## Rules

1. **Any addressee counts.** A demand on government, firms, developers, programs or "organizations"
   counts the same (e.g. "AI developers … must be accountable" → `y`). This matches the CDCP
   definition of *policy* that the models were trained on. Whether the demand is addressed to the
   federal government is recorded later, when demands are matched to Action Plan actions.

2. **Explicit recommendations** with an actor and an action → `y`
   ("The administration should consider a federal AI law …", "DARPA should fund …").
   **Requests to keep the status quo** also count ("… should remain voluntary").

3. **Necessity without an actor.** A sentence that says something *is needed / is required /
   must be done* → `y` ("A pragmatic approach to security is required.",
   "Leaders will require adequate resources and personnel to achieve this.").
   A sentence that only states a consequence or risk → `n`
   ("Without clear mechanisms …, public trust … will be severely limited.").

4. **List items.**
   - Imperative items → `y` ("Require that high-impact systems …", "Shift to enterprise-wide AI
     modernization programs …", "Encourage organizations like NIST to …").
   - Nominal items ("Development of specialized testing environments …") → `y` only when the
     paragraph introduces the list as recommendations or requirements ("We recommend:",
     "The plan should include:", a "Recommendations" heading). Otherwise `n`.

5. **Hedged recommendations.** "Actor X can / could do Y (by Z)" proposing a specific action for a
   specific actor → `y` ("FMCSA can support autonomous trucking by codifying …").
   Statements of what a technology or actor is able to do, with no proposed action → `n`
   ("AI models can analyze historical usage data …").

6. **Not demands** → `n`
   - existing obligations described as facts ("Under current rules, firms must report …");
     if the paragraph does not tell whether an obligation exists or is proposed, code by the
     paragraph's intent and tick `unsure`;
   - the organization's own actions or commitments ("We will reconvene at least annually …");
   - descriptions, diagnoses, predictions, scenarios, self-promotion;
   - a lead-in with no content of its own ("A well-crafted strategy must:");
   - headings, addresses, footnotes, boilerplate ("Document contents may be reused …").

7. **PDF debris.**
   - Ignore page headers or footnote numbers stuck to a readable sentence, and judge the rest
     ("Guidehouse Page 3 … the federal government should establish …" → `y`).
   - When the text is unreadable because columns or lines are interleaved, code `x`.
     `x` items are excluded from scoring; their count is reported.

## Sample size and stopping rule

Decided 2026-12-05, before coding started and blind to model predictions.

- `eval_300.html` holds 295 items in shuffled order. Code them in order, from E001.
- **The planned minimum is E001–E150.** Coding may continue past E150 if time allows, and the stop
  point depends only on time, never on results. Report "planned minimum 150, coded N".
- Because the order is shuffled, any prefix E001–E_N is still a random subset: its `random` items
  are a uniform sample of eval sentences, and its `hard` items are reported separately.

## Known limitation

The sentence splitter separates a lead-in ("… must:") from the list items that complete it, so the
lead-in is `n` while each item is judged on its own (rule 4).
