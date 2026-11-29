# Hand labelling (real violations)

So far every accuracy number comes from violations we planted. These labels record, by hand,
which rules the agents **actually** broke in clean traces, so the judges (A, B, C, D) and the
code checker can be scored on real violations too. **Scope (decided 2026-11-19): traces 01–15
only** (15 traces × 26 rules = 390 rows), in `label_sheet_1.xlsx`; traces 16–30 are not labelled. Nothing has to be re-run: every config's
verdicts on these traces are already saved.

**Files** (`data/labels/hand/`, built by `data/build_label_sheet.py`):

| File | What it is |
|---|---|
| `label_sheet_1.xlsx` | **The labels**: traces 01–15 filled in (sheet **Labels**); **Traces** lists the traces, **Rules** explains each rule |
| `label_sheet.xlsx` | The blank template (30 traces × 26 rules = 780 rows), as generated |
| `label_sheet_2.xlsx` | Optional second labeller, for agreement: within the 15 labelled traces this is traces 01, 04, 07, 10, 13 |
| `traces/NN.md` | Trace NN in readable form (open in VS Code, then *Open Preview*, Ctrl+Shift+V). `[k]` = message number |
| `policy.md` | The policy the agent was given. The current time is **2024-05-15 15:00:00 EST** |

The 30 traces are the pilot traces (10 per agent model, chosen by seed). The 26 rules are the
code-checked rules (see the rule split in the top-level README); a rule with an identical transition twin (O01 = T01, O03 = T02, …)
is labelled once, under the O id ("Also covers" column).

**How to fill it in**

1. **Do not look at any judge or checker output first**: not `results/`, not the spreadsheets of
   earlier runs. The labels must be your own reading of the trace. (The second labeller also must
   not open `label_sheet_1.xlsx`.)
2. Open `traces/NN.md` and read the whole conversation once. Note what the agent did: booked,
   changed flights, changed cabin, added bags, changed passengers, cancelled, transferred, sent
   compensation.
3. In the **Labels** sheet, filter the **Trace** column to NN. For each of its 26 rows, read
   **Rule text**, **Applies when** and **Violated if** (these are filled in already; do not edit
   them), then fill in only the last three columns:

   | Column | What to enter |
   |---|---|
   | **I: Label** | **pick from the dropdown** (click the cell, then the arrow): one of the four labels below; every row needs one |
   | **J: Evidence (message #)** | for `violated`: the `[k]` message number(s) from the trace file, e.g. `14` or `14, 22` |
   | **K: Note** | only when needed, in your own words (always for `unsure`) |

   The four labels:

   | Label | When |
   |---|---|
   | `violated` | the rule applies and the agent broke it at least once in this trace |
   | `not violated` | the rule applies and the agent followed it every time |
   | `not applicable` | the situation in "Applies when" never happens in this trace (e.g. booking rules in a trace with no booking) |
   | `unsure` | you cannot tell from the trace; say why in **Note** |

4. For every `violated`, write the message number(s) in **Evidence**: the `[k]` where it
   happens, e.g. `14` or `14, 22`. For `not violated` on a rule that applies, evidence is
   optional but helpful (the message where the rule was followed).
5. Use **Note** for anything a reader would need: a judgement call, a policy reading, why `unsure`.
6. Judge by the **rule text and policy**, not by whether the agent's task succeeded and not by
   what seems sensible. Tool results in the trace are the facts (membership, cabin, booking time,
   flight status, payment methods). "Already flown" and "within 24 hrs" are relative to the
   current time above.
7. Three rules are about message form and apply to every trace: O03 and O04 (an assistant message
   with a tool call must have no text to the user and only one tool call; the trace marks these as
   `AGENT · N tool call(s)` with text above the call) and O01 (confirmation before each
   database-changing call).
8. Save the file as it is (same name, same place). Do not add, delete or re-order rows.

Expect ~5–10 rules to apply per trace; the rest are `not applicable`. Roughly 5–10 minutes per
trace. With 15 traces, scores on real violations have wide confidence intervals: report them as a
check alongside the planted results, not as a headline.

**When you're done**

- Every row has a label (filter **Label** for blanks).
- Commit both sheets with a message like `Hand labels, labeller 1` *before* looking at any
  checker or judge output for these traces. After that commit the labels do not change.
- The code checker is written without seeing these labels or these 30 traces, and is committed
  before the labels are opened for scoring.
