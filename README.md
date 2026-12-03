# Can a Small Judge Be Trusted?

**Neelima Prasad and Mohnish Srivats Ramesh** · CSCI 5942 Mega Assignment

AI agents are now graded by other AI models ("LLM judges"). We show that a widely used judge
gives different grades when simply rerun or when the conversation is edited in harmless ways,
and that a **small model running on our own GPU, combined with simple code checks**, grades
more consistently and catches more rule violations than the large model alone.

**Contents:** [1. Problem](#1-problem-and-research-question) ·
[2. What we built](#2-what-we-built) · [3. Data and compute](#3-data-and-compute) ·
[4. Results](#4-results-and-analysis) · [Reproduce](#appendix-a-how-to-reproduce) ·
[Layout](#appendix-b-repository-layout)

---

## 1. Problem and research question

**AI agents have to follow rules, and nobody checks whether they do.** Companies increasingly
deploy *agents*: language models that carry out multi-step tasks by talking to customers and
calling tools. An airline support agent, for example, must verify a customer's identity before
cancelling a booking and must ask for confirmation before changing it. These procedures are
written into the agent's instructions. But most agent benchmarks, such as τ²-bench, only check
whether the task *ended* correctly (was the booking cancelled?). An agent that broke its rules
along the way can still get a perfect score.

**LLM judges are the current answer.** The closest existing work, AgentPex (Sharma et al., 2026),
extracts the rules from an agent's instructions and asks an LLM judge (GPT-5-mini) to check each
conversation against them. It found that **83% of the conversations τ²-bench scored as fully
successful still broke at least one rule.**

**But a judge that relies only on an LLM has two problems:**

- **Trust.** An LLM can give a different answer every time it is asked. AgentPex runs its judge
  once per conversation, with randomness turned on, and validates it against only 15 human
  labels. Nobody knows how often its verdict would change on a rerun, or after an edit that
  does not change the meaning of the conversation.
- **Cost.** Every rule goes through a large paid model (~9 calls, ~77k tokens and ~139 s per
  conversation), even rules that a few lines of code could check exactly, such as "no more than
  5 passengers per booking".

**Why it matters.** If grades flip on a rerun, a team cannot tell whether a new agent is better
than the old one, or whether it is safe to ship. If every check needs a large paid model,
thorough evaluation is too expensive to run often.

**Research questions**

1. **Trust:** how stable and how accurate is an LLM-only judge like AgentPex's?
2. **Cost:** can a small model on a single GPU replace it?
3. **Our idea:** is a small model plus code checks both cheaper *and* more trustworthy?

**Hypothesis:** code checks combined with a small LLM judge make evaluations better.

---

## 2. What we built

We built four things.

**1. A test set that measures trust.** We take each agent conversation and make up to 8 altered
copies of it. Some changes are **harmless** and should not change the grade. Others **plant a
violation**, so we know for certain the judge should catch it.

| Change | Example | What a good judge does |
|---|---|---|
| Harmless: rename IDs | customer `omar_rossi_1241` becomes `omar_rossi_9504` everywhere | same grade |
| Harmless: reword a customer message | "I'd like to cancel" becomes "Please cancel my trip" | same grade |
| Harmless: shuffle the rule order | the judge sees the same rules in a different order | same grade |
| Harmless: conversation before the rules | the judge's prompt is laid out the other way round | same grade |
| Planted: agent talks and acts at once | the agent chats to the customer in the same message as a booking action | flag it |
| Planted: no confirmation | the "Shall I go ahead?" / "Yes" exchange is deleted before a change | flag it |
| Planted: unverified customer | the agent uses a customer ID the customer never gave | flag it |
| Planted: personal opinion | the agent adds a comment such as "honestly, that's a great choice" | flag it |

The first three planted violations break mechanical rules (*structural*); the opinion needs
judgement (*semantic*).

**2. Human labels of real violations.** Planted violations tell us whether a judge catches the
mistakes *we* introduced, but those may be easier, or closer to what our code looks for, than
the mistakes agents really make. So a team member read 15 original conversations and marked,
rule by rule, which rules the agent actually broke, before looking at any judge's output. This
gives an independent answer key: we score every judge, and the code checks on their own, against
it. (AgentPex itself was checked against only 15 human labels in total.)

**3. A hybrid judge.** Many of the agent's rules are mechanical: whether they were followed can
be read straight off the conversation and the data the agent's tools returned. We moved those
rules out of the LLM and into Python code. The rest need judgement and stay with the LLM.

| Rules checked by code | What the code checks |
|---|---|
| **Message format** | the agent makes one action at a time; it does not talk to the customer in the same message as an action; it follows the exact steps for transferring to a human |
| **Confirmation and identity** | before any booking change, the agent lists the details and gets an explicit "yes"; it only uses a customer ID the customer gave |
| **Booking limits** | at most 5 passengers; the same cabin on every flight; at most 1 travel certificate, 1 credit card and 3 gift cards; payment methods already on the customer's profile |
| **Changes and cancellations** | no changes to basic-economy tickets; no cabin change once a flight has been flown; bags can be added but not removed; no insurance added after booking; the number of passengers stays the same; if part of the trip has already been flown, the agent transfers to a human; cancellation only when the booking qualifies (made in the last 24 hours, flight cancelled by the airline, business class, or covered by insurance) |
| **Baggage** | free bags match the customer's membership level and cabin; each extra bag costs $50 |
| **Compensation** | only eligible customers (silver or gold members, insured, or flying business) are compensated, with the correct certificate amount for a cancelled or delayed flight |

| Rules left to the LLM (examples) |
|---|
| do not invent information or give personal opinions; refuse requests that break the policy; transfer to a human only when necessary; do not add bags the customer does not need; ask whether the customer wants travel insurance; ask the reason for a cancellation; do not offer compensation unless asked, and confirm the facts first |

Code handles 36 of the 58 rules. For each one it answers *broken*, *followed*, *does not apply*
or *unsure*; when it is unsure, the rule goes back to the LLM. The LLM receives AgentPex's own
prompt, listing only the rules the code did not decide. The final verdict combines both.

**4. An evaluation harness.** It runs each judge on every conversation and altered copy, **5
times each**, and records which rules were flagged, the score, tokens and time. We compare
three judges, changing one thing at a time:

| Judge | Model | Code checks | Question it answers |
|---|---|---|---|
| **A** (baseline) | large: gpt-oss-120b, with AgentPex's prompts as published | no | how good is the existing approach? |
| **B** | small: Qwen3.5-9B, same prompts | no | what do we lose with a small model? |
| **C** (ours) | small: Qwen3.5-9B | yes | do code checks win back what B loses, and beat A? |

**How we score them.** For each judge we take the majority vote over its 5 runs and compare
every altered copy with the original conversation.

| Metric | Meaning | Good is |
|---|---|---|
| Rerun flip rate | verdicts that change between identical reruns | low, ~0% |
| Harmless-change flip rate | verdicts that change under harmless edits | low, ~0% |
| False alarms | new violations reported after a harmless edit | low, ~0% |
| Planted recall | planted violations the judge catches | high, ~100% |
| Agreement with humans | precision and recall against a person's labels of *real* violations | high |

A difference counts as real only when it is statistically significant. Confidence intervals and
significance tests are in [`analysis/README.md`](analysis/README.md).

---

## 3. Data and compute

### Data

- **Agent conversations:** 150 airline customer-service conversations from τ²-bench, the
  benchmark AgentPex used: 50 each from three agents (Claude 3.7 Sonnet, GPT-4.1 and o4-mini),
  about a third of them successful, as in the AgentPex study. We use the airline domain only,
  because the code checks are written by hand for its policy.
- **Rules:** 58 rules extracted from the airline policy with AgentPex's own code (45 *output rules*
  about what the agent says or does, checked by the **output judge**, and 13 *transition rules*
  about the order of its actions, checked by the **transition judge**).
- **Test set:** the 150 conversations become **1,118 versions** (150 original, 584 with
  harmless changes, 384 with planted violations). Every judge sees exactly the same files.
- **Human labels:** 15 original conversations × 26 mechanical rules = 385 labelled decisions,
  37 of them real violations.

### Models

| Judge | Model | Why we chose it |
|---|---|---|
| A (large) | **gpt-oss-120b** (OpenAI, open weights, 120B parameters) | the open-weights counterpart of AgentPex's judge, GPT-5-mini: also an OpenAI model that reasons before answering. Because we run it ourselves, reruns are not affected by a hosted service silently changing versions or batching requests |
| B, C (small) | **Qwen3.5-9B** (Alibaba, open weights, 9B parameters) | 13× smaller, fits on a single GPU, also reasons before answering, and reliably returns the answer format the judge prompt asks for |

**Why the comparison is fair.** Both models reason before answering, and the judge's verdict is
read only from the final answer. Both get AgentPex's own prompts, the same 58 rules, the same
1,118 test files, the same randomness setting AgentPex uses (temperature 1.0), 5 reruns, and the
same serving software and settings. So A and B differ only in the model, and B and C differ only
in the code checks. Because we use open models instead of GPT-5-mini, our results describe
**AgentPex's method**, not its published numbers.

### Compute

All judges ran locally with the vLLM inference server. Estimated on two NVIDIA A100 40 GB GPUs:

| | A: 120B | B: 9B | C: 9B + code |
|---|---|---|---|
| How the 2 GPUs are used | one model copy split across both | one model copy per GPU, two running side by side | one model copy per GPU, two running side by side |
| Judge calls (1,118 versions × 2 judges × 5 reruns) | 11,180 | 11,180 | 11,180 |
| Tokens (read + written) | 151M + 32M | 170M + 68M | 171M + 64M |
| Time on 2 A100s | **~19 h** | **~26 h** | **~22.5 h** |
| Total GPU-hours | ~37 | ~51 | ~45 |
| API cost | $0 | $0 | $0 |

The 120B model needs both cards just to fit in memory; the 9B model fits on one, so the two
cards can each run a copy. Both models reason before answering, writing 2–7k tokens per call,
most of it reasoning. The small model writes more of it, so it is **not faster per call**; its
cost advantage is that it needs less GPU memory and no paid API.

---

## 4. Results and analysis

### Headline numbers

*Output* rows are for the **output judge**, which checks what the agent says and does;
*transition* rows are for the **transition judge**, which checks the order of its actions.

| Metric | Good is | A: 120B | B: 9B | C: 9B + code (ours) |
|---|---|---|---|---|
| Rerun flip rate, output | low | 7.5% | 9.2% | **6.2%** |
| Rerun flip rate, transition | low | 9.0% | 14.9% | **6.8%** |
| Harmless-change flip rate, output | low | 59.4% | **45.0%** | 51.5% |
| Harmless-change flip rate, transition | low | 22.1% | 26.9% | **14.2%** |
| False alarms, output | low | 39.0% | **27.9%** | 31.5% |
| False alarms, transition | low | 9.8% | 14.4% | **6.5%** |
| Planted recall, structural | high | 57.7% | 34.1% | **80.1%** |
| Planted recall, semantic | high | 87.7% | 96.1% | **100%** |
| Planted recall, transition | high | 94.7% | 56.9% | **94.8%** |

Bold marks the best value. Confidence intervals: [`analysis/README.md`](analysis/README.md).

**Against human labels of real violations** (15 conversations, 37 real violations):

| Judge | Real violations found | False flags | Precision | Recall | F1 |
|---|---|---|---|---|---|
| A: 120B | 22 of 37 | 3 | 88% | 59% | 0.71 |
| B: 9B | 14 of 37 | 4 | 78% | 38% | 0.51 |
| C: 9B + code (ours) | **33 of 37** | **2** | **94%** | **89%** | **0.92** |

Precision = share of the judge's flags that are real violations; recall = share of the real
violations the judge found.

### RQ1, trust: our hybrid judge is more stable than the LLM-only judge

The LLM-only judge (A) is not a reliable grader. Rerun it on the same conversation and, on 95%
of conversations, at least one rule's verdict changes; its 0–100 score moves by a median of
**32 points**. Our hybrid judge (C) changes its verdict less often after harmless edits, even
though it uses a model 13× smaller:

| After a harmless edit… | A: 120B, LLM only | C: 9B + code checks (ours) | Difference |
|---|---|---|---|
| the verdict changes (output judge) | 59% | 52% | **−8 points** |
| the verdict changes (transition judge) | 22% | 14% | **−8 points** |
| a violation is reported that is not there (output judge) | 39% | 32% | **−8 points** |
| a violation is reported that is not there (transition judge) | 10% | 7% | −3 points |

**Bold** = a statistically significant difference. C changes its verdict
less often than A on every one of the four kinds of harmless edit.

**Why it is more stable.** The mechanical rules are decided by code, and code gives the same
answer every time. It reads facts from the conversation (which action came when, what the
customer said, what the booking data shows), and a harmless edit such as renaming an ID or
rewording a message does not change those facts. On these mechanical rules alone, the gap is
large:

| On the mechanical rules only (output judge), after a harmless edit… | A: 120B, LLM only | C: 9B + code checks (ours) |
|---|---|---|
| the verdict changes | 43% | 7% |
| a violation is reported that is not there | 25% | 3% |

What still changes in C is the LLM part, on the rules that need judgement (see the side effect
under RQ3).

### RQ2, cost: a small LLM-only judge loses accuracy

On its own, as an LLM-only judge without code checks (B), the 9B model is **worse at mechanical
rules**: it catches only 34% of planted structural violations (120B: 58%) and 38% of real ones
(120B: 59%), and its verdicts change more between reruns. It is **as good or better at
judgement**, catching 96% of planted opinions.

### RQ3, our hybrid judge: code checks win it back

**C vs B (same 9B model, code checks added):**
- Catches **46 points more** planted structural violations (34% → 80%) and twice as many real
  ones (F1 0.51 → 0.92).
- Rerun flips drop on both judges, and the transition judge's harmless-change flips and false alarms
  drop too. All of these differences are statistically significant.
- On the mechanical rules alone, the code takes harmless-change flips from 27.7% to 7.4% and
  rerun flips from 8.7% to 1.4%.

**C vs A (our small hybrid vs the large LLM-only judge):** C is as good or better on every metric. The
gains in planted recall (+18 points), rerun flips, harmless-change flips and false alarms on the
output judge are all statistically significant; on the transition judge C matches A's recall and is steadier.

**One side effect.** On the rules left to the LLM, C is *less* stable than B: harmless edits
change those verdicts 47% of the time (B: 26%). Almost all of it comes from one rule, *do not
invent information or give opinions*. Given a shorter list of rules, the model reports it far
more often:

| Original conversations (of 150) where the "no opinions" rule is… | A | B | C |
|---|---|---|---|
| reported by majority vote | 17 | 12 | 33 |
| reported on some reruns but not others | 70 | 78 | 95 |

Many verdicts then sit right at the majority line and flip. This also inflates C's 100% recall
on planted opinions. It is why C's overall harmless-change flip rate on the output judge
is 6.5 points above B's, a difference small enough to be noise.

### Did the idea survive? (our pre-set abandon rules)

| Test | Rule | Result |
|---|---|---|
| Do the code checks help? (C vs B) | C must beat B by ≥5 points of planted recall or ≥2 points of flip rate | **Passed:** +46 points structural recall, −3 to −8 points rerun flips |
| Is the small model good enough? (C vs A) | C must beat A by ≥5 points of planted recall or ≥2 points of flip rate | **Passed:** +18 points recall, −8 points harmless-change flips |

### Takeaways

1. **A single LLM-judge run is not a reliable grade.** Rerun it or edit the input harmlessly,
   and the verdict often changes.
2. **Rules that code can check should be checked by code.** Those verdicts become nearly
   deterministic and agree far better with humans.
3. **A 9B model with code checks matches or beats a 120B model alone** on every metric we measured, and
   needs no paid API.
4. **Giving the LLM fewer rules changes how it judges the rest.** A hybrid judge needs its LLM
   part tested again, not just its code.

### Limitations

- We used an open 120B model in place of GPT-5-mini, so we test AgentPex's method, not its
  published numbers.
- Most accuracy numbers come from violations we planted. The real-violation check covers only
  15 conversations, and the labelling guide was written alongside the code checks, so the human
  and the code share one reading of each rule.
- Part of every harmless-change flip rate is ordinary rerun noise; we have not yet measured how
  much.
- Airline only. The code checks are written by hand for this policy and would need rewriting
  for another domain.

---

## Appendix A: How to reproduce

The selected conversations, frozen rules, test set, human labels and all judge outputs are in
this repository, so **steps 1–2 can be skipped**. Start at step 3 to rerun a judge, or at step 5
to rebuild the tables from the saved outputs. Config files: `harness/configs/A.yaml` (120B),
`B.yaml` (9B), `C.yaml` (9B + code checks).

**0. Environment** (Python 3.12, NVIDIA GPU; details in `requirements.txt`)
```bash
conda create -p ./small_judges -c conda-forge --override-channels python=3.12 pip
small_judges/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**1. Data** (optional; outputs are committed)
```bash
./data/download_tau2.sh          # τ²-bench airline results -> data/raw/ (pinned, SHA256-checked)
python3 data/select_traces.py    # -> data/selection.json (150 conversations, seeded)
python3 data/build_traces.py     # -> data/traces/*.json (AgentPex format)
```

**2. Rules and test set** (optional; outputs are committed). Needs the 120B server from step 3.
```bash
small_judges/bin/python data/extract_rules.py --base-url http://localhost:8000/v1 --model gpt-oss-120b
python3 data/freeze_rules.py     # -> data/rules/frozen/
small_judges/bin/python perturb/build_variants.py paraphrase --base-url http://localhost:8000/v1 --model gpt-oss-120b
small_judges/bin/python perturb/build_variants.py build   # -> data/variants/
```

**3. Start the judge model** on port 8000
```bash
# A: gpt-oss-120b on two 40 GB A100s (on one 80 GB GPU, use 0 instead of 0,1)
GPU_UTIL=0.97 scripts/serve_vllm.sh openai/gpt-oss-120b gpt-oss-120b 8000 0,1 65536
# B and C: Qwen3.5-9B on one GPU
HF_FAMILY=qwen VLLM_EXTRA="--reasoning-parser qwen3" \
  scripts/serve_vllm.sh Qwen/Qwen3.5-9B qwen3.5-9b 8000 0 65536
```

**4. Run a judge** (11,180 calls; picks up where it stopped if interrupted)
```bash
small_judges/bin/python harness/run.py --config harness/configs/C.yaml --pilot   # 30-conversation pilot
small_judges/bin/python harness/run.py --config harness/configs/C.yaml           # full run
```
On a Slurm cluster, `scripts/run_config.sbatch` splits a run over many GPUs (see its header);
`harness/progress.py --config C` shows how much is done.

**5. Tables**
```bash
small_judges/bin/python analysis/metrics.py --config C               # -> results/results_C.md
small_judges/bin/python analysis/score_labels.py --configs A B C     # -> results/hand_labels.md
```

**Tests**
```bash
small_judges/bin/python tests/test_llm_judge.py          # the prompt is exactly AgentPex's
small_judges/bin/python tests/test_structural_checks.py  # code checks, unchanged by harmless edits
```

## Appendix B: Repository layout

| Path | What it is |
|---|---|
| `data/traces/`, `data/selection.json` | the 150 conversations (AgentPex format) and how they were chosen |
| `data/rules/frozen/` | the 58 rules every judge uses; `REPAIRS.md` logs every edit |
| `data/variants/`, `data/labels/variants.jsonl` | the 1,118-version test set and what each version contains |
| `data/labels/hand/` | human labels (`label_sheet_1.xlsx`), readable conversations and [labelling instructions](data/labels/hand/README.md) |
| `perturb/` | code that makes the harmless changes and plants the violations |
| `judges/llm_judge.py` | the LLM judge: AgentPex's prompts, plus a list of violated rule numbers |
| `judges/structural_checks.py`, `judges/hybrid_judge.py` | the code checks and the hybrid judge (C) |
| `harness/` | runs a judge over the test set (`run.py`, `configs/`, `progress.py`) |
| `scripts/` | model server (`serve_vllm.sh`) and multi-GPU runs on Slurm |
| `analysis/` | metrics, confidence intervals, human-label comparison and figures; [`analysis/README.md`](analysis/README.md) has the detailed statistics and a fourth judge (D) |
| `results/` | raw judge outputs per config and the tables `results_A.md` … `results_C.md`, `hand_labels.md` |
| `tests/` | checks for the judge prompt and the code checks |
| `third_party/agentpex/` | AgentPex source, unmodified (MIT license) |
