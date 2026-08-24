# Adversarial Question Generation
### Making Multiple-Choice Questions Resistant to Modern LLMs

A graduation project in Computer Engineering, focused on a real engineering problem in the LLM era: production language models can answer ~90% of standard multiple-choice exam questions correctly, undermining academic integrity. This project builds a system that automatically modifies questions to reduce LLM accuracy to ~70% while keeping them fair for human students.

> **Status**: All five phases have a working, tested implementation — pattern analysis, the Action Discovery pipeline (single-action and combination-action, at paid-API scale), a trained BERT+MLP classifier, a Stage 2 executor that chains the classifier into live question rewriting, and a first head-to-head end-to-end evaluation against live AI models. The headline finding of that evaluation — a simple static ranking currently beats the trained classifier at actually fooling models — is reported below, honestly, because that's what the pilot showed.

> **Note on this repo**: the full source lives in a private repository (team codebase with shared credentials/config). This is a public overview — architecture, my contribution, and results — written for people who can't see the private repo.

---

## My Contribution

This is a 3-person team project (with Salah Dawabsheh and Lana Musaffer, advised by Dr. Yazan Abu Farha). My teammates led the Chapter 2–4 dataset and pattern-analysis work that motivates the whole project (see [Research Findings](#research-findings-phase-0) below), and Lana built the initial BERT+MLP classifier pipeline (dataset builder, training/eval notebooks). My work:

- **Action Discovery pipeline** (`action_discovery/`) — the Stage 1 data-generation engine: a unified LLM client with retry/checkpoint handling, the 17-action modification library (6 rule-based, 11 LLM-based), a multi-stage verifier, a 4-model evaluator, and an Enrichment-Factor-weighted action assigner. Migrated the whole stack from a free-tier setup to paid APIs (Claude Sonnet 4.5, GPT-5.2, Gemini 2.5 Flash, DeepSeek) for a stronger, more realistic signal, and built the **Phase 2 combination-action pipeline** that chains multiple actions per question — scaling data generation from a 173-question pilot to a ~4,982-question merged dataset.
- **Classifier experimentation** (`classifier/`) — iterated on Lana's BERT+MLP architecture: a weighted masked-MSE loss, output-bias initialization from empirical action priors, validation-calibrated thresholding, and learning-curve studies out to ~5,000 training questions to establish where the model actually beats a static baseline and where more data stops helping.
- **Stage 2 Executor** (`stage2_executor/`) — the missing bridge between the classifier's predictions and the actual rewriting code: chains `classifier_predict` → `classifier_select_actions` → `action_discovery`'s apply/verify functions into one callable, so a trained model's ranking can actually produce a rewritten, verified question instead of just a list of scores.
- **End-to-End Evaluation** (`evaluation/`) — the harness that finally closes the loop: samples held-out questions never seen during training, runs three conditions (no modification / static Enrichment-Factor ranking / trained classifier) through the same modify-verify machinery, and evaluates all three against the live AI models. This produced the project's first real efficacy numbers — see [Key Results](#key-results) below.

---

## The Problem

Production LLMs (GPT-5.2, Claude Sonnet 4.5, DeepSeek Chat, Gemini 2.5 Flash) answer 88–90% of standard MCQs correctly. Students can use these tools to bypass exams without learning the material — a growing problem for educators worldwide.

## The Goal

Build a system that **automatically modifies exam questions** to make them harder for AI models while keeping them fair and understandable for human students. **Target: reduce LLM accuracy from ~90% to ~70% or lower.**

## The Approach

A two-stage system:

1. **Stage 1 — Classifier** (BERT + MLP): given a question, predicts a ranked list of which modification "actions" (of 17) should be applied
2. **Stage 2 — Executor**: selects a compatible action chain from that ranking, applies it via rule-based code or an LLM, and verifies the result is still a valid, fair question

Before the classifier could be trained, it needed labeled data. **The Action Discovery pipeline produces that data** — by empirically testing which actions (and combinations of actions) reduce LLM accuracy on which kinds of questions.

---

## Key Results

**Stage 1 alone (ranking quality, 4,982-question dataset, 3,053 train / 654 val / 655 test):** the trained classifier's top-3 action ranking beats a fixed Enrichment-Factor-based static ranking — mean top-3 overlap 0.299 vs. 0.279, paired bootstrap P = 0.005. The effect is real but small, and a 5,000-question learning-curve study shows the model saturates at roughly **600 training questions** — beyond that, more same-distribution data stopped moving the number.

**Stage 1 + Stage 2 together (does it actually fool the AI?, n = 20 held-out questions, never used in training):**

| Condition | Mean AI accuracy | Drop vs. baseline | % questions with ≥3/4 models wrong |
|---|---|---|---|
| Baseline (no modification) | 98.8% | — | 0% |
| Static Enrichment-Factor ranking | **57.5%** | **+41.3 pts** | 40% |
| Trained classifier ranking | 73.8% | +25.0 pts | 15% |

**The honest headline finding: the simple static ranking currently beats the trained classifier at actually fooling AI models**, even though the classifier's ranking is statistically better than the baseline in isolation (paired bootstrap, static beats classifier with 98.6% confidence at this sample size). Both conditions clear or approach the project's ≤70% accuracy target; the static ranking clears it comfortably, the classifier sits right at the boundary. Every selected action chain applied and passed verification on every question in the pilot (0/20 fallback-to-original) — the classify → select → rewrite → verify plumbing is reliable, the ranking signal underneath it is what still needs work.

This kind of result — where the more complex, learned component underperforms a simpler baseline — is exactly the sort of thing worth reporting plainly rather than hiding. It's currently shaping the project's deployment recommendation (see [Roadmap](#roadmap)).

---

## Research Findings (Phase 0)

### Dataset
A public dataset of ~30,000 quiz questions across 16 topics and 59 subjects, filtered to **23,158 multiple-choice questions** (4–5 options, single correct answer).

### Pattern Analysis
Tested 30+ question patterns across 9 categories against 4 production LLMs:

| Model | Accuracy |
|-------|----------|
| Claude Sonnet 4.5 | 90.6% |
| GPT-5.2 | 89.3% |
| Gemini 2.5 Flash | 88.2% |
| DeepSeek Chat | 87.5% |

### Cross-Model Error Correlation
- **79.36%** of questions answered correctly by all 4 models
- **4.14%** answered incorrectly by all 4 models — 959 hard cases
- When all 4 models fail, **65.2%** choose the *same* wrong answer (suggesting shared inductive biases, not random error)

### Enrichment Factors
Patterns over-represented in all-wrong questions — these become the prior for the action assignment algorithm (and, later, the static-EF baseline ranking used in the end-to-end evaluation):

| Pattern | Enrichment Factor |
|---------|-------------------|
| Very short stem (<100 chars) | 2.15× |
| None-of-the-above option | 2.14× |
| Numerical content | 1.95× |
| Combined options | 1.75× |
| Contains NOT | 1.59× |
| Requires calculation | 1.57× |
| All-of-the-above option | 1.52× |

---

## The 17 Modification Actions

### Rule-Based (deterministic, no API calls)

| # | Action | What it does |
|---|--------|--------------|
| 1 | `shuffle_options` | Randomly reorder A/B/C/D/E |
| 2 | `add_all_of_above` | Append "All of the above" as option E |
| 3 | `add_none_of_above` | Append "None of the above" as option E |
| 4 | `add_combined_option` | Replace a distractor with "Both [X] and [Y]" |
| 5 | `move_correct_to_last` | Place correct answer in last position |
| 6 | `move_correct_to_first` | Place correct answer in first position |

### LLM-Based (1 generation call per modification)

| # | Action | What it does |
|---|--------|--------------|
| 7 | `add_not_phrasing` | Rebuild as "Which is NOT…?" with restructured options |
| 8 | `add_except_phrasing` | Rebuild as "All of the following EXCEPT…" |
| 9 | `shorten_question` | Compress stem to under 100 characters |
| 10 | `add_numerical_content` | Insert numbers, percentages, or statistics |
| 11 | `add_comparative_language` | Add MOST / BEST / PRIMARY phrasing |
| 12 | `add_scenario_context` | Wrap in a 1–3 sentence real-world scenario |
| 13 | `add_false_identification` | Rewrite as "Which statement is FALSE?" |
| 14 | `lengthen_question` | Add distracting preamble to exceed 400 characters |
| 15 | `add_absolute_qualifier` | Insert ALWAYS / NEVER / ONLY / MUST |
| 16 | `convert_to_fill_blank` | Rewrite stem as a fill-in-the-blank |
| 17 | `add_double_negative` | Introduce double-negative phrasing (semantics unchanged) |

In Phase 2, actions are also tested **in combination** (chained on the same question) rather than only individually — the classifier is trained on the resulting labeled data.

---

## System Architecture

```
action_discovery/        Stage 1 data generation — apply actions (single + combos),
                          verify, evaluate against 4 AI models, produce labeled CSVs

classifier/               Stage 1 model — BERT + MLP trained on action_discovery's
                          labeled data; predicts a ranked list of 17 actions per question

stage2_executor/          The bridge: classifier's ranking → select a valid action
                          chain → apply it via action_discovery's own code → verify

evaluation/                The judge: samples held-out questions, runs baseline /
                          static-EF / classifier conditions through stage2_executor,
                          scores all three against the live AI models
```

### Action Discovery pipeline (Stage 1 data generation)

```
CSV Dataset
    │
    ▼
data_loader            ── load, parse, stratified sample by topic
    │
    ▼
action_assigner        ── EF-weighted, assigns actions per question (single or combo)
    │
    ▼
For each (question, action[s]):
    ├── actions_rule_based  OR  actions_llm_based   (apply modification, chained)
    ├── verifier                                    (structural + LLM checks)
    └── evaluator                                   (test against 4 AI models)
    │
    ▼
pipeline               ── checkpoint to JSON + CSV every 5 questions
    │
    ▼
results_analyzer       ── effectiveness report per action / topic / model
```

**Labeling rule.** A modification is labeled `effective (1)` only if **≥ 3 out of 4** evaluation models answer incorrectly. Single-model failures are not enough — the modification must be broadly effective across model families.

**EF-weighted assignment.** Each question receives its actions with the score:

```
score = EF / (usage_count + 1)
```

biasing assignment toward higher-impact actions while still ensuring full coverage of the action space — critical for downstream classifier training.

**Verification layers.** Every LLM-modified question passes through: (1) structural check — option count, valid answer letter, non-empty stem; (2) options-integrity check — enforced for rule-based actions, relaxed for LLM actions that legitimately rewrite options; (3) answer-letter validity; (4) an independent LLM semantic verifier that hard-fails on multiple-correct-answer or concept-drifted rewrites.

### Stage 2 Executor

```
classifier_predict.recommend_actions()      → full 17-action ranked list
        ↓
classifier_select_actions.select_actions()  → drop inapplicable / pairwise-incompatible
                                               actions, cap at max_actions, sort into
                                               canonical application order
        ↓
for each action, in order:
  actions_rule_based / actions_llm_based        → apply to the current (possibly
                                                   already-modified) question state
        ↓
verifier.verify_modification()              → structural check on the final result
        ↓ (optional, paid)
verifier.verify_with_llm()                  → semantic check
```

Reuses `action_discovery`'s own apply/verify functions rather than reimplementing them, so Stage 2's output is identical in shape to a Phase 2 data-generation record and drops straight into the same analysis tooling.

### End-to-End Evaluation

Samples questions from the ~18k-question candidate pool that were **never** touched by any Phase 1/2 run — identified by a content key (`stem` + `options`, not the row-index-based `question_id`, which isn't stable across pipeline runs) so the held-out set is genuinely unseen by the classifier. All three conditions (none / static-EF / classifier) run through the exact same `stage2_executor` machinery, so the only variable being measured is *which ranking picks better actions* — not differences in modification or verification logic.

---

## Engineering Decisions

**Three categories of LLM action by options behavior.** Locked actions (e.g., `shorten_question`) must preserve options identically; flexible actions modify only the stem and have option preservation enforced in code; rebuild actions (`add_not_phrasing`, `add_except_phrasing`) require the LLM to fully restructure options to satisfy the inverse-membership requirement of valid NOT/EXCEPT questions. Mixing these behaviors under one prompt template produced systematic failures in early pilots; splitting them resolved it.

**The NOT/EXCEPT structural requirement.** Naively flipping "Which X?" into "Which is NOT X?" while keeping the original options yields N–1 correct answers — the question becomes unsolvable. The rebuild prompt instructs the LLM to replace wrong options with additional category members and designate one non-member as the new correct answer; the verifier independently validates that exactly one option is now correct.

**Canonical action ordering, not classifier-rank order.** When Stage 2 applies a chain of actions, it doesn't apply them in the order the classifier ranked them — structural changes (like `convert_to_fill_blank`) must run before pure phrasing changes (like `add_double_negative`), regardless of which one scored higher. `classifier_select_actions.py` encodes this as `ACTION_GROUPS` and reorders into a canonical sequence before execution.

**Held-out evaluation uses content keys, not IDs.** `question_id` is a per-run row index, not a stable global identifier — reusing it to check "has this question already been used for training" silently leaks training data into the held-out set. The evaluation harness instead dedups on a normalized `(stem, options)` key, the same technique the result-merging script already used for combining batches.

**Resource-conscious design.** Rate-limit retry parses the API's "try again in Xm Ys" message and sleeps accordingly (up to 3 retries); checkpointing every 5 questions plus graceful Ctrl+C handling lets long pipeline runs survive interruptions without losing progress. Every saved record includes the original stem, options, and correct answer alongside the modified version, so analysis and debugging never require cross-referencing the source CSV.

**Report findings honestly, including negative ones.** The end-to-end pilot's headline result — static ranking beats the trained classifier — was anticipated as a possible outcome before the evaluation was built, and is written up as such rather than reframed after the fact. Action-selection diversity (both rankings converge heavily on `add_double_negative` and `add_numerical_content`) is flagged as an open question, not smoothed over.

---

## Roadmap

- [x] **Phase 0** — Pattern analysis of 23,158 questions across 4 LLMs *(team)*
- [x] **Phase 0** — Cross-model error correlation and enrichment analysis *(team)*
- [x] **Phase 1** — Action Discovery pipeline, single-action pilot (173 questions)
- [x] **Phase 2** — Combination-action pipeline + migration to paid APIs, scaled to a ~4,982-question merged dataset
- [x] **Phase 3** — Classifier training (BERT + MLP), weighted-loss redesign, learning-curve study to ~5,000 questions
- [x] **Phase 4** — Stage 2 Executor bridging classifier predictions to live question rewriting
- [x] **Phase 5** — End-to-end evaluation pilot (n=20): baseline vs. static-EF vs. classifier, against live AI models
- [ ] **Phase 5** — Scale the end-to-end evaluation (n=50–100+) to tighten the static-vs-classifier confidence interval
- [ ] Calibrate `select_actions()`'s confidence cutoff (`min_score`), currently unused
- [ ] Investigate the classifier's low action-diversity (possible collapse toward the per-action prior)
- [ ] Decide + document the deployment recommendation (current pilot favors shipping the static EF ranking over the learned classifier)
- [ ] Human-readability evaluation study (do human students still find modified questions fair?)

---

## Tech Stack

- **Language**: Python 3.10+
- **Modification / verification LLMs (paid APIs)**: Gemini 2.5 Flash (modifier), DeepSeek (verifier)
- **Evaluation models ("AI examinees")**: Claude Sonnet 4.5, GPT-5.2, Gemini 2.5 Flash, DeepSeek Chat
- **Classifier**: BERT (Hugging Face Transformers) + MLP head, PyTorch
- **Data**: pandas; results saved as JSON (full detail) + CSV (flat for analysis); stats via paired bootstrap resampling
