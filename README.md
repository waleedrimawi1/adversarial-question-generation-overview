# Adversarial Question Generation
### Making Multiple-Choice Questions Resistant to Modern LLMs

A graduation project in Computer Engineering, focused on a real engineering problem in the LLM era: production language models can answer ~90% of standard multiple-choice exam questions correctly, undermining academic integrity. This project builds a system that automatically modifies questions to reduce LLM accuracy to ~70% while keeping them fair for human students.

> **Status**: Phase 1 of a multi-phase project — the Action Discovery Pipeline that generates labeled training data. Subsequent phases include classifier training, end-to-end action execution, and human-readability evaluation.

---

## My Contribution

I am responsible for the **Action Discovery Pipeline** (the entire `src/` codebase). My teammates handled the earlier dataset analysis and pattern study (Chapters 2–4 of the report); I am building the engineering pipeline that turns those research findings into labeled training data.

Specifically, I designed and built:

- **LLM orchestration layer** — unified client over a hosted inference API, with automatic retry on rate-limit errors and graceful checkpoint-on-interrupt
- **17 modification actions** — 6 rule-based (pure Python) and 11 LLM-based (each a constrained prompt with structured JSON output)
- **Multi-stage verification pipeline** — structural checks plus an independent LLM verifier that flags multiple-correct or off-concept rewrites
- **Multi-model evaluator** — sends each modified question to 4 LLMs in parallel, parses answers, and applies the labeling rule (≥3 of 4 wrong)
- **Enrichment-Factor-weighted action assigner** — turns the empirical findings from Phase 0 into a balanced assignment algorithm so high-signal actions get more coverage without starving the long tail

This is the first phase of the project; phases still ahead are listed in the [Roadmap](#roadmap).

---

## The Problem

Production LLMs (GPT-5.2, Claude Sonnet 4.5, DeepSeek Chat, Gemini 2.5 Flash) answer 88–90% of standard MCQs correctly. Students can use these tools to bypass exams without learning the material — a growing problem for educators worldwide.

## The Goal

Build a system that **automatically modifies exam questions** to make them harder for AI models while keeping them fair and understandable for human students. **Target: reduce LLM accuracy from ~90% to ~70% or lower.**

## The Approach

A two-stage system:

1. **Classifier** (BERT/RoBERTa + MLP): given a question, predicts which modification "actions" should be applied
2. **Executor** (LLM): applies the predicted actions to rewrite the question

Before the classifier can be trained, it needs labeled data. **That is what the Action Discovery Pipeline produces** — by empirically testing which actions reduce LLM accuracy on which kinds of questions.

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
Patterns over-represented in all-wrong questions — these become the prior for the action assignment algorithm:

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

---

## Pipeline Architecture

```
CSV Dataset
    │
    ▼
data_loader            ── load, parse, stratified sample by topic
    │
    ▼
action_assigner        ── EF-weighted, assigns 5 actions per question
    │
    ▼
For each (question, action):
    ├── actions_rule_based  OR  actions_llm_based   (apply modification)
    ├── verifier                                    (structural + LLM checks)
    └── evaluator                                   (test against 4 LLMs)
    │
    ▼
pipeline               ── checkpoint to JSON + CSV every 5 questions
    │
    ▼
results_analyzer       ── effectiveness report per action / topic / model
```

### Labeling Rule
A modification is labeled `effective (1)` only if **≥ 3 out of 4** evaluation models answer incorrectly. Single-model failures are not enough — the modification must be broadly effective across model families.

### EF-Weighted Assignment
Each question receives exactly 5 actions. The assigner scores every applicable action as:

```
score = EF / (usage_count + 1)
```

This biases assignment toward higher-impact actions while still ensuring full coverage of the action space — critical for downstream classifier training.

### Verification Layers
Every LLM-modified question passes through:
1. **Structural check** — option count, valid answer letter, non-empty stem
2. **Options integrity** — enforced for rule-based actions; relaxed for LLM actions that legitimately rewrite options
3. **Answer-letter validity** — referenced answer must exist in option set
4. **LLM semantic check** — independent verifier model confirms the answer is still uniquely correct

---

## Engineering Decisions

**Three categories of LLM action by options behavior.** Locked actions (e.g., `shorten_question`) must preserve options identically; flexible actions modify only the stem and have option preservation enforced in code; rebuild actions (`add_not_phrasing`, `add_except_phrasing`) require the LLM to fully restructure options to satisfy the inverse-membership requirement of valid NOT/EXCEPT questions. Mixing these behaviors under one prompt template produced systematic failures in early pilots; splitting them resolved it.

**The NOT/EXCEPT structural requirement.** Naively flipping "Which X?" into "Which is NOT X?" while keeping the original options yields N–1 correct answers — the question becomes unsolvable. The rebuild prompt instructs the LLM to replace wrong options with additional category members and designate one non-member as the new correct answer; the verifier independently validates that exactly one option is now correct.

**Resource-conscious design.** All inference uses a free-tier hosted API (100K tokens/day on the modifier model). Two design choices fall out of this:
- Rate-limit retry parses the API's "try again in Xm Ys" message and sleeps accordingly (up to 3 retries); the SDK's own retry is disabled to keep error handling explicit.
- Checkpointing every 5 questions plus graceful Ctrl+C handling lets the pipeline run in chunks across multiple days without losing progress.

**Result records carry full provenance.** Every saved record includes the original stem, options, and correct answer alongside the modified version — so analysis and debugging never require cross-referencing the source CSV.

---

## Roadmap

- [x] **Phase 0** — Pattern analysis of 23,158 questions across 4 LLMs *(team)*
- [x] **Phase 0** — Cross-model error correlation and enrichment analysis *(team)*
- [x] **Phase 1** — Action Discovery Pipeline *(my work, this codebase)*
- [x] **Phase 1** — Pilot run on 173 baseline questions
- [ ] **Phase 2** — Full dataset run on 10,000+ questions
- [ ] **Phase 2** — Combination testing (pairs and triples of actions)
- [ ] **Phase 3** — Classifier training (BERT/RoBERTa + MLP, multi-label)
- [ ] **Phase 4** — End-to-end action execution module
- [ ] **Phase 5** — Human readability evaluation study

---

## Tech Stack

- **Language**: Python 3.10+
- **LLM access**: hosted inference API via OpenAI-compatible SDK
- **Modifier model**: Llama 3.3 70B
- **Verifier model**: GPT-OSS 120B
- **Evaluation models**: GPT-OSS 120B, Llama 3.3 70B, Llama 4 Scout 17B, Qwen3 32B
- **Data**: pandas; results saved as JSON (full detail) + CSV (flat for analysis)
- **Planned**: Hugging Face Transformers, PyTorch (for Phase 3 classifier)
