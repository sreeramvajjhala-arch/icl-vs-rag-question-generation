# Sarkar Replication — ICL vs RAG vs Hybrid Question Generation

A small, laptop-scale replication of **Maity, Deroy & Sarkar (2025)**, *"Leveraging In-Context Learning and Retrieval-Augmented Generation for Automatic Question Generation in Educational Domains"* ([arXiv:2501.17397](https://arxiv.org/abs/2501.17397)).

## Claim

The paper reports that **GPT-4 ICL (`k=7`)** achieves the best automated metrics (ROUGE-L **55.95**) and a **RAG+ICL Hybrid (`k=5, m=5`)** achieves the best scores on 4 of 5 human evaluation metrics, both outperforming fine-tuned T5-large and BART-large baselines. One nuance in Table 2: on **Answerability**, ICL (`k=7`, **3.31**) edges Hybrid (**3.20**; RAG **2.90**).

## Method

Same-model controlled ablation on CPU only:

- **Dataset:** 50 SQuAD v1.1 dev passages sampled deterministically (`seed=42`, round-robin across 41 articles).
- **Few-shot holdout:** 7 pairs (`k=7`) from 7 separate articles — zero context or article overlap with eval.
- **Retrieval:** `TfidfVectorizer(stop_words="english")` top-1 cosine retrieval over the remaining 2,060 dev paragraphs, always excluding the target passage.
- **Model & Prompts:** `gemini-3.5-flash-lite` via REST (`requests`) across all 3 conditions. Identical instruction template (`prompts.py`); only the context block changes:
  1. **ICL (`k=7`):** 7 few-shot `(passage -> question)` examples.
  2. **RAG (top-1, zero-shot):** retrieved related passage, no examples.
  3. **Hybrid (`k=7` + top-1):** 7 few-shot examples + retrieved related passage.

## Results

Pure-Python token-level ROUGE-L F1 (0–100%, unstemmed, single reference question; full details and ratings in [`results/scores.md`](results/scores.md)):

| Condition | N | Mean ROUGE-L F1 (%) |
| :--- | :---: | :---: |
| ICL (k=7) | 50 | 27.13 |
| RAG (top-1, zero-shot) | 50 | 25.50 |
| Hybrid (k=7 + top-1) | 50 | 25.71 |

The rank order (**ICL > Hybrid > RAG**) matches Table 1 of the paper, though the 1.63-point spread across 50 single-reference passages is small.

**Human answerability (10 evenly spaced hybrid questions, 1–5 scale):** **3.50 / 5.0** (`4, 4, 2, 4, 3, 4, 3, 4, 3, 4`).

## Honest Failure Modes

1. **Redundant / shallow retrieval:** TF-IDF top-1 usually returned a sibling paragraph from the same article, and on several passages the hybrid question matched ICL verbatim. Where it differed, questions skewed toward the easiest fact (e.g., *"What is the longest river in Germany?"* from a paragraph on tributaries and discharge) rather than the specific point in the reference question.
2. **Factual misframing (`Teacher`, idx 10, rated 2/5):** Hybrid asked *"What alternative to formal education is mentioned as taking place in some countries?"*, whereas the passage explicitly calls home schooling a form of formal education (*"In some countries, formal education can take place through home schooling"*), contrasting it with informal learning.

## Honest Scope

- **Model & retrieval:** `gemini-3.5-flash-lite` (not GPT-4) and TF-IDF top-1 retrieval (not dense FAISS).
- **Dataset & metric:** SQuAD v1.1 factoid questions (not NCERT-based EduProbe). Single-reference, unstemmed token-level ROUGE-L is noisy, so absolute scores (~25–27%) are much lower than the paper's.
- **Cleaner ablation:** Using the same LLM across all 3 conditions isolates context effects more cleanly than the paper's RAG-only condition (which used fine-tuned BART-large).
- **Scale & corpus:** 50 passages, not the full dataset. The retrieval corpus excludes exact few-shot contexts (zero exact overlap) but may retain other paragraphs from the 7 few-shot articles.

## Reproduce

```bash
pip install requests python-dotenv scikit-learn
python load_data.py
cp .env.example .env  # set GEMINI_API_KEY
python generate.py --limit 10   # smoke test
python generate.py --limit 50   # full run (resume-safe)
python score.py                 # writes results/scores.md
```

Note: `score.py` regenerates the automated table and blank rating sheet in `results/scores.md`; the committed `results/scores.md` already includes the hand ratings and failure modes.
