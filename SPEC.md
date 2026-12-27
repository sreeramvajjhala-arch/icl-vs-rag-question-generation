# SPEC — Sarkar replication (ICL vs RAG vs Hybrid question generation)

## 1. What and why
Replicate Maity, Deroy & Sarkar (2025), arXiv:2501.17397, at laptop scale.
Claim: GPT-4 ICL (best automated metrics at k=7) and RAG+ICL hybrid
(best on most human-rated quality metrics) beat fine-tuned T5-large/BART-large
for educational question generation.
Nuance: on Answerability, ICL k=7 (3.31) edges Hybrid (3.20); RAG 2.90.
Output is proof of work for a cold mail to Prof. Sarkar — credibility > scale.

## 2. Scope (fixed, do not expand)
- ~50 SQuAD v1.1 dev passages, 1 per article where possible, seed 42.
- 7 held-out few-shot pairs (k=7), zero context/article overlap with eval.
- TF-IDF corpus: remaining dev paragraphs, top-1 retrieval, exclude target.
- Same Gemini model (gemini-3.5-flash-lite, REST via requests) for all conditions.
- CPU only. No SDK installs. Key from .env, never committed.

## 3. Conditions (only context changes)
1. ICL: instruction + 7 few-shot (passage -> question) + target passage.
2. RAG: instruction + retrieved related passage + target passage, zero-shot.
3. Hybrid: instruction + 7 few-shot + retrieved passage + target passage.
Identical instruction template across all three. One question per call.

## 4. Files (build in order, explain before writing)
- .gitignore (.env first) + .env.example        [done]
- load_data.py -> data/passages.json            [done, verified]
- prompts.py: build_prompt(condition, passage, few_shot, retrieved)
- generate.py: --limit flag, writes results/questions.jsonl
  (one row per passage x condition, resume-safe: skip done rows)
- score.py: pure-python ROUGE-L vs reference, writes results/scores.md
- README.md: claim, method, table, failure mode, honest scope

## 5. Gates (hard stops)
- --limit 10 smoke test first. Human eyeballs 5 hybrid questions.
  Broken -> fix prompts.py, show diff, re-run smoke. No --limit 50 before this.
- Prompt changes always shown as diffs first.
- .env never committed, never printed.

## 6. Evaluation
- ROUGE-L per condition (mean over 50), 3-row table in scores.md.
- Human hand-rates 10 hybrid questions 1-5 answerability (in scores.md).
- One honest failure mode written by human under the table.

## 7. Honest scope (must appear in README)
- Gemini 3.5 Flash-Lite, not GPT-4. TF-IDF retrieval, not dense.
- SQuAD factoid questions, not paper's EduProbe; ROUGE-L vs single
  reference is noisy, expect low absolute numbers.
- Same-model ablation (paper's RAG used fine-tuned BART-large) — cleaner.
- 50 passages, not full dataset. Retrieval corpus may contain same-article
  paragraphs as few-shot (no exact context overlap).

## 8. Definition of done
- scores.md has 3-row ROUGE-L table + 10 hand ratings + failure mode.
- README tells claim -> method -> result -> scope in one screen.
- Repo public, .env absent from history, results reproducible from README.
