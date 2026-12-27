"""Pure-Python ROUGE-L F1 scorer that writes results/scores.md."""

import json
from pathlib import Path
import re

DATA_PATH = Path("data/passages.json")
QUESTIONS_PATH = Path("results/questions.jsonl")
OUT_PATH = Path("results/scores.md")
ORDER = ("icl", "rag", "hybrid")
LABELS = {
    "icl": "ICL (k=7)",
    "rag": "RAG (top-1, zero-shot)",
    "hybrid": "Hybrid (k=7 + top-1)",
}
SAMPLE_INDICES = list(range(0, 50, 5))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rouge_l_f1(pred: str, ref: str) -> float:
    # shortcut: token-level ROUGE-L F1 without stemming; upgrade to SummEval/rouge-score for exact paper parity
    p_toks = tokenize(pred)
    r_toks = tokenize(ref)
    if not p_toks or not r_toks:
        return 0.0
    prev = [0] * (len(r_toks) + 1)
    for pt in p_toks:
        curr = [0] * (len(r_toks) + 1)
        for j, rt in enumerate(r_toks, 1):
            curr[j] = prev[j - 1] + 1 if pt == rt else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(p_toks)
    rec = lcs / len(r_toks)
    return (2 * prec * rec) / (prec + rec)


def self_check() -> None:
    assert rouge_l_f1("the cat sat", "the cat sat") == 1.0
    assert rouge_l_f1("the cat sat", "dog ran") == 0.0
    assert rouge_l_f1("", "the cat") == 0.0
    assert abs(rouge_l_f1("the quick brown fox", "the brown fox") - (6 / 7)) < 1e-9
    assert abs(rouge_l_f1("What is the capital?", "what is the capital") - 1.0) < 1e-9


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def main() -> None:
    self_check()

    rows = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in data["passages"]}

    assert len(rows) == 150, f"Expected 150 rows, got {len(rows)}"
    models = {r["model"] for r in rows}
    assert len(models) == 1, f"Expected single model, got {models}"
    model = next(iter(models))
    assert all(r["generated_question"].strip() for r in rows), "Empty generated_question found"
    assert len({(r["passage_id"], r["condition"]) for r in rows}) == 150, "Duplicate rows found"

    by_cond: dict[str, list[float]] = {c: [] for c in ORDER}
    for r in rows:
        score = rouge_l_f1(r["generated_question"], r["reference_question"])
        by_cond[r["condition"]].append(score)

    for c in ORDER:
        assert len(by_cond[c]) == 50, f"Expected 50 rows for {c}, got {len(by_cond[c])}"

    hyb_sample = sorted(
        (r for r in rows if r["condition"] == "hybrid" and r["passage_index"] in SAMPLE_INDICES),
        key=lambda r: r["passage_index"],
    )
    assert len(hyb_sample) == 10, f"Expected 10 sampled hybrid rows, got {len(hyb_sample)}"

    table_lines = [
        "| Condition | N | Mean ROUGE-L F1 (%) |",
        "| :--- | :---: | :---: |",
    ]
    for c in ORDER:
        mean_pct = 100.0 * sum(by_cond[c]) / len(by_cond[c])
        table_lines.append(f"| {LABELS[c]} | {len(by_cond[c])} | {mean_pct:.2f} |")

    md = [
        "# Evaluation Results — Sarkar Replication (arXiv:2501.17397)",
        "",
        f"- **Model:** `{model}` (same model across all 3 conditions)",
        "- **Dataset:** 50 SQuAD v1.1 dev passages (seed 42), 7 held-out few-shot pairs, TF-IDF top-1 retrieval",
        "- **Metric:** Pure-Python token-level ROUGE-L F1 (0–100%, unstemmed, single reference question)",
        "",
        "## Automated Comparison",
        "",
        *table_lines,
        "",
        "## Honest Failure Mode",
        "",
        "*(TODO — human writes one concrete failure mode observed in the generated outputs or retrieval.)*",
        "",
        "## Human Answerability Ratings (10 Hybrid Questions)",
        "",
        "Rate each question from **1** (unanswerable from the target passage) to **5** (clearly answerable from the target passage).",
        "",
        "| # | Idx | Article | Hybrid Question | Answerability (1-5) | Notes |",
        "| :---: | :---: | :--- | :--- | :---: | :--- |",
    ]

    for num, r in enumerate(hyb_sample, 1):
        md.append(
            f"| {num} | {r['passage_index']} | {_cell(r['title'])} | "
            f"{_cell(r['generated_question'])} |  |  |"
        )

    md.extend(
        [
            "",
            "<details>",
            "<summary>Target passages &amp; reference questions for rating</summary>",
            "",
        ]
    )
    for num, r in enumerate(hyb_sample, 1):
        target = by_id[r["passage_id"]]["context"]
        md.extend(
            [
                f"### {num}. [{r['passage_index']}] {r['title']}",
                "",
                f"- **Retrieved:** `{r['retrieved_title']}` (cosine=`{r['retrieved_score']}`)",
                f"- **Reference Q:** {r['reference_question']}",
                f"- **Hybrid Q:** {r['generated_question']}",
                "",
                f"> {target}",
                "",
            ]
        )
    md.append("</details>\n")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(md), encoding="utf-8")

    print("\n".join(table_lines))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
