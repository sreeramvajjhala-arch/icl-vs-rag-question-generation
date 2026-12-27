"""Download SQuAD v1.1 dev and build a deterministic, leak-free data/passages.json."""

import json
from pathlib import Path
import random
import requests

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
RAW_PATH = Path("data/dev-v1.1.json")
OUT_PATH = Path("data/passages.json")
SEED = 42
N_FEW_SHOT = 7
N_EVAL = 50


def load_squad() -> dict:
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(SQUAD_URL, timeout=60)
        resp.raise_for_status()
        RAW_PATH.write_bytes(resp.content)
    return json.loads(RAW_PATH.read_text(encoding="utf-8"))


def main() -> None:
    raw = load_squad()
    seen_contexts: set[str] = set()
    articles: dict[str, list[dict]] = {}
    all_items: list[dict] = []

    for article in raw["data"]:
        title = article["title"]
        items: list[dict] = []
        for para in article["paragraphs"]:
            context = para["context"].strip()
            if not context or context in seen_contexts or not para["qas"]:
                continue
            # shortcut: uses first QA pair per paragraph; upgrade to all references for multi-ref ROUGE-L
            qa = para["qas"][0]
            question = qa["question"].strip()
            if not question:
                continue
            seen_contexts.add(context)
            item = {
                "id": qa["id"],
                "title": title,
                "context": context,
                "question": question,
            }
            items.append(item)
            all_items.append(item)
        if items:
            articles[title] = items

    titles = sorted(articles)
    rng = random.Random(SEED)
    rng.shuffle(titles)

    few_shot = [rng.choice(articles[t]) for t in titles[:N_FEW_SHOT]]

    eval_pools = []
    for t in titles[N_FEW_SHOT:]:
        pool = list(articles[t])
        rng.shuffle(pool)
        eval_pools.append(pool)

    passages: list[dict] = []
    round_idx = 0
    while len(passages) < N_EVAL:
        added = False
        for pool in eval_pools:
            if round_idx < len(pool):
                passages.append(pool[round_idx])
                added = True
                if len(passages) == N_EVAL:
                    break
        if not added:
            break
        round_idx += 1

    few_shot_contexts = {x["context"] for x in few_shot}
    passage_contexts = {x["context"] for x in passages}
    few_shot_titles = {x["title"] for x in few_shot}
    passage_titles = {x["title"] for x in passages}

    corpus = [
        {"id": x["id"], "title": x["title"], "context": x["context"]}
        for x in all_items
        if x["context"] not in few_shot_contexts
    ]
    corpus_contexts = {x["context"] for x in corpus}

    assert len(few_shot) == N_FEW_SHOT, f"Expected {N_FEW_SHOT} few-shot items, got {len(few_shot)}"
    assert len(passages) == N_EVAL, f"Expected {N_EVAL} eval passages, got {len(passages)}"
    assert len(few_shot_contexts) == N_FEW_SHOT, "Duplicate context in few_shot"
    assert len(passage_contexts) == N_EVAL, "Duplicate context in passages"
    assert few_shot_contexts.isdisjoint(passage_contexts), "Context leakage between few_shot and passages"
    assert few_shot_contexts.isdisjoint(corpus_contexts), "Context leakage between few_shot and corpus"
    assert few_shot_titles.isdisjoint(passage_titles), "Article leakage between few_shot and passages"
    assert all(x["context"] and x["question"] for x in few_shot + passages), "Empty context or question"
    assert len(corpus) > N_EVAL, "Corpus unexpectedly small"

    payload = {
        "seed": SEED,
        "source": "SQuAD v1.1 dev",
        "few_shot": few_shot,
        "passages": passages,
        "corpus": corpus,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Articles: {len(titles)} | Few-shot: {len(few_shot)} ({len(few_shot_titles)} articles) | "
        f"Eval: {len(passages)} ({len(passage_titles)} articles) | Corpus: {len(corpus)}"
    )
    print(f"Sample eval [{passages[0]['title']}]: {passages[0]['question']}")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
