"""Retrieve top-1 TF-IDF context and generate questions via Gemini REST API."""

import argparse
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

from prompts import CONDITIONS, build_prompt

DATA_PATH = Path("data/passages.json")
OUT_PATH = Path("results/questions.jsonl")
DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_RETRIES = 5
CALL_DELAY = 4.0


def build_retriever(corpus: list[dict]):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["context"] for c in corpus])
    return vectorizer, matrix


def retrieve_top1(
    target_context: str,
    corpus: list[dict],
    vectorizer: TfidfVectorizer,
    matrix,
) -> tuple[dict, float]:
    query = vectorizer.transform([target_context])
    scores = (matrix @ query.T).toarray().ravel()
    target_norm = target_context.strip()
    for i, doc in enumerate(corpus):
        if doc["context"].strip() == target_norm:
            scores[i] = -1.0
    best_idx = int(scores.argmax())
    best_doc = corpus[best_idx]
    assert best_doc["context"].strip() != target_norm, "Retriever returned target passage"
    return best_doc, float(scores[best_idx])


def load_done(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    done: set[tuple[str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done.add((row["passage_id"], row["condition"]))
    return done


def _backoff_seconds(resp: requests.Response | None, attempt: int) -> float:
    if resp is not None:
        retry_after = resp.headers.get("Retry-After", "").strip()
        if retry_after.isdigit():
            return min(float(retry_after), 30.0)
    return float(min(2**attempt, 30))


def call_gemini(prompt: str, api_key: str, model: str) -> str:
    url = API_URL.format(model=model)
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    gen_cfg: dict = {"temperature": 0.2, "maxOutputTokens": 1024}
    if model.startswith("gemini-2.5-flash"):
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }

    # shortcut: sequential REST calls with simple backoff; upgrade to async/rate-limiter beyond 50 passages
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"Gemini request failed: {exc}") from None
            time.sleep(_backoff_seconds(None, attempt))
            continue

        if resp.status_code == 200:
            body = resp.json()
            try:
                parts = body["candidates"][0]["content"]["parts"]
            except (KeyError, IndexError, TypeError):
                raise RuntimeError(f"Unexpected Gemini response: {body}") from None
            finish = body["candidates"][0].get("finishReason")
            text = " ".join(
                p.get("text", "") for p in parts if not p.get("thought")
            )
            text = " ".join(text.split())
            if finish == "MAX_TOKENS":
                raise RuntimeError(f"Gemini output truncated (MAX_TOKENS): {text!r}")
            if not text:
                raise RuntimeError(f"Empty Gemini output: {body}")
            return text

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Gemini HTTP {resp.status_code} after {MAX_RETRIES} attempts: {resp.text[:300]}"
                )
            wait = _backoff_seconds(resp, attempt)
            print(f"  [retry {attempt + 1}/{MAX_RETRIES}] HTTP {resp.status_code}, sleeping {wait:.0f}s", flush=True)
            time.sleep(wait)
            continue

        raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")

    raise RuntimeError("Gemini retry loop exhausted")


def run_self_check(data: dict) -> None:
    few_shot = data["few_shot"]
    corpus = data["corpus"]
    passages = data["passages"]
    assert len(few_shot) == 7, f"Expected 7 few-shot examples, got {len(few_shot)}"

    vectorizer, matrix = build_retriever(corpus)
    sample_ret = None
    for item in passages[:10]:
        doc, score = retrieve_top1(item["context"], corpus, vectorizer, matrix)
        assert doc["context"].strip() != item["context"].strip()
        assert score >= 0.0
        if sample_ret is None:
            sample_ret = (item["title"], doc["title"], score, doc["context"])

    p0 = passages[0]["context"]
    for cond in CONDITIONS:
        build_prompt(
            cond,
            p0,
            few_shot=few_shot if cond in ("icl", "hybrid") else None,
            retrieved=sample_ret[3] if cond in ("rag", "hybrid") else None,
        )

    assert load_done(Path("results/__nonexistent__.jsonl")) == set()
    print(
        f"Sample retrieval: {sample_ret[0]} -> {sample_ret[1]} "
        f"(cosine={sample_ret[2]:.4f})"
    )
    print("generate.py self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Max eval passages to run")
    parser.add_argument("--self-check", action="store_true", help="Run offline checks only")
    args = parser.parse_args()

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    few_shot = data["few_shot"]
    assert len(few_shot) == 7, f"Expected 7 few-shot examples, got {len(few_shot)}"

    if args.self_check:
        run_self_check(data)
        return

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer")

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not api_key or api_key == "your_gemini_api_key_here":
        raise SystemExit("Set a valid GEMINI_API_KEY in .env before running generate.py")

    eval_passages = data["passages"][: args.limit]
    corpus = data["corpus"]
    vectorizer, matrix = build_retriever(corpus)
    done = load_done(OUT_PATH)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total = len(eval_passages) * len(CONDITIONS)
    step = 0

    with OUT_PATH.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(eval_passages):
            ret_doc, ret_score = retrieve_top1(item["context"], corpus, vectorizer, matrix)
            for cond in CONDITIONS:
                step += 1
                key = (item["id"], cond)
                if key in done:
                    print(f"[{step}/{total}] skip idx={idx} {cond} ({item['title']})", flush=True)
                    continue

                prompt = build_prompt(
                    cond,
                    item["context"],
                    few_shot=few_shot if cond in ("icl", "hybrid") else None,
                    retrieved=ret_doc["context"] if cond in ("rag", "hybrid") else None,
                )
                question = call_gemini(prompt, api_key, model)
                row = {
                    "passage_index": idx,
                    "passage_id": item["id"],
                    "title": item["title"],
                    "condition": cond,
                    "model": model,
                    "reference_question": item["question"],
                    "generated_question": question,
                    "retrieved_id": ret_doc["id"] if cond in ("rag", "hybrid") else None,
                    "retrieved_title": ret_doc["title"] if cond in ("rag", "hybrid") else None,
                    "retrieved_score": round(ret_score, 4) if cond in ("rag", "hybrid") else None,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                done.add(key)
                print(f"[{step}/{total}] idx={idx} {cond} ({item['title']}): {question}", flush=True)
                if step < total:
                    time.sleep(CALL_DELAY)


if __name__ == "__main__":
    main()
