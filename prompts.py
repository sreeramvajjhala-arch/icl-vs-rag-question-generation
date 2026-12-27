"""Prompt builder for the three controlled conditions: ICL, RAG, Hybrid."""

CONDITIONS = ("icl", "rag", "hybrid")

INSTRUCTION = (
    "Read the target passage and generate one clear, answerable question "
    "based on it. Output only the question, with no preamble, numbering, "
    "or answer."
)


def build_prompt(
    condition: str,
    passage: str,
    few_shot: list[dict] | None = None,
    retrieved: str | None = None,
) -> str:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
    if not passage or not passage.strip():
        raise ValueError("passage must be non-empty")
    if condition in ("icl", "hybrid") and not few_shot:
        raise ValueError(f"few_shot examples are required for condition={condition!r}")
    if condition in ("rag", "hybrid") and (not retrieved or not retrieved.strip()):
        raise ValueError(f"retrieved passage is required for condition={condition!r}")

    parts = [INSTRUCTION]

    if condition in ("icl", "hybrid"):
        examples = "\n\n".join(
            f"Passage: {ex['context'].strip()}\nQuestion: {ex['question'].strip()}"
            for ex in few_shot
        )
        parts.append(f"Examples:\n\n{examples}")

    if condition in ("rag", "hybrid"):
        parts.append(f"Related Passage (background context):\n{retrieved.strip()}")

    parts.append(f"Target Passage:\n{passage.strip()}\n\nQuestion:")
    return "\n\n".join(parts)


if __name__ == "__main__":
    import json
    from pathlib import Path

    data = json.loads(Path("data/passages.json").read_text(encoding="utf-8"))
    p0 = data["passages"][0]["context"]
    fs = data["few_shot"]
    ret = next(c["context"] for c in data["corpus"] if c["context"] != p0)
    suffix = f"Target Passage:\n{p0.strip()}\n\nQuestion:"

    p_icl = build_prompt("icl", p0, few_shot=fs)
    p_rag = build_prompt("rag", p0, retrieved=ret)
    p_hyb = build_prompt("hybrid", p0, few_shot=fs, retrieved=ret)

    for p in (p_icl, p_rag, p_hyb):
        assert p.startswith(INSTRUCTION)
        assert p.endswith(suffix)

    assert all(ex["question"] in p_icl for ex in fs)
    assert "Related Passage" not in p_icl and ret not in p_icl

    assert ret in p_rag
    assert "Examples:" not in p_rag and not any(ex["question"] in p_rag for ex in fs)

    assert all(ex["question"] in p_hyb for ex in fs) and ret in p_hyb
    assert p_hyb.index("Examples:") < p_hyb.index("Related Passage") < p_hyb.index("Target Passage:")

    for bad_call in (
        lambda: build_prompt("unknown", p0, few_shot=fs, retrieved=ret),
        lambda: build_prompt("icl", p0, few_shot=None),
        lambda: build_prompt("rag", p0, retrieved=""),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    print(f"chars -> icl={len(p_icl)}, rag={len(p_rag)}, hybrid={len(p_hyb)}")
    print("prompts.py self-check passed")
