"""LLM-as-judge for answer quality: correctness against a reference and faithfulness to sources."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from researchpilot import llm as llm_module
from researchpilot.config import get_settings


class CorrectnessVerdict(BaseModel):
    verdict: Literal["correct", "partially_correct", "incorrect"] = Field(
        description="correct: answers everything the question asks, consistent with the reference; "
        "partially_correct: answers only part of what the question asks, or is vague on a key fact; "
        "incorrect: wrong, contradicts the reference, or doesn't answer"
    )
    reason: str = Field(description="One sentence explaining the verdict")


class ClaimCheck(BaseModel):
    claim: str = Field(description="One factual claim made in the answer")
    supported: bool = Field(description="True if the cited/provided sources state or directly imply this claim")


class FaithfulnessVerdict(BaseModel):
    claims: list[ClaimCheck] = Field(description="Every factual claim in the answer, each checked against the sources")


CORRECTNESS_PROMPT = """You grade answers from a research assistant against a reference answer.

Question: {question}

Reference answer: {reference}

Assistant's answer: {answer}

Judge whether the assistant's answer gives the key facts needed to answer the question, using the reference as the source of truth. Key facts are the parts of the reference that answer what the question asks. Details in the reference beyond what the question asks (background, extra comparisons, explanations of why) are optional: leaving them out is not a reason to lower the verdict. Extra correct detail is fine. Different wording is fine.

- correct: answers everything the question asks, consistent with the reference.
- partially_correct: answers only part of what the question asks, or is vague or imprecise on a key fact.
- incorrect: wrong, contradicts the reference, or does not answer the question (including saying the sources don't cover it).

Return a verdict and a one-sentence reason."""

# Bump when CORRECTNESS_PROMPT changes: verdicts record it, and `python -m evals rejudge` re-grades old ones.
# v2: key facts are what the question asks; extra context in the reference is optional (v1 was too strict).
CORRECTNESS_PROMPT_VERSION = 2

FAITHFULNESS_PROMPT = """You check whether an answer is grounded in its sources.

Question: {question}

Sources:
{sources}

Answer: {answer}

List every factual claim the answer makes (ignore statements like "the sources don't say"). For each claim, decide whether the sources above state it or directly imply it. Use only the sources, not your own knowledge."""

SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


# Groq's free tier caps output tokens per minute (1000 for qwen3.8-27b) and refuses a request whose expected
# output tops that ("Request too large ... reduce max_tokens"), at times even for a verdict a few hundred
# tokens long; the run waits it out (evals.run). A stated max_tokens keeps the expected output within the cap.
# The longest verdict seen is about 430 tokens, so the cap doesn't cut verdicts short.
JUDGE_MAX_TOKENS = 1000


def judge_from_env() -> str | None:
    """The judge JUDGE_PROVIDER / JUDGE_MODEL name ("provider/model", the other part defaulting to the main
    LLM's), or None when neither is set."""
    if not (os.environ.get("JUDGE_PROVIDER") or os.environ.get("JUDGE_MODEL")):
        return None
    s = get_settings()
    return f"{os.environ.get('JUDGE_PROVIDER') or s.llm_provider}/{os.environ.get('JUDGE_MODEL') or s.llm_model}"


def get_judge(saved: str | None = None):
    """Judge model and its name ("provider/model"); JUDGE_MAX_TOKENS caps a verdict.

    JUDGE_PROVIDER / JUDGE_MODEL when set; otherwise `saved` (the judge a saved result file was graded
    by, from its meta), so a saved run is resumed or re-tabled with its own judge; otherwise the main LLM.
    """
    s = get_settings()
    name = judge_from_env() or saved or f"{s.llm_provider}/{s.llm_model}"
    provider, model = name.split("/", 1)
    max_tokens = int(os.environ.get("JUDGE_MAX_TOKENS") or JUDGE_MAX_TOKENS)
    return llm_module.make_llm(provider, model, temperature=0.0, max_tokens=max_tokens), name


def judge_correctness(judge, question: str, reference: str, answer: str) -> dict:
    result = llm_module.structured(CorrectnessVerdict, judge).invoke(
        CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)
    )
    return {
        "verdict": result.verdict,
        "score": SCORES[result.verdict],
        "reason": result.reason,
        "prompt_version": CORRECTNESS_PROMPT_VERSION,
    }


def judge_faithfulness(judge, question: str, answer: str, sources: list[dict]) -> dict:
    if not sources:
        return {"score": None, "claims": 0, "unsupported": []}
    formatted = "\n\n".join(f"[{s['n']}] {s['text'][:1500]}" for s in sources)
    result = llm_module.structured(FaithfulnessVerdict, judge).invoke(
        FAITHFULNESS_PROMPT.format(question=question, sources=formatted, answer=answer)
    )
    claims = result.claims or []
    if not claims:
        return {"score": None, "claims": 0, "unsupported": []}
    supported = sum(c.supported for c in claims)
    return {
        "score": round(supported / len(claims), 4),
        "claims": len(claims),
        "unsupported": [c.claim for c in claims if not c.supported],
    }
