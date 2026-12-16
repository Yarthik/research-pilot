"""Turn evaluation results into markdown tables and keep README.md up to date."""

from __future__ import annotations

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
MODE_NAMES = {
    "vector": "Vector only",
    "bm25": "BM25 only",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + rerank",
}


def _pct(value) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _whole_pct(value: float) -> str:
    """A share for running text: 96%, or 96.5% when the first decimal matters."""
    text = f"{value * 100:.1f}"
    return (text[:-2] if text.endswith(".0") else text) + "%"


def retrieval_table(result: dict) -> str:
    k = result["meta"]["k"]
    lines = [
        f"| Retrieval mode | Hit rate@{k} | MRR@{k} | Multi-doc source recall@{k} | p50 latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, s in result["summary"].items():
        lines.append(
            f"| {MODE_NAMES.get(mode, mode)} | {_pct(s[f'hit_rate@{k}'])} | {s[f'mrr@{k}']:.3f} | "
            f"{_pct(s[f'multi_doc_source_recall@{k}'])} | {s['latency_ms_p50']:.0f} ms |"
        )
    meta = result["meta"]
    n = next(iter(result["summary"].values()))["questions"] if result["summary"] else 0
    lines.append("")
    lines.append(
        f"_{n} labelled questions · embeddings `{meta['embedding_model']}` · reranker `{meta['reranker_model']}` · "
        f"chunks {meta['chunk_size']}/{meta['chunk_overlap']} chars · run {meta['date']}_"
    )
    return "\n".join(lines) + "\n"


def reranker_table(experiments: list[dict], main: dict, default_model: str) -> str:
    """The reranker comparison (one `hybrid_rerank` run per model), captioned as the separate run it is."""
    k = main["meta"]["k"]
    ordered = sorted(experiments, key=lambda e: e["meta"]["reranker_model"] != default_model)
    lines = [
        f"| Reranker (`hybrid_rerank`) | Hit rate@{k} | MRR@{k} | Multi-doc source recall@{k} | p50 latency |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for e in ordered:
        s, model = e["summary"]["hybrid_rerank"], e["meta"]["reranker_model"]
        name = f"`{model}`" + (" (default)" if model == default_model else "")
        lines.append(
            f"| {name} | {_pct(s[f'hit_rate@{k}'])} | {s[f'mrr@{k}']:.3f} | "
            f"{_pct(s[f'multi_doc_source_recall@{k}'])} | {s['latency_ms_p50']:.0f} ms |"
        )
    dates = sorted(e["meta"]["date"] for e in experiments)
    when = dates[0] if dates[0] == dates[-1] else f"{dates[0]} to {dates[-1]}"
    labels = main["meta"].get("labels")
    if labels and all(e["meta"].get("labels") == labels for e in experiments):
        scope = "the same questions and key phrases as the table above"
    else:
        scope = "key phrases that differ from the table above's, so compare its rows with each other only"
    caption = f"_A separate run, {when}, scored with {scope}."
    default = next((e for e in ordered if e["meta"]["reranker_model"] == default_model), None)
    if default and "hybrid_rerank" in main["summary"]:
        here = default["summary"]["hybrid_rerank"]["latency_ms_p50"]
        there = main["summary"]["hybrid_rerank"]["latency_ms_p50"]
        caption += (
            f" Latency varies between runs on the same machine: the default reranker's p50 was {here:.0f} ms here "
            f"and {there:.0f} ms in the table above."
        )
    lines += ["", caption + "_"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- answers
def citation_stats(details: list[dict]) -> dict:
    """Of the answers that didn't abstain: how many cite a passage, and which cite only through the source list.

    An answer whose text has no [n] marker can still have citations: the agent then falls back to the
    model's own list of sources (checked against the whole answer rather than sentence by sentence).
    """
    from researchpilot.agent.citations import parse_citations

    answered = [r for r in details if "error" not in r and r["type"] != "unanswerable" and not r["abstained"]]
    cited = [r for r in answered if r["cited"]]
    listed_only = [r["id"] for r in cited if not parse_citations(r["answer"])]
    return {"answered": len(answered), "cited": len(cited), "listed_only": listed_only}


def _ids(ids: list[str]) -> str:
    return ", ".join(f"`{i}`" for i in ids)


def answers_notes(runs: dict) -> str:
    """The line under the answers table: latency per configuration, and how the answers cite."""
    latency = " · ".join(
        f"{label} {r['summary']['latency_s_p50']:.1f} s / {r['summary']['latency_s_p95']:.1f} s"
        for label, r in runs.items()
    )
    stats = {label: citation_stats(r["details"]) for label, r in runs.items()}
    if all(s["cited"] == s["answered"] for s in stats.values()):
        cites = "Every answer that didn't abstain cited at least one passage"
    else:
        cites = "Answers that cited at least one passage: " + "; ".join(
            f"{label}: {s['cited']} of {s['answered']}" for label, s in stats.items()
        )
    if any(s["listed_only"] for s in stats.values()):
        cites += "; some only through the model's list of sources, without inline `[n]` markers: " + "; ".join(
            f"{label}: {len(s['listed_only'])} of {s['cited']}"
            + (f" ({_ids(s['listed_only'])})" if s["listed_only"] else "")
            for label, s in stats.items()
        )
    else:
        cites += ", with inline `[n]` markers"
    return f"Latency p50 / p95: {latency}. {cites}."


def answers_table(runs: dict) -> str:
    # A column every configuration scores 100% on says nothing per row; the note below states it instead.
    show_cited = any(r["summary"]["answers_with_citations"] != 1.0 for r in runs.values())
    header = ["Configuration", "Correctness", "Fully correct", "Faithfulness"]
    header += ["Answers with citations"] if show_cited else []
    header += ["Abstains when it should", "False abstentions", "Retried"]
    lines = ["| " + " | ".join(header) + " |", "| --- |" + " ---: |" * (len(header) - 1)]
    meta = {}
    for label, result in runs.items():
        s, meta = result["summary"], result["meta"]
        cells = [label, _pct(s["correctness"]), _pct(s["fully_correct"]), _pct(s["faithfulness"])]
        cells += [_pct(s["answers_with_citations"])] if show_cited else []
        cells += [_pct(s["abstention_accuracy"]), _pct(s["false_abstention_rate"]), _pct(s["retried"])]
        lines.append("| " + " | ".join(cells) + " |")
    if meta:
        lines += ["", answers_notes(runs)]
        dates = {label: result["meta"]["date"] for label, result in runs.items()}
        if len(set(dates.values())) == 1:
            when = f"run {meta['date']}"
        else:
            when = "runs " + "; ".join(f"{label}: {date}" for label, date in dates.items())
        prompt = f" (prompt v{meta['judge_prompt']})" if meta.get("judge_prompt") else ""
        lines.append("")
        lines.append(
            f"_{next(iter(runs.values()))['summary']['questions']} questions (incl. unanswerable ones) · "
            f"LLM `{meta['llm']}` · judge `{meta['judge']}`{prompt} · {when}_"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- headline
def results_line(retrieval: dict, answers: dict, mode: str = "hybrid") -> str:
    """One sentence for the top of the README, from the default retrieval mode and the default answer run."""
    k = retrieval["meta"]["k"]
    r = retrieval["summary"][mode]
    s = answers["summary"]
    unanswerable = sum(1 for row in answers["details"] if row["type"] == "unanswerable" and "error" not in row)
    declined = round(s["abstention_accuracy"] * unanswerable)
    declined_text = f"all {unanswerable}" if declined == unanswerable else f"{declined} of {unanswerable}"
    rounds = answers["meta"]["max_rounds"]
    return (
        f"**Results** on the labelled set ([details](#evaluation)): `{mode}` retrieval puts a passage with the answer "
        f"in the top {k} for {_whole_pct(r[f'hit_rate@{k}'])} of {r['questions']} questions; over {s['questions']} "
        f"questions ({rounds} retrieval rounds, LLM-judged), answers score {_whole_pct(s['correctness'])} on "
        f"correctness and {_whole_pct(s['faithfulness'])} on faithfulness to the cited passages, and the agent "
        f"declined {declined_text} questions the papers don't answer.\n"
    )


def update_readme(section: str, table: str, readme: Path = README) -> bool:
    """Replace the text between <!-- EVAL:{section}:START --> and <!-- EVAL:{section}:END -->."""
    text = readme.read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- EVAL:{section}:START -->\n).*?(<!-- EVAL:{section}:END -->)", re.DOTALL)
    if not pattern.search(text):
        print(f"README has no EVAL:{section} markers; skipped.")
        return False
    readme.write_text(pattern.sub(lambda m: m.group(1) + table + m.group(2), text), encoding="utf-8")
    print(f"Updated the {section.lower()} section of {readme.name}.")
    return True
