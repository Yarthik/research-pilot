"""Evaluation harness.

python -m evals retrieval                    # retrieval quality per mode (free: no LLM calls)
python -m evals answers --limit 10           # end-to-end answer quality (uses the LLM + judge)
python -m evals answers --compare-retry      # ablation: 1 retrieval round vs 2
python -m evals answers --rounds 1           # one config; saved after every question, re-run to resume
python -m evals rejudge --rounds 1           # re-grade saved answers after a judge-prompt change
python -m evals all --update-readme          # everything, and refresh the tables in README.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from researchpilot.config import RETRIEVAL_MODES, get_settings

from . import metrics
from .report import answers_table, retrieval_table, update_readme

log = logging.getLogger("evals")
HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset.jsonl"
RESULTS = HERE / "results"


# --------------------------------------------------------------------------- data
def load_dataset(path: Path = DATASET) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in the dataset")
    for row in rows:
        if row["type"] != "unanswerable" and not (row["sources"] and row["keywords"]):
            raise ValueError(f"question {row['id']} needs sources and keywords")
    return rows


def ensure_corpus(dataset: list[dict], ingest_missing: bool = True) -> None:
    """Make sure every source referenced by the dataset is in the index."""
    from researchpilot.ingestion.pipeline import ingest
    from researchpilot.retrieval.hybrid import get_retriever

    needed = sorted({s for row in dataset for s in row["sources"]})
    present = [s["source"] for s in get_retriever().store.sources()]
    missing = [s for s in needed if not any(metrics.same_source(p, s) for p in present)]
    if not missing:
        return
    if not ingest_missing:
        raise SystemExit(f"Missing sources in the index: {missing}. Ingest them first or drop --no-ingest.")
    print(f"Ingesting {len(missing)} source(s) the dataset needs...")
    report = ingest(missing)
    if report["failed"]:
        raise SystemExit(f"Could not ingest: {report['failed']}")


def _save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _meta() -> dict:
    s = get_settings()
    return {
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "llm": f"{s.llm_provider}/{s.llm_model}",
        "embedding_model": s.embedding_model,
        "reranker_model": s.reranker_model,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
    }


# --------------------------------------------------------------------------- retrieval
def run_retrieval(dataset: list[dict], modes: list[str], k: int, retriever=None) -> dict:
    if retriever is None:
        from researchpilot.retrieval.hybrid import get_retriever

        retriever = get_retriever()
    questions = [row for row in dataset if row["type"] != "unanswerable"]
    summary, details = {}, {}
    for mode in modes:
        rows = []
        for row in questions:
            start = time.perf_counter()
            results = retriever.retrieve(row["question"], mode=mode, final_k=k)
            latency_ms = (time.perf_counter() - start) * 1000
            hits = [metrics.Hit(chunk.source, chunk.text) for chunk, _ in results]
            scores = metrics.retrieval_scores(hits, row["sources"], row["keywords"])
            # What was retrieved, in rank order, so a finding about a ranking can be checked against the file.
            top = [
                {
                    "source": chunk.source,
                    "page": chunk.page,
                    "snippet": _snippet(chunk.text),
                    "relevant": metrics.is_relevant(hit, row["sources"], row["keywords"]),
                }
                for (chunk, _), hit in zip(results, hits, strict=True)
            ]
            latency = round(latency_ms, 1)
            rows.append({"id": row["id"], "type": row["type"], "latency_ms": latency, **scores, "top": top})
        multi = [r for r in rows if r["type"] == "multi"]
        summary[mode] = {
            "questions": len(rows),
            f"hit_rate@{k}": metrics.mean([r["hit"] for r in rows]),
            f"mrr@{k}": metrics.mean([r["reciprocal_rank"] for r in rows]),
            f"multi_doc_source_recall@{k}": metrics.mean([r["source_recall"] for r in multi]),
            "latency_ms_p50": metrics.percentile([r["latency_ms"] for r in rows], 50),
        }
        details[mode] = rows
    never_found = [row["id"] for i, row in enumerate(questions) if all(details[m][i]["hit"] == 0 for m in modes)]
    meta = {**_meta(), "k": k, "labels": labels_fingerprint(questions)}
    return {"meta": meta, "summary": summary, "never_found": never_found, "details": details}


SNIPPET_CHARS = 120


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The start of a chunk on one line, cut at a word boundary: enough to tell which passage it is."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def labels_fingerprint(questions: list[dict]) -> str:
    """Short hash of what a retrieval run is scored against, so runs with different labels aren't compared."""
    labels = sorted((row["id"], row["question"], row["sources"], row["keywords"]) for row in questions)
    return hashlib.sha256(json.dumps(labels).encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- answers
class QuotaExhausted(RuntimeError):
    """An LLM rate limit or quota stopped the run. Progress is saved; re-run to resume."""


_RATE_LIMIT_MARKERS = ("429", "rate limit", "rate_limit", "too many requests", "quota")


def is_rate_limit(error: object) -> bool:
    """True for rate-limit / quota errors (an exception or an error string from the agent's trace)."""
    if getattr(error, "status_code", None) == 429 or type(error).__name__ == "RateLimitError":
        return True
    return any(marker in str(error).lower() for marker in _RATE_LIMIT_MARKERS)


MINUTE_WAIT = 65.0  # seconds: longer than a per-minute rate-limit window
MINUTE_RETRIES = 2


def _per_minute_limit(error: object) -> bool:
    """True for a rate limit the provider lifts within a minute (LLMRateLimitError with daily=False)."""
    return getattr(error, "daily", None) is False


class _Usage:
    """Token usage of every LangChain chat-model call made inside `with usage:` (the provider's own counts).

    Uses langchain-core's usage callback, which reads each response's `usage_metadata`; a call that
    fails before a response arrives reports nothing, so the totals are a lower bound on what was billed.
    """

    def __init__(self) -> None:
        self.tokens = {"input": 0, "output": 0, "total": 0}

    def __enter__(self):
        from langchain_core.callbacks import get_usage_metadata_callback

        self._context = get_usage_metadata_callback()
        self._handler = self._context.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._context.__exit__(*exc)
        for usage in self._handler.usage_metadata.values():
            self.tokens["input"] += usage.get("input_tokens", 0)
            self.tokens["output"] += usage.get("output_tokens", 0)
            self.tokens["total"] += usage.get("total_tokens", 0)


def _token_totals(rows: list[dict]) -> dict:
    """Sum of the per-question token usage, per role (agent, judge); rows from older runs have none."""
    totals: dict = {}
    for row in rows:
        for role, usage in row.get("tokens", {}).items():
            into = totals.setdefault(role, {"input": 0, "output": 0, "total": 0})
            for key in into:
                into[key] += usage.get(key, 0)
    return totals


def _saved_meta(path: Path | None) -> dict:
    """The meta of a saved answer-eval result file ({} if there is none)."""
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("meta", {})


def _env_pair(provider_var: str, model_var: str, name: str) -> str:
    """ "groq/qwen/qwen3.8-27b" -> "JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b"."""
    provider, _, model = str(name).partition("/")
    return f"{provider_var}={provider} {model_var}={model}"


def _matching_setting(key: str, value) -> str:
    """How to run with a saved file's setting `key` (for the message when the settings differ)."""
    if key == "llm":
        return f"set {_env_pair('LLM_PROVIDER', 'LLM_MODEL', value)}"
    if key == "judge":
        return f"set {_env_pair('JUDGE_PROVIDER', 'JUDGE_MODEL', value)} (or unset both: the saved judge is used)"
    if key == "mode":
        return f"pass --mode {value}"
    if key == "max_rounds":
        return f"pass --rounds {value}"
    return f"its answers were graded with judge prompt v{value}: re-grade them with `python -m evals rejudge`"


def _judge_for(path: Path | None, saved_judge: str | None):
    """The judge for a run saved in `path`: the one it was graded by, unless JUDGE_PROVIDER / JUDGE_MODEL
    name a different one, which stops the run (mixing two judges' verdicts in one file would be meaningless)."""
    from .judge import get_judge, judge_from_env

    env = judge_from_env()
    if saved_judge and env and env != saved_judge:
        raise SystemExit(
            f"{path} was judged by {saved_judge}, but JUDGE_PROVIDER / JUDGE_MODEL name {env}. "
            f"To use the saved judge, unset both or set {_env_pair('JUDGE_PROVIDER', 'JUDGE_MODEL', saved_judge)}. "
            "Nothing was changed."
        )
    return get_judge(saved_judge)


def _load_checkpoint(path: Path | None, meta: dict) -> tuple[list[dict], str | None]:
    """Rows already evaluated by an earlier run with the same configuration, and that run's date."""
    if path is None or not path.exists():
        return [], None
    saved = json.loads(path.read_text(encoding="utf-8"))
    keys = ("llm", "mode", "max_rounds", "judge", "judge_prompt")
    differ = [k for k in keys if saved["meta"].get(k) != meta.get(k)]
    if differ:
        found = ", ".join(f"{k} {saved['meta'].get(k)!r} (now {meta.get(k)!r})" for k in differ)
        how = "; ".join(_matching_setting(k, saved["meta"].get(k)) for k in differ)
        raise SystemExit(
            f"{path} was made with other settings: {found}. To resume it or rebuild its table, run with the "
            f"settings it was made with: {how}. Nothing was changed."
        )
    return saved["details"], saved["meta"].get("date")


def run_answers(
    dataset: list[dict],
    mode: str | None = None,
    max_rounds: int | None = None,
    delay: float = 0.0,
    ask_fn=None,
    judge=None,
    checkpoint: Path | None = None,
    minute_wait: float = MINUTE_WAIT,
) -> dict:
    """Run the agent and the judge on each question.

    With `checkpoint`, results are saved after every question and questions already in the file are
    skipped, so an interrupted run resumes where it stopped. A rate-limit or quota error (raised, or
    swallowed by an agent step and left in its trace) saves progress and raises QuotaExhausted
    without recording the question, so quota trouble never shows up as a wrong answer. A per-minute
    limit (Groq's free tier also caps output tokens per minute, which a judge call's structured-output
    fallbacks can use up within seconds) is first waited out, `minute_wait` seconds, twice at most.
    """
    from .judge import CORRECTNESS_PROMPT_VERSION, judge_correctness, judge_faithfulness

    if ask_fn is None:
        from researchpilot.agent.graph import ask as ask_fn
    judge_name = "custom"
    if judge is None:  # a saved run keeps the judge it was graded by (see _judge_for)
        judge, judge_name = _judge_for(checkpoint, _saved_meta(checkpoint).get("judge"))

    meta = {
        **_meta(),
        "mode": mode or get_settings().retrieval_mode,
        "max_rounds": max_rounds or get_settings().max_retrieval_rounds,
        "judge": judge_name,
        "judge_prompt": CORRECTNESS_PROMPT_VERSION,
    }
    wanted = {row["id"] for row in dataset}
    saved_rows, saved_date = _load_checkpoint(checkpoint, meta)
    if saved_date:
        meta["date"] = saved_date  # a resumed run keeps the date it started on
    rows = [r for r in saved_rows if r["id"] in wanted]
    done = {r["id"] for r in rows}
    if done:
        print(f"  resuming: {len(done)} of {len(dataset)} questions already in {checkpoint.name}")

    order = {row["id"]: i for i, row in enumerate(dataset)}

    def snapshot() -> dict:
        ordered = sorted(rows, key=lambda r: order[r["id"]])
        complete = len(rows) == len(dataset)
        # Token usage as the provider reported it, summed over the questions in this file (a resumed run
        # included); results saved before December 2026 have none.
        run_meta = {**meta, "tokens": _token_totals(ordered)}
        return {"meta": run_meta, "complete": complete, "summary": summarize_answers(ordered), "details": ordered}

    def save() -> None:
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(json.dumps(snapshot(), indent=2, default=str), encoding="utf-8")

    def stop(row: dict, error: object) -> QuotaExhausted:
        save()
        done_n = f"{len(rows)} of {len(dataset)} done"
        return QuotaExhausted(f"rate limit / quota reached at {row['id']} ({done_n}): {str(error)[:200]}")

    def patiently(call):
        for attempt in range(MINUTE_RETRIES + 1):
            try:
                return call()
            except Exception as exc:
                if attempt == MINUTE_RETRIES or not _per_minute_limit(exc):
                    raise
                print(f"    per-minute rate limit; waiting {minute_wait:.0f} s and trying again", flush=True)
                time.sleep(minute_wait)

    for index, row in enumerate(dataset, start=1):
        if row["id"] in done:
            continue
        print(f"  [{index}/{len(dataset)}] {row['id']}: {row['question'][:70]}", flush=True)
        agent_usage, judge_usage = _Usage(), _Usage()
        try:
            with agent_usage:
                result = patiently(lambda row=row: ask_fn(row["question"], mode=mode, max_rounds=max_rounds))
        except Exception as exc:
            if is_rate_limit(exc):
                raise stop(row, exc) from exc
            log.error("agent failed on %s: %s", row["id"], exc)
            rows.append({"id": row["id"], "type": row["type"], "error": str(exc)})
            save()
            continue
        # Agent steps degrade instead of raising (e.g. a plain-text fallback), so check their errors too.
        limited = [step["error"] for step in result.get("trace", []) if is_rate_limit(step.get("error") or "")]
        if limited:
            raise stop(row, limited[0])

        record = {
            "id": row["id"],
            "type": row["type"],
            "answer": result["answer"],
            "insufficient": result["insufficient"],
            "cited": [c["n"] for c in result["citations"]],
            "invalid_citations": result.get("invalid_citations", []),
            "rounds": result.get("round") or 0,
            "seconds": result.get("seconds", 0.0),
        }
        if row["type"] == "unanswerable":
            record["abstained"] = metrics.abstained(result["answer"], result["insufficient"])
        else:
            record["abstained"] = metrics.declined(result["answer"], result["insufficient"], record["cited"])
            try:
                with judge_usage:
                    record["correctness"] = patiently(
                        lambda row=row, result=result: judge_correctness(
                            judge, row["question"], row["reference"], result["answer"]
                        )
                    )
                    if result["citations"]:
                        record["faithfulness"] = patiently(
                            lambda row=row, result=result: judge_faithfulness(
                                judge, row["question"], result["answer"], result["citations"]
                            )
                        )
                    elif not record["abstained"]:
                        record["faithfulness"] = {
                            "score": 0.0,
                            "claims": None,
                            "unsupported": ["answer has no citations"],
                        }
            except Exception as exc:
                if is_rate_limit(exc):
                    raise stop(row, exc) from exc
                log.error("judge failed on %s: %s", row["id"], exc)
                record["judge_error"] = str(exc)
        record["tokens"] = {"agent": agent_usage.tokens, "judge": judge_usage.tokens}
        rows.append(record)
        save()
        if delay:
            time.sleep(delay)

    return snapshot()


def rejudge_correctness(path: Path, dataset: list[dict], judge=None, delay: float = 0.0) -> dict:
    """Re-grade the correctness of saved answers with the current judge prompt; the agent is not re-run.

    Also recomputes abstention with the current definition. Verdicts already made with the current
    prompt are kept, so an interrupted re-grade resumes. Faithfulness is left as it is.
    """
    from .judge import CORRECTNESS_PROMPT_VERSION, judge_correctness

    saved = json.loads(path.read_text(encoding="utf-8"))
    if judge is None:  # the judge the file was graded by; JUDGE_PROVIDER / JUDGE_MODEL may only confirm it
        judge, _ = _judge_for(path, saved["meta"]["judge"])
    by_id = {row["id"]: row for row in dataset}

    def save() -> None:
        saved["summary"] = summarize_answers(saved["details"])
        path.write_text(json.dumps(saved, indent=2, default=str), encoding="utf-8")

    for record in saved["details"]:
        if record["type"] == "unanswerable" or "error" in record:
            continue
        row = by_id[record["id"]]
        record["abstained"] = metrics.declined(record["answer"], record["insufficient"], record["cited"])
        if record.get("correctness", {}).get("prompt_version") == CORRECTNESS_PROMPT_VERSION:
            continue
        print(f"  re-judging {record['id']}", flush=True)
        try:
            record["correctness"] = judge_correctness(judge, row["question"], row["reference"], record["answer"])
        except Exception as exc:
            if is_rate_limit(exc):
                save()
                message = f"rate limit / quota reached while re-judging {record['id']}: {str(exc)[:200]}"
                raise QuotaExhausted(message) from exc
            raise
        record.pop("judge_error", None)
        save()
        if delay:
            time.sleep(delay)
    saved["meta"]["judge_prompt"] = CORRECTNESS_PROMPT_VERSION
    save()
    return saved


def summarize_answers(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    answerable = [r for r in ok if r["type"] != "unanswerable"]
    unanswerable = [r for r in ok if r["type"] == "unanswerable"]
    judged = [r for r in answerable if "correctness" in r]
    faith = [r["faithfulness"]["score"] for r in answerable if r.get("faithfulness", {}).get("score") is not None]
    answered = [r for r in answerable if not r["abstained"]]
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "correctness": metrics.mean([r["correctness"]["score"] for r in judged]),
        "fully_correct": metrics.mean([1.0 if r["correctness"]["verdict"] == "correct" else 0.0 for r in judged]),
        "faithfulness": metrics.mean(faith),
        "answers_with_citations": metrics.mean([1.0 if r["cited"] else 0.0 for r in answered]),
        "invalid_citation_rate": metrics.mean([1.0 if r["invalid_citations"] else 0.0 for r in ok]),
        "false_abstention_rate": metrics.mean([1.0 if r["abstained"] else 0.0 for r in answerable]),
        "abstention_accuracy": metrics.mean([1.0 if r["abstained"] else 0.0 for r in unanswerable]),
        "retried": metrics.mean([1.0 if r["rounds"] > 1 else 0.0 for r in ok]),
        "latency_s_p50": metrics.percentile([r["seconds"] for r in ok], 50),
        "latency_s_p95": metrics.percentile([r["seconds"] for r in ok], 95),
    }


def update_reranker_table(results: Path = RESULTS, readme=None) -> bool:
    """Refresh the reranker comparison from results/experiments/reranker_*.json (no runs)."""
    from .report import README, reranker_table

    paths = sorted((results / "experiments").glob("reranker_*.json"))
    main_path = results / "retrieval.json"
    if not paths or not main_path.exists():
        print("Reranker table skipped: no reranker experiments saved.")
        return False
    experiments = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    main = json.loads(main_path.read_text(encoding="utf-8"))
    table = reranker_table(experiments, main, get_settings().reranker_model)
    return update_readme("RERANKERS", table, readme or README)


def update_results_line(results: Path = RESULTS, readme=None) -> bool:
    """Refresh the one-line summary at the top of the README from the saved results of the default setup."""
    from .report import README, results_line

    settings = get_settings()
    mode, rounds = settings.retrieval_mode, settings.max_retrieval_rounds
    retrieval_path, answers_path = results / "retrieval.json", results / f"answers_{mode}_{rounds}round.json"
    if not (retrieval_path.exists() and answers_path.exists()):
        print(f"Results line skipped: needs {retrieval_path.name} and {answers_path.name}.")
        return False
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    if mode not in retrieval["summary"] or not answers.get("complete"):
        print("Results line skipped: the saved results don't cover the default setup completely.")
        return False
    return update_readme("RESULTS", results_line(retrieval, answers, mode), readme or README)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals", description="ResearchPilot evaluation harness")
    parser.add_argument("command", choices=["retrieval", "answers", "rejudge", "all"])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--modes", nargs="+", choices=RETRIEVAL_MODES, default=list(RETRIEVAL_MODES))
    parser.add_argument("--k", type=int, default=5, help="cut-off for retrieval metrics")
    parser.add_argument("--mode", choices=RETRIEVAL_MODES, help="retrieval mode for the answer eval")
    parser.add_argument("--rounds", type=int, help="max retrieval rounds for the answer eval")
    parser.add_argument("--compare-retry", action="store_true", help="answer eval with 1 round vs 2 rounds")
    parser.add_argument("--limit", type=int, help="only the first N questions (answer eval)")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    parser.add_argument("--no-ingest", action="store_true", help="fail instead of ingesting missing sources")
    parser.add_argument("--update-readme", action="store_true", help="write the result tables into README.md")
    parser.add_argument(
        "--output", type=Path, help="retrieval: save the JSON here (an experiment), not results/retrieval.json"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    dataset = load_dataset(args.dataset)
    ensure_corpus(dataset, ingest_missing=not args.no_ingest)

    if args.command in ("retrieval", "all"):
        print(
            f"\nRetrieval eval: {sum(r['type'] != 'unanswerable' for r in dataset)} questions x {len(args.modes)} modes"
        )
        result = run_retrieval(dataset, args.modes, args.k)
        table = retrieval_table(result)
        if args.output:  # an experiment: the main results and the README stay as they are
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            print(f"\nSaved to {args.output}")
        else:
            _save("retrieval.json", result)
            (RESULTS / "retrieval.md").write_text(table, encoding="utf-8")
        print("\n" + table)
        if result["never_found"]:
            print(f"Questions no mode found (check their keywords): {', '.join(result['never_found'])}")
        if args.update_readme and not args.output:
            update_readme("RETRIEVAL", table)
            update_reranker_table()
            update_results_line()

    if args.command == "rejudge":
        settings = get_settings()
        mode, n_rounds = args.mode or settings.retrieval_mode, args.rounds or settings.max_retrieval_rounds
        checkpoint = RESULTS / f"answers_{mode}_{n_rounds}round.json"
        print(f"\nRe-judging correctness in {checkpoint.name}")
        try:
            rejudge_correctness(checkpoint, dataset, delay=args.delay)
        except QuotaExhausted as exc:
            print(f"\nStopped: {exc}\nRun the same command again to resume.")
            return 2
        return 0

    if args.command in ("answers", "all"):
        subset = dataset[: args.limit] if args.limit else dataset
        runs = {}
        configs = (
            [("1 round (no retry)", 1), ("2 rounds (self-correcting)", 2)]
            if args.compare_retry
            else [(None, args.rounds)]
        )
        settings = get_settings()
        for label, rounds in configs:
            print(f"\nAnswer eval{f' - {label}' if label else ''}: {len(subset)} questions")
            mode, n_rounds = args.mode or settings.retrieval_mode, rounds or settings.max_retrieval_rounds
            checkpoint = RESULTS / f"answers_{mode}_{n_rounds}round.json"
            try:
                result = run_answers(subset, mode=mode, max_rounds=n_rounds, delay=args.delay, checkpoint=checkpoint)
            except QuotaExhausted as exc:
                print(f"\nStopped: {exc}\nProgress is saved in {checkpoint}; run the same command again to resume.")
                return 2
            key = label or f"{mode}, {n_rounds} round(s)"
            runs[key] = result
        _save("answers.json", runs)
        table = answers_table(runs)
        (RESULTS / "answers.md").write_text(table, encoding="utf-8")
        print("\n" + table)
        if args.update_readme:
            update_readme("ANSWERS", table)
            update_results_line()
    return 0


if __name__ == "__main__":
    sys.exit(main())
