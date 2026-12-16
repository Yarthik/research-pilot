import json

import pytest

from evals import metrics
from evals.report import answers_notes, answers_table, reranker_table, results_line, retrieval_table, update_readme
from evals.run import (
    DATASET,
    QuotaExhausted,
    is_rate_limit,
    labels_fingerprint,
    load_dataset,
    rejudge_correctness,
    run_answers,
    run_retrieval,
    summarize_answers,
    update_results_line,
)


# --------------------------------------------------------------------------- metrics
def test_normalize_handles_pdf_messiness():
    assert metrics.contains_any("RAG-Token models generate", ["rag token"])
    assert metrics.contains_any("reduces parameters by 10,000 times", ["10000 times", "10,000 times"])
    assert metrics.contains_any("achieving 28.4 BLEU on WMT", ["28.4 BLEU"])
    assert not metrics.contains_any("bartender", ["bart"])  # whole words only


def test_same_source_ignores_arxiv_versions():
    assert metrics.same_source("https://arxiv.org/pdf/2106.09685v2", "https://arxiv.org/pdf/2106.09685")
    assert not metrics.same_source("https://arxiv.org/pdf/2106.0968", "https://arxiv.org/pdf/2106.09685")


def test_retrieval_scores():
    hits = [
        metrics.Hit("a.pdf", "nothing"),
        metrics.Hit("b.pdf", "rank decomposition"),
        metrics.Hit("a.pdf", "rank decomposition"),
    ]
    scores = metrics.retrieval_scores(hits, ["a.pdf"], ["rank decomposition"])
    assert scores["hit"] == 1.0 and scores["first_relevant_rank"] == 3
    assert scores["reciprocal_rank"] == 1 / 3
    assert metrics.retrieval_scores(hits, ["c.pdf"], ["rank"])["hit"] == 0.0


def test_source_recall_for_multi_doc_questions():
    hits = [metrics.Hit("a.pdf", "key phrase")]
    assert metrics.source_recall(hits, ["a.pdf", "b.pdf"], ["key phrase"]) == 0.5


def test_abstained():
    assert metrics.abstained("Anything", True)
    assert metrics.abstained("The documents do not contain information about GPT-4.", False)
    assert not metrics.abstained("LoRA uses rank decomposition [1].", False)


def test_mean_and_percentile():
    assert metrics.mean([1.0, 0.0, None]) == 0.5 and metrics.mean([]) == 0.0
    assert metrics.percentile([1, 2, 3, 4, 5], 50) == 3 and metrics.percentile([], 95) == 0.0


# --------------------------------------------------------------------------- dataset
def test_dataset_is_valid():
    rows = load_dataset(DATASET)
    assert len(rows) >= 25
    assert {r["type"] for r in rows} == {"single", "multi", "unanswerable"}
    for r in rows:
        if r["type"] != "unanswerable":
            assert all(s.startswith("https://arxiv.org/pdf/") for s in r["sources"])


def test_no_key_phrase_is_in_its_own_question():
    # A key phrase copied from the question is matched by every chunk that repeats the question's words,
    # so it would score keyword overlap rather than whether the answering passage was found.
    for r in load_dataset(DATASET):
        repeated = [k for k in r["keywords"] if metrics.contains_any(r["question"], [k])]
        assert not repeated, f"{r['id']}: {repeated}"


def test_dataset_sources_match_the_sample_file():
    from pathlib import Path

    from researchpilot.cli import read_sources_file

    samples = set(read_sources_file(str(Path(DATASET).parents[1] / "data" / "sample_sources.txt")))
    needed = {s for r in load_dataset(DATASET) for s in r["sources"]}
    assert needed <= samples


# --------------------------------------------------------------------------- runners
DATA = [
    {
        "id": "q1",
        "question": "rank decomposition matrices",
        "type": "single",
        "sources": ["lora.pdf"],
        "keywords": ["rank decomposition"],
        "reference": "r",
    },
    {
        "id": "q2",
        "question": "reasoning traces and intermediate reasoning steps",
        "type": "multi",
        "sources": ["react.pdf", "cot.pdf"],
        "keywords": ["reasoning traces", "intermediate reasoning steps"],
        "reference": "r",
    },
    {
        "id": "u1",
        "question": "capital of Australia",
        "type": "unanswerable",
        "sources": [],
        "keywords": [],
        "reference": "n/a",
    },
]


def test_run_retrieval(loaded_retriever):
    result = run_retrieval(DATA, ["bm25", "hybrid_rerank"], k=3, retriever=loaded_retriever)
    assert set(result["summary"]) == {"bm25", "hybrid_rerank"}
    s = result["summary"]["hybrid_rerank"]
    assert s["questions"] == 2 and s["hit_rate@3"] == 1.0
    assert s["multi_doc_source_recall@3"] == 1.0
    assert result["never_found"] == []
    table = retrieval_table(result)
    assert "| Hybrid + rerank | 100.0% |" in table


def test_run_retrieval_saves_the_top_k_of_every_question(loaded_retriever):
    result = run_retrieval(DATA, ["bm25", "hybrid"], k=3, retriever=loaded_retriever)
    for mode, rows in result["details"].items():
        expected = {r["id"]: r for r in DATA}
        for row in rows:
            ranked = loaded_retriever.retrieve(expected[row["id"]]["question"], mode=mode, final_k=3)
            assert [(t["source"], t["page"]) for t in row["top"]] == [(c.source, c.page) for c, _ in ranked]
            assert all(t["snippet"] and len(t["snippet"]) <= 121 and "\n" not in t["snippet"] for t in row["top"])
            # The first relevant entry is the rank the metrics report.
            relevant = [i for i, t in enumerate(row["top"], start=1) if t["relevant"]]
            assert (relevant[0] if relevant else None) == row["first_relevant_rank"]


def test_run_answers_with_fake_agent_and_judge(fake_llm):
    def fake_ask(question, mode=None, max_rounds=None):
        if "Australia" in question:
            return {
                "answer": "The documents do not mention this.",
                "insufficient": True,
                "citations": [],
                "round": 1,
                "seconds": 0.1,
            }
        citation = {
            "n": 1,
            "text": "LoRA uses rank decomposition matrices.",
            "title": "LoRA",
            "source": "lora.pdf",
            "page": 1,
            "origin": "document",
        }
        return {
            "answer": "Rank decomposition [1].",
            "insufficient": False,
            "citations": [citation],
            "invalid_citations": [],
            "round": 2,
            "seconds": 0.2,
        }

    fake_llm.responses = {
        "CorrectnessVerdict": [{"verdict": "correct", "reason": "matches"}],
        "FaithfulnessVerdict": [{"claims": [{"claim": "uses rank decomposition", "supported": True}]}],
    }
    result = run_answers(DATA, ask_fn=fake_ask, judge=fake_llm)
    s = result["summary"]
    assert s["questions"] == 3 and s["errors"] == 0
    assert s["correctness"] == 1.0 and s["faithfulness"] == 1.0
    assert s["abstention_accuracy"] == 1.0 and s["false_abstention_rate"] == 0.0
    assert s["answers_with_citations"] == 1.0
    assert "| demo |" in answers_table({"demo": result})


class _RateLimitError(Exception):
    status_code = 429


def _scripted_ask(calls, fail_on=None, fail_with=None):
    """A fake agent that answers every question, except `fail_on`, which hits a rate limit."""

    def ask(question, mode=None, max_rounds=None):
        calls.append(question)
        if question == fail_on:
            if fail_with == "trace":  # swallowed by an agent step: shows up only in the trace
                return {
                    "answer": "Sorry, the language model request failed.",
                    "insufficient": True,
                    "citations": [],
                    "round": 1,
                    "seconds": 0.1,
                    "trace": [{"step": "generate", "error": "Error code: 429 - rate_limit_exceeded (tokens per day)"}],
                }
            raise _RateLimitError("Rate limit reached for model on tokens per day (TPD)")
        return {"answer": "An answer.", "insufficient": False, "citations": [], "round": 1, "seconds": 0.1}

    return ask


def test_run_answers_stops_on_quota_and_resumes_from_checkpoint(fake_llm, tmp_path):
    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    checkpoint = tmp_path / "answers.json"
    calls = []
    with pytest.raises(QuotaExhausted, match="q2"):
        run_answers(
            DATA, ask_fn=_scripted_ask(calls, fail_on=DATA[1]["question"]), judge=fake_llm, checkpoint=checkpoint
        )
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert [r["id"] for r in saved["details"]] == ["q1"]  # the rate-limited question is not recorded
    assert saved["complete"] is False

    calls.clear()
    result = run_answers(DATA, ask_fn=_scripted_ask(calls), judge=fake_llm, checkpoint=checkpoint)
    assert calls == [DATA[1]["question"], DATA[2]["question"]]  # q1 was not asked again
    assert [r["id"] for r in result["details"]] == ["q1", "q2", "u1"] and result["complete"] is True
    assert result["summary"]["errors"] == 0


def test_run_answers_treats_a_rate_limit_swallowed_by_the_agent_as_a_stop(fake_llm, tmp_path):
    checkpoint = tmp_path / "answers.json"
    ask = _scripted_ask([], fail_on=DATA[0]["question"], fail_with="trace")
    with pytest.raises(QuotaExhausted):
        run_answers(DATA, ask_fn=ask, judge=fake_llm, checkpoint=checkpoint)
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["details"] == []


def test_run_answers_refuses_a_checkpoint_from_another_configuration(fake_llm, tmp_path):
    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    checkpoint = tmp_path / "answers.json"
    run_answers(DATA[:1], ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=checkpoint, max_rounds=1)
    before = checkpoint.read_bytes()
    with pytest.raises(SystemExit) as caught:
        run_answers(DATA[:1], ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=checkpoint, max_rounds=2)
    message = str(caught.value)
    assert "was made with other settings" in message and "pass --rounds 1" in message  # how to match it
    assert "delete" not in message.lower() and checkpoint.read_bytes() == before


SAVED_JUDGE = "groq/qwen/qwen3.8-27b"


def _saved_compare_retry_runs(fake_llm, tmp_path, monkeypatch):
    """Two complete saved runs (1 and 2 rounds) graded by SAVED_JUDGE, a dataset file, a README with the markers,
    and `python -m evals` pointed at them; the agent and any judge model fail if they are ever called."""
    from evals import judge as judge_module
    from evals import report
    from evals import run as run_module
    from researchpilot.agent import graph

    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    for rounds in (1, 2):
        path = tmp_path / f"answers_hybrid_{rounds}round.json"
        run_answers(DATA, ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=path, mode="hybrid", max_rounds=rounds)
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["meta"]["judge"] = SAVED_JUDGE
        path.write_text(json.dumps(saved), encoding="utf-8")
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in DATA), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("<!-- EVAL:ANSWERS:START -->\nold\n<!-- EVAL:ANSWERS:END -->\n", encoding="utf-8")

    made = []

    class Unusable:
        def __getattr__(self, name):
            raise AssertionError("the judge model was used")

    def never(*args, **kwargs):
        raise AssertionError("the agent was called")

    monkeypatch.setattr(judge_module.llm_module, "make_llm", lambda p, m, **kw: made.append(f"{p}/{m}") or Unusable())
    monkeypatch.setattr(graph, "ask", never)
    monkeypatch.setattr(run_module, "RESULTS", tmp_path)
    monkeypatch.setattr(run_module, "ensure_corpus", lambda *a, **k: None)

    def to_test_readme(section, table, *_):
        return report.update_readme(section, table, readme)

    monkeypatch.setattr(run_module, "update_readme", to_test_readme)
    monkeypatch.setattr(report, "README", readme)
    fake_llm.calls.clear()
    return dataset, readme, made


def test_compare_retry_without_judge_settings_uses_the_saved_judge_and_calls_no_llm(fake_llm, tmp_path, monkeypatch):
    from evals.run import main

    dataset, readme, made = _saved_compare_retry_runs(fake_llm, tmp_path, monkeypatch)
    monkeypatch.delenv("JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    assert main(["answers", "--compare-retry", "--update-readme", "--dataset", str(dataset)]) == 0
    assert made == [SAVED_JUDGE, SAVED_JUDGE]  # each run's own judge, never the agent's model
    assert fake_llm.calls == []
    table = readme.read_text(encoding="utf-8")
    assert "| 2 rounds (self-correcting) |" in table and f"judge `{SAVED_JUDGE}`" in table


def test_compare_retry_with_another_judge_in_the_env_stops_and_changes_nothing(fake_llm, tmp_path, monkeypatch):
    from evals.run import main

    dataset, readme, made = _saved_compare_retry_runs(fake_llm, tmp_path, monkeypatch)
    files = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setenv("JUDGE_PROVIDER", "groq")
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    with pytest.raises(SystemExit) as caught:
        main(["answers", "--compare-retry", "--update-readme", "--dataset", str(dataset)])
    message = str(caught.value)
    assert SAVED_JUDGE in message and "groq/openai/gpt-oss-120b" in message  # both judges named
    assert "JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b" in message  # and how to match the saved one
    assert "delete" not in message.lower()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == files  # nothing deleted, nothing rewritten
    assert made == [] and fake_llm.calls == []


def test_rejudge_uses_the_judge_the_file_was_graded_by(fake_llm, tmp_path, monkeypatch):
    dataset, readme, made = _saved_compare_retry_runs(fake_llm, tmp_path, monkeypatch)
    monkeypatch.delenv("JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    rejudge_correctness(tmp_path / "answers_hybrid_1round.json", DATA)  # every verdict is current: no calls
    assert made == [SAVED_JUDGE]


def test_resumed_run_keeps_its_date_and_table_shows_each_runs_date(fake_llm, tmp_path):
    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    checkpoint = tmp_path / "answers.json"
    run_answers(DATA[:1], ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=checkpoint, max_rounds=1)
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    saved["meta"]["date"] = "2026-10-09 13:14 UTC"  # pretend it ran the day before
    checkpoint.write_text(json.dumps(saved), encoding="utf-8")

    first = run_answers(DATA[:1], ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=checkpoint, max_rounds=1)
    assert first["meta"]["date"] == "2026-10-09 13:14 UTC"
    second = {**first, "meta": {**first["meta"], "date": "2026-10-10 14:00 UTC"}}
    table = answers_table({"1 round": first, "2 rounds": second})
    assert "runs 1 round: 2026-10-09 13:14 UTC; 2 rounds: 2026-10-10 14:00 UTC" in table
    assert "(prompt v2)" in table


def test_declined_requires_no_citations():
    assert metrics.declined("The sources do not mention this.", True, [])
    # a cited answer that flags missing detail is still an answer, not an abstention
    assert not metrics.declined("State of the art [3]; the exact figure is not given.", True, [3])
    assert not metrics.declined("LoRA uses rank decomposition.", False, [])


def test_rejudge_regrades_old_verdicts_and_recomputes_abstention(fake_llm, tmp_path):
    from evals.judge import CORRECTNESS_PROMPT_VERSION

    checkpoint = tmp_path / "answers.json"
    old = {"verdict": "partially_correct", "score": 0.5, "reason": "too strict"}  # v1: no prompt_version
    current = {"verdict": "correct", "score": 1.0, "reason": "ok", "prompt_version": CORRECTNESS_PROMPT_VERSION}
    rows = [
        {"id": "q1", "type": "single", "answer": "Rank decomposition [1].", "insufficient": True, "cited": [1],
         "invalid_citations": [], "rounds": 1, "seconds": 1.0, "abstained": True, "correctness": old},
        {"id": "q2", "type": "multi", "answer": "Both [1].", "insufficient": False, "cited": [1],
         "invalid_citations": [], "rounds": 1, "seconds": 1.0, "abstained": False, "correctness": current},
    ]  # fmt: skip
    meta = {"judge": "custom", "judge_prompt": 1}
    checkpoint.write_text(json.dumps({"meta": meta, "complete": True, "details": rows}), encoding="utf-8")
    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "answers the question"}]}

    saved = rejudge_correctness(checkpoint, DATA, judge=fake_llm)
    names = [name for name, _ in fake_llm.calls]
    assert names.count("CorrectnessVerdict") == 1  # only the old verdict was re-graded
    q1, q2 = saved["details"]
    assert (
        q1["correctness"]["verdict"] == "correct" and q1["correctness"]["prompt_version"] == CORRECTNESS_PROMPT_VERSION
    )
    assert q1["abstained"] is False  # cited answer: no longer counted as an abstention
    assert q2["correctness"] == current
    assert saved["meta"]["judge_prompt"] == CORRECTNESS_PROMPT_VERSION
    assert saved["summary"]["false_abstention_rate"] == 0.0
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["summary"]["correctness"] == 1.0


def test_is_rate_limit():
    assert is_rate_limit(_RateLimitError("x"))
    assert is_rate_limit("Error code: 429 - {'code': 'rate_limit_exceeded'}")
    assert not is_rate_limit(ValueError("could not parse structured output")) and not is_rate_limit("")


def test_summarize_answers_counts_errors_and_uncited_answers():
    rows = [
        {"id": "a", "type": "single", "error": "boom"},
        {
            "id": "b",
            "type": "single",
            "abstained": False,
            "cited": [],
            "invalid_citations": [3],
            "rounds": 1,
            "seconds": 1.0,
            "correctness": {"verdict": "incorrect", "score": 0.0},
            "faithfulness": {"score": 0.0},
        },
    ]
    s = summarize_answers(rows)
    assert s["errors"] == 1 and s["correctness"] == 0.0
    assert s["invalid_citation_rate"] == 1.0 and s["answers_with_citations"] == 0.0


def _answer_row(rid, answer, cited, kind="single", abstained=False, seconds=1.0):
    return {"id": rid, "type": kind, "answer": answer, "insufficient": abstained, "cited": cited,
            "invalid_citations": [], "rounds": 1, "seconds": seconds, "abstained": abstained,
            "correctness": {"verdict": "correct", "score": 1.0}, "faithfulness": {"score": 1.0}}  # fmt: skip


def _run(rows, date="2026-12-14 10:48 UTC", rounds=1):
    meta = {"date": date, "llm": "groq/m", "judge": "groq/j", "judge_prompt": 2, "max_rounds": rounds}
    return {"meta": meta, "complete": True, "summary": summarize_answers(rows), "details": rows}


def test_answers_table_drops_a_column_every_row_scores_100_on_and_states_it_below():
    rows = [
        _answer_row("a", "Inline [1].", [1], seconds=2.0),
        _answer_row("b", "Listed only.", [2], seconds=4.0),
        _answer_row("u", "The documents do not say.", [], kind="unanswerable", abstained=True, seconds=1.0),
    ]
    table = answers_table({"1 round": _run(rows), "2 rounds": _run(rows[:1] + rows[2:])})
    assert "Answers with citations" not in table and "Latency" not in table.splitlines()[0]
    assert "| 1 round | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |" in table
    assert "Latency p50 / p95: 1 round 2.0 s / 4.0 s · 2 rounds 1.0 s / 2.0 s." in table
    assert "Every answer that didn't abstain cited at least one passage; some only through" in table
    assert "1 round: 1 of 2 (`b`); 2 rounds: 0 of 1." in table

    uncited = _run(rows + [_answer_row("c", "No sources.", [])])
    table = answers_table({"1 round": uncited})
    assert "| Answers with citations |" in table and "| 66.7% |" in table
    assert "Answers that cited at least one passage: 1 round: 2 of 3;" in table


def _rerank_run(model, mrr, ms, labels="abc", date="2026-12-16 14:07 UTC"):
    summary = {"hit_rate@5": 0.96, "mrr@5": mrr, "multi_doc_source_recall@5": 0.75, "latency_ms_p50": ms}
    meta = {"k": 5, "reranker_model": model, "labels": labels, "date": date}
    return {"meta": meta, "summary": {"hybrid_rerank": summary}}


def test_reranker_table_puts_the_default_first_and_captions_the_separate_run():
    main = {"meta": {"k": 5, "labels": "abc"}, "summary": {"hybrid_rerank": {"latency_ms_p50": 1183.0}}}
    runs = [_rerank_run("jina", 0.771, 1326.0, date="2026-12-16 14:08 UTC"), _rerank_run("minilm", 0.665, 940.0)]
    table = reranker_table(runs, main, "minilm")
    lines = table.splitlines()
    assert lines[2] == "| `minilm` (default) | 96.0% | 0.665 | 75.0% | 940 ms |" and lines[3].startswith("| `jina` |")
    assert "_A separate run, 2026-12-16 14:07 UTC to 2026-12-16 14:08 UTC, scored with" in table
    assert "the same questions and key phrases as the table above" in table
    assert "p50 was 940 ms here and 1183 ms in the table above" in table

    stale = reranker_table([_rerank_run("minilm", 0.685, 1357.0, labels=None)], main, "minilm")
    assert "key phrases that differ from the table above's" in stale


def test_labels_fingerprint_changes_with_the_key_phrases():
    changed = [{**DATA[0], "keywords": ["something else"]}] + DATA[1:]
    assert labels_fingerprint(DATA) == labels_fingerprint(list(reversed(DATA)))
    assert labels_fingerprint(DATA) != labels_fingerprint(changed)


def test_answers_notes_says_when_every_answer_has_inline_markers():
    rows = [_answer_row("a", "Inline [1].", [1]), _answer_row("b", "Ranges [2-3].", [2, 3])]
    assert answers_notes({"x": _run(rows)}).endswith("cited at least one passage, with inline `[n]` markers.")


def test_results_line_comes_from_the_saved_results(tmp_path):
    retrieval = {"meta": {"k": 5}, "summary": {"hybrid": {"questions": 25, "hit_rate@5": 0.96}}}
    rows = [_answer_row("a", "A [1].", [1]), _answer_row("b", "B [1].", [1])]
    rows[1]["correctness"] = {"verdict": "partially_correct", "score": 0.5}
    rows += [_answer_row(f"u{i}", "Not covered.", [], kind="unanswerable", abstained=True) for i in range(4)]
    answers = _run(rows, rounds=2)
    line = results_line(retrieval, answers)
    assert "top 5 for 96% of 25 questions" in line and "over 6 questions (2 retrieval rounds" in line
    assert "75% on correctness and 100% on faithfulness" in line and "declined all 4 questions" in line

    (tmp_path / "retrieval.json").write_text(json.dumps(retrieval), encoding="utf-8")
    (tmp_path / "answers_hybrid_2round.json").write_text(json.dumps(answers), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- EVAL:RESULTS:START -->\nold\n<!-- EVAL:RESULTS:END -->\n", encoding="utf-8")
    assert update_results_line(tmp_path, readme)
    assert line in readme.read_text(encoding="utf-8")
    answers["complete"] = False  # a run still in progress is not quoted at the top
    (tmp_path / "answers_hybrid_2round.json").write_text(json.dumps(answers), encoding="utf-8")
    assert not update_results_line(tmp_path, readme)


def test_answer_eval_records_the_providers_token_usage(fake_llm):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class Metered(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "metered"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
            message = AIMessage("ok", usage_metadata=usage, response_metadata={"model_name": "agent-model"})
            return ChatResult(generations=[ChatGeneration(message=message)])

    def ask(question, mode=None, max_rounds=None):
        Metered().invoke("plan")
        Metered().invoke("answer")
        return {"answer": "An answer.", "insufficient": False, "citations": [], "round": 1, "seconds": 0.1}

    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    result = run_answers(DATA, ask_fn=ask, judge=fake_llm)
    assert result["details"][0]["tokens"]["agent"] == {"input": 200, "output": 40, "total": 240}
    assert result["details"][0]["tokens"]["judge"] == {"input": 0, "output": 0, "total": 0}  # the fake reports none
    assert result["meta"]["tokens"]["agent"] == {"input": 600, "output": 120, "total": 720}  # 3 questions


def test_update_readme_replaces_only_the_marked_section(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n<!-- EVAL:RETRIEVAL:START -->\nold\n<!-- EVAL:RETRIEVAL:END -->\noutro\n", encoding="utf-8"
    )
    assert update_readme("RETRIEVAL", "| new |\n", readme)
    assert (
        readme.read_text(encoding="utf-8")
        == "intro\n<!-- EVAL:RETRIEVAL:START -->\n| new |\n<!-- EVAL:RETRIEVAL:END -->\noutro\n"
    )
    assert not update_readme("ANSWERS", "x", readme)


@pytest.mark.parametrize("env, expected", [(None, 1000), ("600", 600)])
def test_judge_caps_its_output_tokens(monkeypatch, env, expected):
    from evals import judge as judge_module

    made = {}
    monkeypatch.setattr(judge_module.llm_module, "make_llm", lambda *a, **kw: made.update(kw) or object())
    monkeypatch.setenv("JUDGE_PROVIDER", "groq")
    monkeypatch.setenv("JUDGE_MODEL", "qwen/qwen3.8-27b")
    if env:
        monkeypatch.setenv("JUDGE_MAX_TOKENS", env)
    else:
        monkeypatch.delenv("JUDGE_MAX_TOKENS", raising=False)
    _, name = judge_module.get_judge()
    assert name == "groq/qwen/qwen3.8-27b" and made["max_tokens"] == expected


def test_run_answers_waits_out_a_per_minute_limit_in_the_judge(fake_llm, tmp_path):
    from researchpilot.llm import LLMRateLimitError

    fake_llm.responses = {
        "CorrectnessVerdict": [LLMRateLimitError(daily=False), {"verdict": "correct", "reason": "ok"}]
    }
    result = run_answers(DATA, ask_fn=_scripted_ask([]), judge=fake_llm, minute_wait=0)
    assert result["complete"] is True and result["summary"]["errors"] == 0
    assert all("judge_error" not in r for r in result["details"])
    assert [name for name, _ in fake_llm.calls].count("CorrectnessVerdict") == 3  # q1 twice, q2 once


def test_run_answers_waits_out_a_per_minute_limit_in_the_agent(fake_llm, tmp_path):
    from researchpilot.llm import LLMRateLimitError

    fake_llm.responses = {"CorrectnessVerdict": [{"verdict": "correct", "reason": "ok"}]}
    calls = []

    def ask(question, mode=None, max_rounds=None):
        calls.append(question)
        if len(calls) == 1:
            raise LLMRateLimitError(daily=False)
        return {"answer": "An answer.", "insufficient": False, "citations": [], "round": 1, "seconds": 0.1}

    result = run_answers(DATA, ask_fn=ask, judge=fake_llm, minute_wait=0)
    assert result["complete"] is True and calls[:2] == [DATA[0]["question"]] * 2


@pytest.mark.parametrize("daily, attempts", [(False, 3), (True, 1)])
def test_run_answers_stops_on_a_lasting_or_daily_limit_in_the_judge(fake_llm, tmp_path, daily, attempts):
    from researchpilot.llm import LLMRateLimitError

    fake_llm.responses = {"CorrectnessVerdict": [LLMRateLimitError(daily=daily)]}
    checkpoint = tmp_path / "answers.json"
    with pytest.raises(QuotaExhausted, match="q1"):
        run_answers(DATA, ask_fn=_scripted_ask([]), judge=fake_llm, checkpoint=checkpoint, minute_wait=0)
    assert [name for name, _ in fake_llm.calls].count("CorrectnessVerdict") == attempts
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["details"] == []


def test_run_answers_stops_on_the_agents_own_rate_limit_error(fake_llm, tmp_path):
    from researchpilot.llm import LLMRateLimitError

    def ask(question, mode=None, max_rounds=None):
        raise LLMRateLimitError(daily=True)

    assert is_rate_limit(LLMRateLimitError())
    checkpoint = tmp_path / "answers.json"
    with pytest.raises(QuotaExhausted):
        run_answers(DATA, ask_fn=ask, judge=fake_llm, checkpoint=checkpoint)
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["details"] == []  # nothing recorded as a failure
