# Measurements behind the README

Evaluation numbers in the README are generated from the result files in [`evals/results/`](../evals/results/) by
`python -m evals ... --update-readme`; per-question details are in those files. This page records the other
numbers the README quotes: what was measured, when, how, and where the record is. Nothing here was re-measured for
this page; each entry points at the record written when it was measured.

## Memory and cold start (Streamlit Community Cloud prep)

Measured 2026-10-11 on the real `streamlit run` server, over a websocket session, starting from an empty index and
model cache, with settings delivered only through `secrets.toml` and one question asked (Windows, 4 cores).

| What | Value | Record |
| --- | ---: | --- |
| Peak memory, idle server | 66 MB | commit `969be5a`; [DEPLOY.md, Memory](DEPLOY.md#memory) |
| Peak memory, cold start (download models, ingest the 5 papers) and one question | 680 MB | same |
| The same, with the cross-encoder reranker switched on | 950 MB | same |
| Before the fix (fastembed's default batch of 64) | 3,250 MB | same |
| ONNX Runtime's share of that, at batch 64 | "near 2 GB" | commit `969be5a` |
| Cold-start ingest of the 5 papers, batch 64 → batch 8 | 145 s → 91 s | commit `969be5a` |
| Two sessions at once, each adding a 5 MB PDF and asking (index built, models loaded during the run) | 457 MB | commit `980619f`; DEPLOY.md, Memory |

The ~2.7 GB memory limit of the free tier is Streamlit Community Cloud's figure, noted when the host was chosen
(commit `969be5a`); it was not measured here. Batch-size changes need re-measuring: `tests/test_runtime_env.py` pins
the sizes.

## Answer-eval token use

| What | Value | Record |
| --- | ---: | --- |
| Agent tokens, 29 questions, 1 round (2026-12-14) | about 75K | CLAUDE.md, open follow-up 7 |
| Agent tokens, 29 questions, 2 rounds (2026-12-15) | about 140K | same |
| Judge tokens per configuration (`qwen/qwen3.8-27b`) | 40–60K | same |

Method: read from the Groq console's usage dashboard on the run days; the eval did not record token use then. From
now on `python -m evals answers` records the provider's own counts (LangChain's `usage_metadata`) per question,
for the agent and the judge separately, and their totals in the result file's `meta.tokens`. A call that fails before
the provider answers reports nothing, so those totals are a lower bound on what was billed.

## The judge's output cap (`m1`–`m4`)

On 2026-12-15, during the 2-round answer eval, Groq refused a judge request whose expected output was above qwen's
1000-output-tokens-per-minute limit (`l4`; it went through on the third attempt after the per-minute waits). Commit
`47b408e` (09:05 UTC, while the run was in progress) made the judge state `max_tokens=1000` and records the longest
verdict until then as about 430 tokens; its note that the run "was judged without the cap" describes the questions
judged up to that point. The run was resumed with the cap for its last four judged questions, `m1`–`m4`; the README
caveat saying so was written when the run finished (commit `8bcfcc3`). The 1-round run (2026-12-14) and the October
runs had no cap.

## Text-quality check (unreadable and non-English text)

Calibrated 2026-10-23 for `researchpilot/ingestion/quality.py` (review pass, commit `f788b42`; thresholds and scores
in CLAUDE.md, "Review pass"). Document threshold 0.75: the sample papers score 0.96 or more, real text in 20
languages 0.97 or more after NFKC normalisation, Markdown and code 0.88 or more, and corrupted text layers 0.67 or
less. The calibration texts (Wikipedia text in 20 languages, generated mojibake) were not committed;
[`tests/test_quality.py`](../tests/test_quality.py) checks the rules on UDHR excerpts in German, Spanish, Hindi and
Chinese.

## Retrieval latency

Latency in the retrieval tables is the p50 of one run on a 4-core Windows machine, saved with that run. It varies
between runs on the same machine (the reranker table's caption compares the default reranker's p50 in the two
runs), and other work on the machine during a run inflates it, so compare modes by order of magnitude, not by the
last digit.
