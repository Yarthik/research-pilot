# ResearchPilot

[![CI](https://github.com/Yarthik/research-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Yarthik/research-pilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**An agentic research assistant over your own documents.** Ingest PDFs and web pages, ask questions, and get answers with inline citations. A LangGraph agent plans its searches, checks whether what it found is enough, and searches again when it isn't.

**English only, for now.** The embedding model and the keyword search are English, so a document in another language is indexed with a warning that answers may be less reliable, and a PDF whose text can't be read (a legacy font, or scanned pages) is refused rather than searched as gibberish.

**Live demo: [research-pilot-yarthik.streamlit.app](https://research-pilot-yarthik.streamlit.app/)** (if it has been asleep, waking it and loading the papers takes a few minutes) · **API docs:** `/docs` on any running API

## Highlights

- **Self-correcting LangGraph agent**: plan → retrieve → grade → (retrieve again | answer), with a full step trace streamed to the UI; follow-up questions are rewritten from the chat history first, and a search that can't help is not repeated
- **Hybrid retrieval**: BM25 (implemented from scratch) + dense vectors (ChromaDB), merged with Reciprocal Rank Fusion; optional cross-encoder reranking, benchmarked against plain fusion
- **Grounded answers**: structured output, inline citations validated against the sources and checked against the words of the passage they cite, unreadable passages kept away from the model, and an explicit "not in the documents" path
- **Evaluation harness**: retrieval benchmark across four retrieval modes, and LLM-judged correctness, faithfulness, abstention and a retry ablation, written straight into this README
- **Production shape**: FastAPI service (streaming endpoint, API-key auth, read-only mode), Streamlit UI, Docker + compose, free hosting on Streamlit Community Cloud, GitHub Actions CI
- **Any LLM**: Groq, OpenAI, Anthropic, Google or local Ollama through one setting; embeddings and reranking run locally on CPU for free

## How it works

```mermaid
flowchart LR
    Q([Question]) -- "with chat history" --> C[Condense<br/>rewrite as a<br/>standalone question]
    Q --> P
    C --> P[Plan<br/>split into 1-3 sub-queries]
    P --> R[Retrieve<br/>BM25 + vector → RRF<br/>optional cross-encoder]
    R --> G{Grade<br/>sufficient · retry ·<br/>out of scope}
    G -- "retry: rewrite queries<br/>(max 2 rounds)" --> R
    G -- "sufficient / out of scope" --> A[Answer<br/>cited, structured output]
    A --> O([Answer + sources + trace])
```

**Ingestion:** `PDF / URL / text → extraction (pypdf, trafilatura) → text check (unreadable text refused, other languages flagged) → sentence-aware chunking with overlap, page numbers kept → local embeddings (bge-small) → ChromaDB + BM25 index`

**Retrieval modes** (selectable per request): `vector`, `bm25`, `hybrid` (RRF, default), `hybrid_rerank` (RRF + cross-encoder).

A question that names no document at all ("What is it about?", with no earlier messages) is answered with the list of documents to choose from, without a search or an LLM call.

**Serving:**

```mermaid
flowchart LR
    U[Streamlit UI] -- "in-process (one container)" --> Core
    U -. "HTTP: API_URL set (compose)" .-> API[FastAPI<br/>/ask · /ask/stream · /ingest · /sources]
    API --> Core[researchpilot<br/>agent + retrieval]
    CLI[CLI] --> Core
    Core --> DB[(ChromaDB<br/>+ BM25)]
    Core --> LLM[[LLM provider]]
```

## Quickstart

Requires Python 3.12+.

```bash
git clone https://github.com/Yarthik/research-pilot.git
cd research-pilot
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GROQ_API_KEY (free at console.groq.com)

python -m researchpilot ingest --file data/sample_sources.txt   # 5 well-known AI papers from arXiv
python -m researchpilot ask "How does LoRA reduce the number of trainable parameters?" --trace
```

The first run downloads the local embedding model; the reranker model is downloaded only if you use `hybrid_rerank`.

`--trace` prints the agent's steps. The format looks like this (values vary by question and model):

```
plan:     queries=['ReAct prompting', 'chain-of-thought prompting'], needs_web=False
retrieve: round=1, mode=hybrid, new_chunks=10, kept_new=10, evidence=10
grade:    sufficient=True
generate: sources=10, cited=[1, 2, 6, 7]
```

### Web UI

```bash
streamlit run app/streamlit_app.py        # http://localhost:8501
```

Chat with your documents, watch the agent's steps live, click a citation or source card to read the exact passage and open the PDF at that page, switch retrieval methods, and (when the library is editable) upload PDFs or add URLs from the sidebar. Follow-up questions ("How much memory does it save?") work across the last few turns. On a read-only public demo, `ALLOW_SESSION_UPLOADS=true` lets each visitor attach up to two private files in the message box that only their own browser session can search; "What is it about?" right after attaching one searches only that file ([details](docs/DEPLOY.md#private-uploads-allow_session_uploads)). A file sent with a question is indexed as a step of its own, with its own time, so the answer's time is only the answer's.

### API

```bash
uvicorn researchpilot.api.main:app --port 8000     # interactive docs at http://localhost:8000/docs
```

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Status, chunk count, configured LLM and retrieval mode |
| `POST` | `/ask` | `{"question", "mode"?, "max_rounds"?, "history"?}` → answer, citations, trace; `history` is the earlier chat (`[{"role": "user" \| "assistant", "content"}]`) for follow-ups |
| `POST` | `/ask/stream` | Same, as newline-delimited JSON: one event per agent step, then the result |
| `POST` | `/ingest/urls` | `{"urls": [...]}` web pages or PDF links |
| `POST` | `/ingest/files` | Multipart upload of PDF / TXT / MD files |
| `GET` | `/sources` | Ingested documents |
| `DELETE` | `/sources?source=...` | Remove a document |

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "What are RAG-Sequence and RAG-Token?"}' | jq '.answer, .citations[].title'
```

Set `API_KEY` to require an `X-API-Key` header (the API logs a warning at startup when ingestion is on without one), and `ALLOW_INGEST=false` to make the corpus read-only for a public demo. URL ingestion downloads only from public http(s) addresses: private, loopback and link-local hosts are refused, at every redirect, and downloads are capped at `MAX_UPLOAD_MB` and 50 PDF pages. A request body over `MAX_UPLOAD_MB` gets a 413.

### Docker

```bash
docker compose up --build      # UI on :8501, API on 127.0.0.1:8000, sample papers ingested on first start
```

The compose setup runs the UI and API as separate services; the UI talks to the API over HTTP, and the API owns the document index. The API's port is published on 127.0.0.1 only, so other machines reach the UI but not the API. For a single container (the UI and agent in one process): `docker build -t researchpilot . && docker run -p 7860:7860 --env-file .env researchpilot`.

**Deploying the live demo** is free on [Streamlit Community Cloud](https://share.streamlit.io): connect the GitHub repo, set `app/streamlit_app.py` as the entry point and paste a few secrets, about five minutes of clicking. The app was profiled for that host's ~2.7 GB memory limit (it peaks below 1 GB, see Design decisions). Steps, secrets and the Hugging Face Docker Space alternative (now a paid feature) are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Evaluation

The `evals/` harness measures the system rather than eyeballing it. The labelled set ([evals/dataset.jsonl](evals/dataset.jsonl)) has 29 questions over the five sample papers: 21 single-document, 4 multi-document and 4 unanswerable (the answer isn't in the corpus, so the right response is to say so).

**Retrieval** (no LLM calls, free): for each question, a retrieved chunk counts as relevant if it comes from the expected paper and contains one of the labelled key phrases. Reports hit rate@5, MRR@5 and, for multi-document questions, how many of the needed papers were found.

<!-- EVAL:RETRIEVAL:START -->
| Retrieval mode | Hit rate@5 | MRR@5 | Multi-doc source recall@5 | p50 latency |
| --- | ---: | ---: | ---: | ---: |
| Vector only | 92.0% | 0.708 | 62.5% | 10 ms |
| BM25 only | 88.0% | 0.803 | 75.0% | 1 ms |
| Hybrid (RRF) | 96.0% | 0.831 | 75.0% | 11 ms |
| Hybrid + rerank | 96.0% | 0.685 | 87.5% | 1010 ms |

_25 labelled questions · embeddings `BAAI/bge-small-en-v1.5` · reranker `Xenova/ms-marco-MiniLM-L-6-v2` · chunks 1000/150 chars · run 2026-10-04 19:08 UTC_
<!-- EVAL:RETRIEVAL:END -->

**Findings.** With 25 questions, one question moves hit rate by 4 points, so differences of a question or two are noise.

- **Fusion helps.** Vector and BM25 miss different questions: BM25 can't match "position" to "positional", and vectors blur exact terms. RRF gets the best hit rate and MRR of any setup at ~11 ms, so `hybrid` is the default.
- **The cross-encoder hurt ranking.** The MiniLM reranker lowered MRR from 0.831 to 0.685 and added about a second per query on CPU. It tends to prefer passages that repeat the question's words over the passage that answers (for "Which optimizer trained the Transformer?" it ranked LoRA's hyperparameter table first). Its one gain was multi-doc recall: one more second paper found across the 4 multi-doc questions. Stronger rerankers didn't beat plain RRF either:

  | Reranker (`hybrid_rerank`) | Hit rate@5 | MRR@5 | Multi-doc source recall@5 | p50 latency |
  | --- | ---: | ---: | ---: | ---: |
  | `Xenova/ms-marco-MiniLM-L-6-v2` (default) | 96.0% | 0.685 | 87.5% | 1357 ms |
  | `jinaai/jina-reranker-v1-turbo-en` | 96.0% | 0.791 | 62.5% | 1439 ms |
  | `BAAI/bge-reranker-base` | 92.0% | 0.763 | 75.0% | 5682 ms |

- **BM25 stemming was tried and reverted.** Snowball stemming fixed word-form mismatches but cost exact-term precision: hybrid fell to 92% hit rate and 0.787 MRR.
- **One question is missed by every setup**: how LoRA initialises A and B. The answering chunk is outranked by chunks that mention LoRA's matrices more often.

Raw results are in `evals/results/experiments/`; reproduce a row with `RERANKER_MODEL=<model> python -m evals retrieval --modes hybrid_rerank`.

**Answers** (uses the LLM): runs the full agent and scores each answer with an LLM judge for **correctness** against a reference answer (correct = 1, partially = 0.5), **faithfulness** (share of the answer's claims supported by the passages it cites), citation coverage, whether it **abstains** on unanswerable questions, and false abstentions. The ablation compares one retrieval round against the self-correcting two-round loop.

<!-- EVAL:ANSWERS:START -->
| Configuration | Correctness | Fully correct | Faithfulness | Answers with citations | Abstains when it should | False abstentions | Retried | p50 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 round (no retry) | 90.0% | 84.0% | 96.3% | 100.0% | 100.0% | 4.0% | 0.0% | 2.4 s |
| 2 rounds (self-correcting) | 94.0% | 92.0% | 96.5% | 100.0% | 100.0% | 4.0% | 17.2% | 3.2 s |

_29 questions (incl. unanswerable ones) · LLM `groq/openai/gpt-oss-120b` · judge `groq/qwen/qwen3.8-27b` (prompt v2) · runs 1 round (no retry): 2026-12-14 10:48 UTC; 2 rounds (self-correcting): 2026-12-15 08:49 UTC_
<!-- EVAL:ANSWERS:END -->

**Findings.** With 29 questions, one question moves correctness by 2 to 4 points.

- **The retry helped one answer.** 5 of 29 questions retried in the 2-round run: `re3`, `l5`, `c2`, `m2` and the unanswerable `u2`. It helped `re3`: round 2 found the passage listing ReAct's search/lookup/finish actions, so the verdict went from partial to correct. The other four ended as they did without the retry (`c2` and `m2` correct, `l5` and `u2` abstaining). Of the 4-point gap in correctness, 2 points are `re3`; the rest is run-to-run variation in questions that didn't retry: `r3` and `c3` went from partial to correct, and `m1` from correct to partial (the judge says it leaves out that chain-of-thought's reliance on the model's own knowledge can lead to hallucination). The loop costs latency (p50 2.4 → 3.2 s, p95 4.7 → 10.0 s).
- **Out-of-scope questions mostly skip the second search.** With the three-way grader, 3 of the 4 unanswerable questions (`u1`, `u3`, `u4`) went straight to the answer step after one search; in October's 2-round run all three searched twice. `u2` ("What learning rate was used to train GPT-4?") still retried: the papers do report learning rates, and the grader is told to choose `retry` when unsure.
- **Abstention.** Both configurations declined all 4 unanswerable questions. The one false abstention is `l5` (how LoRA initialises A and B). The agent said the documents don't cover it, which is honest given what it retrieved: no retrieval mode finds that passage (see the retrieval Findings), and the retry's rewritten queries missed it too. It is scored incorrect.
- **Faithfulness** is about 96% in both configurations, with no invalid citations. The lowest score is `t3` (0.71 with 1 round, 0.43 with 2): the answer explains the scaling correctly but adds glosses such as "stabilises training" that the cited passages don't state. The citation check compares the words of a sentence with its passage, so it lets paraphrased additions like these through.
- **Against the October runs** (same agent, judge and judge prompt, before the JSON-schema structured output, the maths fix, the three-way grader and the citation check): correctness 88% → 90% with 1 round and 88% → 94% with 2, faithfulness 94.6% → 96.3% and 94.9% → 96.5%, abstention and false abstentions unchanged, retried 20.7% → 17.2%. The correctness gains come from a few verdicts (`r3`, `c2`, `c3`, `m1`) moving between partial and correct, the same kind of change October's own two runs showed on `r3`, so read them as "no regression" rather than as a measured improvement. The condense step for follow-ups doesn't run here: eval questions have no chat history. October's per-question results are in `evals/results/previous/`.
- **Judging.** The judge is `qwen/qwen3.8-27b`, from a different model family than the gpt-oss agent, to reduce self-grading bias. It uses judge prompt v2. The prompt was revised once, after a spot-check showed v1 penalised answers for omitting reference details the question didn't ask for: "28.4 BLEU" was marked partial for not adding "more than 2 BLEU above the previous best". On answerable questions, an answer counts as an abstention only if it cites nothing and declines (via the agent's flag or its wording); a cited answer that notes a missing detail counts as an answer. qwen has no strict JSON-schema decoding on Groq and now and then replies in plain text, so a verdict rejected by both JSON-schema mode and tool calling is requested again in JSON mode with the schema in the prompt; the prompt and model are October's.
- **Caveats.** n = 29 (25 answerable), so treat differences of a question or two as noise. The two configurations ran on different days (2026-12-14 and 2026-12-15) to fit Groq's free-tier daily token limit, so run-to-run variation is mixed into the comparison, as `r3`, `c3` and `m1` show. A 1000-token cap on the judge's output (to stay under Groq's per-minute output limit) was added partway through the 2-round run and applied to its last four judged questions (`m1`–`m4`); verdicts are far shorter than the cap.

```bash
python -m evals retrieval --update-readme                      # ~1 minute on CPU
python -m evals answers --rounds 1 --delay 30                  # one config; saved after every question
python -m evals answers --rounds 2 --delay 30                  # e.g. the next day, after the quota resets
python -m evals answers --compare-retry --update-readme        # combines the two saved runs, no LLM calls
python -m evals rejudge --rounds 1                             # re-grade saved answers after a judge-prompt change
```

Notes: each question costs about 2 to 3 agent calls and 2 judge calls per configuration. On Groq's free tier (8K tokens/min and 200K tokens/day per model) `--delay 30` avoids most per-minute limits, and one configuration of 29 questions fits in a day: about 75K agent tokens for 1 round and 140K for 2, plus 40–60K on the judge model, which has its own quota. Runs are saved after every question to `evals/results/answers_<mode>_<n>round.json`. A per-minute limit is waited out (65 s, twice at most); a daily quota, or a limit that persists, stops the run without recording that question, and re-running the same command resumes. The judge defaults to the agent's model, and using the same model for both can flatter the scores, so set `JUDGE_PROVIDER` / `JUDGE_MODEL` to a different model family (the table used `JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b`). Per-question details, including the judge's reasons, are in the JSON files. A weekly GitHub Action re-runs the retrieval benchmark.

## Configuration

Everything is set through environment variables or `.env` (see [.env.example](.env.example)).

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `openai/gpt-oss-120b` | Any of `groq`, `openai`, `anthropic`, `google_genai`, `ollama` |
| `RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25`, `hybrid`, `hybrid_rerank` |
| `FINAL_K` / `CANDIDATE_K` | `5` / `20` | Chunks kept per query / candidates per retriever before fusion |
| `MAX_RETRIEVAL_ROUNDS` | `2` | `1` turns off the self-correcting retry |
| `MAX_EVIDENCE` | `15` | Chunks passed to the answer step |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `EMBEDDING_MODEL` / `RERANKER_MODEL` | `BAAI/bge-small-en-v1.5` / `Xenova/ms-marco-MiniLM-L-6-v2` | Local FastEmbed (ONNX) models |
| `TAVILY_API_KEY` | unset | Enables web search when the planner decides documents won't cover a question |
| `API_KEY`, `ALLOW_INGEST`, `MAX_UPLOAD_MB` | unset, `true`, `20` | API protection for public deployments |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Browser origins the API accepts (comma-separated; `*` for any). The UI calls the API from its server, so it doesn't need CORS |
| `AUTO_INGEST_SAMPLES`, `DEMO_MAX_QUESTIONS` | unset, unset | Public demo: ingest the sample papers on first start; cap questions per UI session (unset = unlimited) |
| `DEMO_DAILY_QUESTIONS` | unset | Public demo: cap UI questions per UTC day, shared by all sessions (unset = unlimited; kept in memory, so a restart resets it) |
| `ALLOW_SESSION_UPLOADS` | `false` | UI with `ALLOW_INGEST=false`: each session may add 2 private, temporary files (5 MB each; of a longer file, the first 50 pages are searched) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | unset | Send LangGraph traces to LangSmith |

Example models: OpenAI `gpt-4o-mini`, Anthropic `claude-haiku-4-5-20251001`, Ollama `llama3.1`. Model names change over time, so check your provider's list.

## Design decisions

- **Hybrid retrieval with RRF.** Dense vectors capture meaning; BM25 catches exact terms like "RAG-Token", "GSM8K" or "10,000 times" that embeddings blur. RRF merges the two rankings using ranks only, so their incompatible score scales don't matter.
- **Cross-encoder reranking is optional, not the default.** In `hybrid_rerank`, BM25 and the bi-encoder cast a wide net (20 candidates each) and a cross-encoder reads each (question, passage) pair to keep the best 5. That is the textbook precision step, but on this corpus it lowered MRR with all three rerankers tried and cost 1–6 s per query on CPU (see Findings). Plain RRF is therefore the default, and reranking stays selectable per request; it's worth re-checking on a different corpus.
- **Choosing evidence across retry rounds.** The agent can find more chunks than fit in the answer prompt, and keeping the first N would silently discard everything a retry found. In `hybrid_rerank` the whole pool is re-scored against the original question by the cross-encoder. In the other modes, results are interleaved by rank across sub-queries and the slots are split between earlier rounds and the newest one, so neither a retry nor a sub-query is dropped wholesale. Both behaviours have regression tests.
- **Bounded loop.** At most two retrieval rounds, and the grader is skipped on the last round, saving an LLM call when its verdict couldn't change anything.
- **A three-way grader verdict.** A yes/no "is the context enough?" can't tell "on topic, but a detail is missing" (searching again can help) from "the passages are about something else" (it can't), so unanswerable questions usually searched a second time before the answer step abstained. The grader now returns `sufficient`, `retry` or `out_of_scope`, and `out_of_scope` goes straight to the answer step, which abstains as before. It leans towards retrying: the prompt says to choose `retry` when unsure, an `out_of_scope` that still proposes queries counts as a retry, and an unrecognised verdict falls back to the old rule (retry if there are new queries). In the full answer eval, 3 of the 4 unanswerable questions now stop after one round (in October those three searched twice; the fourth, `u2`, which didn't then, now retries), and the answerable questions that retried before still do; there is one LLM call fewer only when more than two rounds are allowed (the last round's grade is skipped anyway), so the saving is a search round, a smaller answer prompt and its latency.
- **Follow-ups through a condense step.** The agent answers one question at a time, so "What is it about?" after a question on LoRA would otherwise search for "it" and land on an arbitrary paper. With chat history, a condense step first rewrites the question into a standalone one from the last three exchanges (each message cut to 600 characters, answers prefixed with the titles they cited), and every later step works on that. It costs one LLM call, so it only runs when there is history, and a failed call falls back to the question as asked; without history the graph is exactly what it was, which the unchanged retrieval eval and the tests confirm. The alternative, passing the whole history to every step, would make each prompt longer and the planner's queries noisier. A question sent with a newly attached file that refers to it ("What is it about?", or "Does this person know React?" when the condense step says so) is searched in that file only, so a resume's "React" can't pull in the ReAct paper.
- **Sized for a small host.** Profiling a cold start on the real Streamlit server showed 3.2 GB of memory, over the ~2.7 GB free-hosting limit. The cause was ONNX Runtime: embedding in batches of 64 peaked near 2 GB and the allocator never gave it back. Batches of 8 produce bit-identical vectors, peak at about 0.5 GB, and cut the cold-start ingest from 145 s to 91 s; the whole app now peaks at about 0.7 GB (0.95 GB with the reranker switched on). A test pins the batch sizes.
- **Private uploads without touching the shared index.** Each visitor's files get a small in-memory index of their own (vectors, plus BM25 over the shared papers and their files), searched alongside the shared ChromaDB collection with the same modes and RRF. An owner field with filtered search over one shared collection would have been the obvious alternative, but the shared index would no longer be read-only, approximate (HNSW) search over a graph full of other visitors' chunks could reorder shared results, and BM25 statistics computed over everyone's files would let one visitor's uploads shift another's scores. Here isolation depends on what a session's retriever can reach, not on remembering a filter; a session without uploads searches exactly as before (the retrieval eval is unchanged), and tests check in every mode that one session never retrieves another's chunks.
- **Graceful degradation.** If a model fails structured output, each step has a fallback (raw question as the query, plain-text answer). Configuration problems such as a missing API key, and provider rate limits or quota, are the exception: retrying or guessing can't help, so they surface as a clear error instead of a degraded answer. The UI turns a rate limit into a friendly "try again later" message and the API returns a 429.
- **Citations are checked, not trusted.** Citation numbers are parsed from the answer text (`[1]`, `[2][3]`, `[1, 4]`, `[2-4]`) and validated against the evidence list; invalid ones are reported in the trace and counted by the eval. Each citation must also share words with the sentence it's attached to: a marker whose passage shares none is removed, a sentence left with no supported citation goes, and an answer with nothing supported left becomes "the passages don't state it". The check is lenient (two shared content words, word stems count), so it catches citations with no textual link, such as an answer written from a document's title and the model's own knowledge, not a mix-up between two passages on the same topic; a stricter rule cut correct citations on the eval's answers.
- **Unreadable text is refused, not searched.** A PDF set in a pre-Unicode font extracts as mojibake ("ÃÔÊ Å‖¡—SfIM§¬…"). Indexed, it produced garbage source cards, and a model given those passages answered from the title instead. A word-statistics check at ingest (the share of words that look like words of some writing system, with no model) refuses such a document with a clear message; it was calibrated on every chunk of the sample papers, real text in 20 languages, Markdown and code, and generated mojibake: none of the real text was refused, and every corrupted document was. Passages are checked again before the model sees them, so an older index can't leak one in. Text in another language is kept and flagged, since search isn't tuned for it.
- **Testable by design.** The LLM, embeddings, vector store and reranker are injectable, so the test suite runs the real agent graph, API and UI backends without API keys or model downloads.

## Project structure

```
researchpilot/
├── config.py              settings from environment / .env, validated with Pydantic
├── llm.py                 provider-agnostic chat model, retries, config-error detection
├── ingestion/             loaders (PDF, web, text), chunking, ingest pipeline
├── retrieval/             embeddings, ChromaDB store, BM25, reranker, hybrid retriever + RRF
├── agent/                 LangGraph state, prompts, schemas, nodes, graph, citations, evidence selection
├── tools/web_search.py    optional Tavily search
├── api/                   FastAPI app and request/response schemas
└── cli.py                 command-line interface
app/, .streamlit/          Streamlit UI (styles in app/styles.css), local/HTTP backends and UI config
evals/                     dataset, metrics, LLM judge, runner, README table updater
tests/                     unit + integration tests with fakes (no keys, no downloads)
docs/, deploy/, scripts/   deployment guide, optional Hugging Face Space config, helper scripts
```

## Development

```bash
pip install -r requirements-dev.txt
pytest -m "not slow"     # what CI runs: no API keys or downloads needed
pytest -m slow           # end-to-end retrieval with the real local models
ruff check . && ruff format --check .
```

`make help` lists shortcuts for all of the above.

## Limitations and next steps

- English only: the embedding model (bge-small-en) and the keyword tokenizer are English. Documents in other languages are indexed with a warning, and answers about them are less reliable.
- Next: multilingual support (multilingual embeddings, Unicode-aware keyword search, answers in the question's language).
- Scanned PDFs need OCR first (text extraction only), and PDFs in pre-Unicode fonts are refused (their text layer can't be read).
- Conversation memory is the last three exchanges of one browser session; the agent doesn't summarise older turns.
- One shared index; a multi-user deployment would need per-user collections and auth.
- Answer-quality numbers depend on the LLM judge; spot-check the per-question JSON before quoting them.
- Ideas: semantic chunking, query-time metadata filters (per document), answer caching, a domain corpus such as FDA drug labels.

## How I built this

I built ResearchPilot with Claude Code (Anthropic) as an AI pair programmer. I worked in reviewed stages, and larger changes were tested on a preview deployment before merging.

My part: I chose the project, set the scope and direction, ran and read the evaluations, reviewed every stage, and made the key calls. For example:

- Hybrid search as the default, after the retrieval eval showed the cross-encoder reranker lowered MRR (0.83 → 0.69).
- Hosting on Streamlit Community Cloud when Hugging Face Docker Spaces became a paid feature.
- Private, per-session uploads instead of a read-only demo.
- English only, for now.
- Strict grounding over fluent answers: citations that don't match their passage are removed, and the agent says when the documents don't cover a question.

Problems I found while testing led to fixes: a phone-header regression, sources shown out of order, a 160-page PDF whose question was answered without the file, a Hindi PDF in a legacy font that extracted as garbage and got an answer from the model's own knowledge, follow-up questions that lost their context, and pointless retries on out-of-scope questions.

## License

MIT
