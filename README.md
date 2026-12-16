# ResearchPilot

[![CI](https://github.com/Yarthik/research-pilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Yarthik/research-pilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**An agentic research assistant over your own documents.** Ingest PDFs and web pages, ask questions, and get answers with inline citations. A LangGraph agent plans its searches, checks whether what it found is enough, and searches again when it isn't.

**Live demo: [research-pilot-yarthik.streamlit.app](https://research-pilot-yarthik.streamlit.app/)** (if it has been asleep, waking it and loading the papers takes a few minutes)

![ResearchPilot in dark mode, with the sidebar showing the Hybrid search method and the five papers in the library. The "May search twice" suggestion is clicked: "What tool does ReAct use for knowledge-intensive tasks like HotpotQA, and which actions does it support?" The agent's steps stream in: planned 1 search, search round 1 found 5 passages, the check finds the supported actions missing and searches again, search round 2 found 6 more, then it writes the answer. The answer says ReAct uses a simple Wikipedia web API with three actions, search, lookup and finish, with citation chips 1 and 2; clicking chip 2 highlights the second source card, ReAct page 4.](docs/images/demo.gif)

<table>
  <tr>
    <td valign="top">
      <picture>
        <source media="(prefers-color-scheme: light)" srcset="docs/images/phone-answer-light.png">
        <img src="docs/images/phone-answer-dark.png" width="240" alt="On a phone, the question What tool does ReAct use for knowledge-intensive tasks like HotpotQA, and which actions does it support? Under it: Searched 2 rounds, 8 passages, 7.7 s. The answer: ReAct uses a simple Wikipedia web API as its external tool for HotpotQA, cited with chips 1 and 2, then a list of its three actions, search, lookup and finish, cited with chip 1; below it source card 1, ReAct page 4.">
      </picture>
      <br><sub>The answer cites its sources inline; each chip links to a source card.</sub>
    </td>
    <td valign="top">
      <picture>
        <source media="(prefers-color-scheme: light)" srcset="docs/images/source-dialog-light.png">
        <img src="docs/images/source-dialog-dark.png" width="240" alt="On a phone, the Source 2 dialog: the title Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, page 9, the full cited passage, and an Open PDF at page 9 button.">
      </picture>
      <br><sub>Tap a citation to read the full passage, with a link to that page of the PDF.</sub>
    </td>
    <td valign="top">
      <picture>
        <source media="(prefers-color-scheme: light)" srcset="docs/images/declined-light.png">
        <img src="docs/images/declined-dark.png" width="240" alt="On a phone, the question What learning rate was used to train GPT-4? answered with: The provided sources do not contain any information about the learning rate used to train GPT-4. A hint below suggests asking about the papers in the library or attaching a file.">
      </picture>
      <br><sub>When the papers don't cover a question, it says so instead of guessing.</sub>
    </td>
  </tr>
</table>

<!-- EVAL:RESULTS:START -->
**Results** on the labelled set ([details](#evaluation)): `hybrid` retrieval puts a passage with the answer in the top 5 for 96% of 25 questions; over 29 questions (2 retrieval rounds, LLM-judged), answers score 94% on correctness and 96.5% on faithfulness to the cited passages, and the agent declined all 4 questions the papers don't answer.
<!-- EVAL:RESULTS:END -->

**English only, for now.** The embedding model and the keyword search are English, so a document in another language is indexed with a warning that answers may be less reliable, and a PDF whose text can't be read (a legacy font, or scanned pages) is refused rather than searched as gibberish.

## Highlights

- **Self-correcting LangGraph agent**: plan → retrieve → grade → (retrieve again | answer), with a full step trace streamed to the UI; follow-up questions are rewritten from the chat history first, and a search that can't help is not repeated
- **Hybrid retrieval**: BM25 (implemented from scratch) + dense vectors (ChromaDB), merged with Reciprocal Rank Fusion; optional cross-encoder reranking, benchmarked against plain fusion
- **Grounded answers**: structured output, inline citations validated against the sources and checked against the words of the passage they cite, unreadable passages kept away from the model, and an explicit "not in the documents" path
- **Evaluation harness**: retrieval benchmark across four retrieval modes, and LLM-judged correctness, faithfulness, abstention and a retry ablation, written straight into this README
- **Production shape**: FastAPI service (streaming endpoint, API-key auth, read-only mode), Streamlit UI, Docker + compose, free hosting on Streamlit Community Cloud, GitHub Actions CI
- **LLM providers**: Groq (tested end to end); OpenAI, Anthropic, Google and Ollama through the same setting, not run against their APIs. Embeddings and reranking run locally on CPU for free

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

The `ask` command's output, as it ran on 2026-12-16 (the answer, sources and timings vary by run and model; `--trace` adds the agent's steps):

```
LoRA keeps the original pretrained weights fixed and inserts small trainable low‑rank (rank‑decomposition) matrices into each Transformer layer. By only updating these added low‑rank matrices—often just in the attention weights while freezing the MLP modules—it dramatically cuts the count of parameters that need gradient updates, achieving reductions on the order of 10,000× compared to full fine‑tuning [1][3][4].

Sources:
  [1] LoRA: Low-Rank Adaptation of Large Language Models, p. 1  <https://arxiv.org/pdf/2106.09685>
  [3] LoRA: Low-Rank Adaptation of Large Language Models, p. 1  <https://arxiv.org/pdf/2106.09685>
  [4] LoRA: Low-Rank Adaptation of Large Language Models, p. 5  <https://arxiv.org/pdf/2106.09685>

Trace:
  plan: queries=['How does LoRA reduce the number of trainable parameters?'], needs_web=False, seconds=2.08
  retrieve: round=1, mode=hybrid, queries=['How does LoRA reduce the number of trainable parameters?'], new_chunks=5, new_web_results=0, kept_new=5, evidence=5, seconds=2.06
  grade: sufficient=True, verdict=sufficient, missing=, new_queries=[], seconds=0.7
  generate: sources=5, cited=[1, 3, 4], seconds=1.57

Total time: 8.84s
```

### Web UI

```bash
streamlit run app/streamlit_app.py        # http://localhost:8501
```

Chat with your documents, watch the agent's steps live, and click a citation or source card to read the exact passage or open the PDF at that page; follow-up questions work across the last few turns, and an editable library takes PDFs and URLs from the sidebar. On a read-only public demo, `ALLOW_SESSION_UPLOADS=true` lets each visitor attach up to two private, temporary files that only their own browser session can search ([details](docs/DEPLOY.md#private-uploads-allow_session_uploads)), and `DEMO_MAX_QUESTIONS` / `DEMO_DAILY_QUESTIONS` cap questions per session and per day.

### API

```bash
uvicorn researchpilot.api.main:app --port 8000
```

Interactive API docs are served at `/docs` on any running API (here http://localhost:8000/docs).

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

**Deploying the live demo** is free on [Streamlit Community Cloud](https://share.streamlit.io): connect the GitHub repo, set `app/streamlit_app.py` as the entry point and paste a few secrets, a few minutes of clicking. The app was profiled for that host's ~2.7 GB memory limit: a cold start with one question peaked at 680 MB ([measurements](docs/measurements.md#memory-and-cold-start-streamlit-community-cloud-prep)). Steps, secrets and the Hugging Face Docker Space alternative (now a paid feature) are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Evaluation

The `evals/` harness measures the system rather than eyeballing it. The labelled set ([evals/dataset.jsonl](evals/dataset.jsonl)) has 29 questions over the five sample papers: 21 single-document, 4 multi-document and 4 unanswerable (the answer isn't in the corpus, so the right response is to say so).

**Retrieval** (no LLM calls, free): for each question, a retrieved chunk counts as relevant if it comes from the expected paper and contains one of the labelled key phrases, which are taken from the passages that answer the question and never from the question itself (a test checks this). Reports hit rate@5, MRR@5 and, for multi-document questions, how many of the needed papers were found.

<!-- EVAL:RETRIEVAL:START -->
| Retrieval mode | Hit rate@5 | MRR@5 | Multi-doc source recall@5 | p50 latency |
| --- | ---: | ---: | ---: | ---: |
| Vector only | 92.0% | 0.631 | 50.0% | 10 ms |
| BM25 only | 88.0% | 0.743 | 62.5% | 1 ms |
| Hybrid (RRF) | 96.0% | 0.751 | 62.5% | 11 ms |
| Hybrid + rerank | 96.0% | 0.665 | 75.0% | 1017 ms |

_25 labelled questions · embeddings `BAAI/bge-small-en-v1.5` · reranker `Xenova/ms-marco-MiniLM-L-6-v2` · chunks 1000/150 chars · run 2026-12-16 16:09 UTC_
<!-- EVAL:RETRIEVAL:END -->

**Findings.** With 25 questions, one question moves hit rate by 4 points, so differences of a question or two are noise. On 2026-12-16 the key phrases of five questions (`r1`, `l3`, `c2`, `m1`, `m4`) were replaced: they repeated the question's own words ("RAG-Sequence", "inference latency", "GSM8K", "chain of thought", "attention weights"), so any chunk that echoed the question counted as relevant. With phrases found only in the answering passages, every mode keeps its hit rate, and MRR and multi-doc recall fall in every mode; the earlier results are in `evals/results/previous/retrieval_2026-10-04.json`.

- **Fusion helps.** Vector and BM25 miss different questions. BM25 misses `t5`, whose top 5 all come from LoRA's appendix on LoRA's own training: its hyperparameter table first, then passages on fine-tuning with AdamW and a linear learning-rate schedule (all five share "learning rate" and "schedule" with the question), and `c1`, where chunks that repeat "chain-of-thought prompting" outrank its definition; vectors miss `r4` (updating RAG by swapping its index). RRF misses neither, so `hybrid` has the best hit rate (only `l5` is missed) and the best MRR of the four modes, with BM25 alone within 0.01 on MRR, at about the cost of a vector search. It is the default.
- **The default cross-encoder hurt ranking.** The MiniLM reranker lowered MRR from 0.751 to 0.665 and added about a second per query on CPU. It tends to prefer passages that repeat the question's words: for "Which optimizer and learning rate schedule were used to train the Transformer?" it ranked LoRA's hyperparameter table first and the Transformer's training section fourth. Its gain is multi-doc recall: it found the second paper for `m1` and `m2` but lost it for `m3`.
- **Stronger rerankers.** `jina-reranker-v1-turbo-en` scored a slightly higher MRR than plain RRF (0.771 against 0.751), the net of 7 questions ranked higher and 5 lower, with the same hit rate and multi-doc recall, at over a second per query; `bge-reranker-base` missed `t5` and was the slowest. A gain that size is noise on 25 questions, so plain RRF stays the default and reranking stays opt-in.

<!-- EVAL:RERANKERS:START -->
| Reranker (`hybrid_rerank`) | Hit rate@5 | MRR@5 | Multi-doc source recall@5 | p50 latency |
| --- | ---: | ---: | ---: | ---: |
| `Xenova/ms-marco-MiniLM-L-6-v2` (default) | 96.0% | 0.665 | 75.0% | 1026 ms |
| `BAAI/bge-reranker-base` | 92.0% | 0.733 | 62.5% | 5934 ms |
| `jinaai/jina-reranker-v1-turbo-en` | 96.0% | 0.771 | 62.5% | 1354 ms |

_A separate run, 2026-12-16 16:05 UTC to 2026-12-16 16:09 UTC, scored with the same questions and key phrases as the table above. Latency varies between runs on the same machine: the default reranker's p50 was 1026 ms here and 1017 ms in the table above._
<!-- EVAL:RERANKERS:END -->

- **BM25 stemming was tried and reverted** (2026-10-04, scored with the earlier key phrases; the stemmer wasn't kept, so it hasn't been re-run). Snowball stemming fixed word-form mismatches but cost exact-term precision: hybrid fell from 96% hit rate and 0.831 MRR to 92% and 0.787 ([evals/results/experiments/bm25_snowball_stemming.json](evals/results/experiments/bm25_snowball_stemming.json)).
- **One question is missed by every setup**: how LoRA initialises A and B (`l5`). The answering passage shares none of the question's keywords: it says "initialization", not "initialized" (BM25 has no stemming), never says "LoRA" or "matrices", and pypdf glued "B" to the word before it ("forB"). The vector search ranks it far below the top 5.

Per-question results, including each question's top 5 in every mode (source, page, a snippet, and whether it counted as relevant), are in `evals/results/retrieval.json` and the experiment files in `evals/results/experiments/`; reproduce a reranker row with `RERANKER_MODEL=<model> python -m evals retrieval --modes hybrid_rerank --output evals/results/experiments/reranker_<name>.json`, then refresh the tables with `python -m evals retrieval --update-readme`.

**Answers** (uses the LLM): runs the full agent and scores each answer with an LLM judge for **correctness** against a reference answer (correct = 1, partially = 0.5), **faithfulness** (share of the answer's claims supported by the passages it cites), citation coverage, whether it **abstains** on unanswerable questions, and false abstentions. The ablation compares one retrieval round against the self-correcting two-round loop.

<!-- EVAL:ANSWERS:START -->
| Configuration | Correctness | Fully correct | Faithfulness | Abstains when it should | False abstentions | Retried |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 round (no retry) | 90.0% | 84.0% | 96.3% | 100.0% | 4.0% | 0.0% |
| 2 rounds (self-correcting) | 94.0% | 92.0% | 96.5% | 100.0% | 4.0% | 17.2% |

Latency p50 / p95: 1 round (no retry) 2.4 s / 4.7 s · 2 rounds (self-correcting) 3.2 s / 10.0 s. Every answer that didn't abstain cited at least one passage; some only through the model's list of sources, without inline `[n]` markers: 1 round (no retry): 2 of 24 (`re4`, `c2`); 2 rounds (self-correcting): 2 of 24 (`re1`, `c2`).

_29 questions (incl. unanswerable ones) · LLM `groq/openai/gpt-oss-120b` · judge `groq/qwen/qwen3.8-27b` (prompt v2) · runs 1 round (no retry): 2026-12-14 10:48 UTC; 2 rounds (self-correcting): 2026-12-15 08:49 UTC_
<!-- EVAL:ANSWERS:END -->

**Findings.** With 29 questions, one question moves correctness by 2 to 4 points.

- **The retry helped one answer.** 5 of 29 questions retried in the 2-round run: `re3`, `l5`, `c2`, `m2` and the unanswerable `u2`. It helped `re3`: round 2 found the passage listing ReAct's search/lookup/finish actions, so the verdict went from partial to correct. The other four ended as they did without the retry (`c2` and `m2` correct, `l5` and `u2` abstaining). Of the 4-point gap in correctness, 2 points are `re3`; the rest is run-to-run variation in questions that didn't retry: `r3` and `c3` went from partial to correct, and `m1` from correct to partial (the judge says it leaves out that chain-of-thought's reliance on the model's own knowledge can lead to hallucination). The loop costs latency, mostly in the slowest answers (the latency line under the table).
- **Out-of-scope questions mostly skip the second search.** With the three-way grader, 3 of the 4 unanswerable questions (`u1`, `u3`, `u4`) went straight to the answer step after one search; in October's 2-round run all three searched twice. `u2` ("What learning rate was used to train GPT-4?") still retried: the papers do report learning rates, and the grader is told to choose `retry` when unsure.
- **Abstention.** Both configurations declined all 4 unanswerable questions. The one false abstention is `l5` (how LoRA initialises A and B). The agent said the documents don't cover it, which is honest given what it retrieved: no retrieval mode finds that passage (see the retrieval Findings), and the retry's rewritten queries missed it too. It is scored incorrect.
- **Faithfulness** is about 96% in both configurations, with no invalid citations. The lowest score is `t3` (0.71 with 1 round, 0.43 with 2): the answer explains the scaling correctly but adds glosses such as "stabilises training" that the cited passages don't state. The citation check compares the words of a sentence with its passage, so it lets paraphrased additions like these through. Two answers in each run (1 round: `re4`, `c2`; 2 rounds: `re1`, `c2`) have no inline `[n]` markers: the agent then takes the model's own list of sources and checks it against the whole answer, so those answers skip the sentence-level check, though the judge still scored their claims against the passages.
- **Against the October runs** (same agent, judge and judge prompt, before the JSON-schema structured output, the maths fix, the three-way grader and the citation check): correctness 88% → 90% with 1 round and 88% → 94% with 2, faithfulness 94.6% → 96.3% and 94.9% → 96.5%, abstention and false abstentions unchanged, retried 20.7% → 17.2%. The correctness gains come from a few verdicts (`r3`, `c2`, `c3`, `m1`) moving between partial and correct, the same kind of change October's own two runs showed on `r3`, so read them as "no regression" rather than as a measured improvement. The condense step for follow-ups doesn't run here: eval questions have no chat history. October's per-question results are in `evals/results/previous/`.
- **Judging.** The judge is `qwen/qwen3.8-27b`, from a different model family than the gpt-oss agent, to reduce self-grading bias. It uses judge prompt v2. The prompt was revised once, after a spot-check showed v1 penalised answers for omitting reference details the question didn't ask for: "28.4 BLEU" was marked partial for not adding "more than 2 BLEU above the previous best". On answerable questions, an answer counts as an abstention only if it cites nothing and declines (via the agent's flag or its wording); a cited answer that notes a missing detail counts as an answer. qwen has no strict JSON-schema decoding on Groq and now and then replies in plain text, so a verdict rejected by both JSON-schema mode and tool calling is requested again in JSON mode with the schema in the prompt; the prompt and model are October's.
- **Caveats.** n = 29 (25 answerable), so treat differences of a question or two as noise. The two configurations ran on different days (2026-12-14 and 2026-12-15) to fit Groq's free-tier daily token limit, so run-to-run variation is mixed into the comparison, as `r3`, `c3` and `m1` show. A 1000-token cap on the judge's output (to stay under Groq's per-minute output limit) was added partway through the 2-round run and applied to its last four judged questions (`m1`–`m4`); verdicts are far shorter than the cap ([record](docs/measurements.md#the-judges-output-cap-m1m4)).

```bash
python -m evals retrieval --update-readme                      # ~1 minute on CPU
python -m evals answers --rounds 1 --delay 30                  # one config; saved after every question
python -m evals answers --rounds 2 --delay 30                  # e.g. the next day, after the quota resets
python -m evals answers --compare-retry --update-readme        # combines the two saved runs, no LLM calls
python -m evals rejudge --rounds 1                             # re-grade saved answers after a judge-prompt change
```

Notes: each question costs about 2 to 3 agent calls and 2 judge calls per configuration. Groq's free tier limits tokens per minute and per day for each model ([rate limits](https://console.groq.com/docs/rate-limits)); `--delay 30` avoids most per-minute limits, and one configuration of 29 questions fits in a day. The December runs used about 75K agent tokens for 1 round and 140K for 2, plus 40–60K on the judge model, which has its own quota (read from Groq's usage dashboard on the run days; [record](docs/measurements.md#answer-eval-token-use)); new runs save the provider's token counts in the result file (`meta.tokens`). Runs are saved after every question to `evals/results/answers_<mode>_<n>round.json`. A per-minute limit is waited out (65 s, twice at most); a daily quota, or a limit that persists, stops the run without recording that question, and re-running the same command resumes. A new run's judge defaults to the agent's model, and using the same model for both can flatter the scores, so set `JUDGE_PROVIDER` / `JUDGE_MODEL` to a different model family (the table used `JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b`). A saved run keeps the judge it was graded by, so resuming it, `--compare-retry` and `rejudge` need no judge settings; settings that name another judge stop the command without changing anything. Per-question details, including the judge's reasons, are in the JSON files. A weekly GitHub Action re-runs the retrieval benchmark.

## Configuration

Everything is set through environment variables or `.env` (see [.env.example](.env.example)).

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `openai/gpt-oss-120b` | Any of `groq`, `openai`, `anthropic`, `google_genai`, `ollama` (only Groq has been run end to end) |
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
- **Cross-encoder reranking is optional, not the default.** In `hybrid_rerank`, BM25 and the bi-encoder cast a wide net (20 candidates each) and a cross-encoder reads each (question, passage) pair to keep the best 5. On this corpus none of the three rerankers tried raised the hit rate, the best one's MRR gain was within noise and the default lowered MRR, at a second or more per query on CPU (see Findings). So plain RRF is the default and reranking stays selectable per request, worth re-checking on another corpus.
- **Choosing evidence across retry rounds.** A retry can find more chunks than fit in the answer prompt, and keeping the first N would silently discard what it found. With the reranker the whole pool is re-scored against the original question; otherwise results are interleaved by rank across sub-queries and the slots are split between earlier rounds and the newest, so neither a retry nor a sub-query is dropped wholesale (both have regression tests).
- **Bounded loop.** At most two retrieval rounds, and the grader is skipped on the last round, saving an LLM call when its verdict couldn't change anything.
- **A three-way grader verdict.** A yes/no "is the context enough?" can't tell "a detail is missing" (searching again can help) from "the passages are about something else" (it can't), so the grader returns `sufficient`, `retry` or `out_of_scope`, and `out_of_scope` goes straight to the answer step, which abstains. It leans towards retrying: the prompt says `retry` when unsure, and an `out_of_scope` that still proposes queries counts as a retry. In the full answer eval 3 of the 4 unanswerable questions stopped after one search, saving a search round and a larger answer prompt, and the answerable questions that retried before still do.
- **Follow-ups through a condense step.** With chat history, a condense step first rewrites the question into a standalone one from the last three exchanges (each message cut to 600 characters, answers prefixed with the titles they cited), and every later step works on that; otherwise "What is it about?" after a question on LoRA would search for "it". It runs only when there is history and falls back to the question as asked, so without history the graph is unchanged (the retrieval eval and the tests confirm it). A question about a newly attached file ("What is it about?") searches only that file, so a resume's "React" can't pull in the ReAct paper.
- **Sized for a small host.** A cold start on the real Streamlit server peaked at 3.25 GB, over the free tier's ~2.7 GB, because ONNX Runtime embedded in batches of 64 and never gave the memory back. Batches of 8 produce bit-identical vectors, cut the cold-start ingest from 145 s to 91 s and the peak to 680 MB (950 MB with the reranker); a test pins the batch sizes ([measurements](docs/measurements.md#memory-and-cold-start-streamlit-community-cloud-prep)).
- **Private uploads without touching the shared index.** Each visitor's files get a small in-memory index of their own, searched alongside the read-only shared collection with the same modes and RRF. An owner field with filtered search would have written to the shared index, let other visitors' chunks reorder shared HNSW results and shifted BM25 statistics; here isolation depends on what a session's retriever can reach, not on remembering a filter. A session without uploads searches exactly as before, and tests check in every mode that one session never retrieves another's chunks.
- **Hardening for a public demo.** URL ingestion downloads only from public http(s) addresses: every address the host resolves to is checked, again at each redirect, and downloads are capped in size and pages. `DEMO_DAILY_QUESTIONS` is counted on the server for all sessions together, so reloading the page doesn't reset it, and a question that fails is given back.
- **Graceful degradation.** If a model fails structured output, each step has a fallback (the raw question as the query, a plain-text answer). Configuration errors and provider rate limits are the exception, since retrying can't help: they surface as a clear error, a friendly "try again later" in the UI and a 429 from the API.
- **Citations are checked, not trusted.** Citation markers (`[1]`, `[2][3]`, `[1, 4]`, `[2-4]`) are parsed from the answer and validated against the evidence list, and each must share content words with its sentence: an unsupported marker is removed, a sentence left without one goes, and an answer with nothing supported left says the passages don't state it. The check is lenient (two shared content words, word stems count), so it catches citations with no textual link, such as an answer written from a title and the model's own knowledge, but not a mix-up between two passages on the same topic; a stricter rule cut correct citations on the eval's answers.
- **Unreadable text is refused, not searched.** A PDF in a pre-Unicode font extracts as mojibake ("ÃÔÊ Å‖¡—SfIM§¬…"), and a model given those passages answered from the title instead. A word-statistics check at ingest (no model) refuses such a document with a clear message; calibrated on the sample papers, real text in 20 languages, Markdown, code and generated mojibake, it refused none of the real text and every corrupted document ([record](docs/measurements.md#text-quality-check-unreadable-and-non-english-text)). Passages are checked again before the model sees them, and text in another language is kept but flagged.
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
docs/, deploy/, scripts/   deployment guide, measurement records, optional Hugging Face Space config, helper scripts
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
- The shared library is one admin-managed index; visitors' files live in private, temporary in-memory indexes; persistent per-user libraries would need per-user collections and auth.
- The citation check works on words: it can't tell apart two passages on the same topic, and an answer the model writes without inline markers is checked only against its whole text (2 answers in each eval run).
- The URL check resolves the host and refuses private addresses, but the download looks the host up again, so a DNS answer that changes between the check and the download (DNS rebinding) isn't stopped; pinning the checked address would close it.
- Answer-quality numbers depend on the LLM judge; spot-check the per-question JSON before quoting them.
- Ideas: semantic chunking, query-time metadata filters (per document), answer caching, a domain corpus such as FDA drug labels.

## How I built this

I built ResearchPilot with Claude Code (Anthropic) as an AI pair programmer. I worked in reviewed stages, and larger changes were tested on a preview deployment before merging.

My part: I chose the project, set the scope and direction, ran and read the evaluations, reviewed every stage, and made the key calls. For example:

- Hybrid search as the default, after the retrieval eval showed the cross-encoder reranker lowered MRR.
- Hosting on Streamlit Community Cloud when Hugging Face Docker Spaces became a paid feature.
- Private, per-session uploads instead of a read-only demo.
- English only, for now.
- Strict grounding over fluent answers: citations that don't match their passage are removed, and the agent says when the documents don't cover a question.

Problems I found while testing led to fixes: a phone-header regression, sources shown out of order, a 160-page PDF whose question was answered without the file, a Hindi PDF in a legacy font that extracted as garbage and got an answer from the model's own knowledge, follow-up questions that lost their context, and pointless retries on out-of-scope questions. A final whole-repo review, also done with Claude Code, found issues including an SSRF hole in URL ingestion and a demo quota that reset on page reload; they were fixed before sharing.

## License

MIT
