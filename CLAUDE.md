# ResearchPilot: notes for Claude Code

Portfolio project: an agentic RAG assistant (LangGraph agent, hybrid BM25 + vector retrieval with
RRF and a cross-encoder reranker, FastAPI, Streamlit, evaluation harness). The owner will show it
to employers, so it must run cleanly end to end. See README.md for the full description.

## Where things stand (read first)

**Done** (details in the stage notes below; everything is committed and pushed to `main`): real-library
fixes and pinned versions; clean PDF titles/text; retrieval eval (default `hybrid`, reranker opt-in);
answer eval on all 29 questions (1 vs 2 rounds, qwen judge); Groq JSON-schema structured output; API
and Streamlit UI verified end to end; friendly rate-limit handling (`LLMRateLimitError`, see "Rate
limits"); `DEMO_MAX_QUESTIONS` per-session limit; Streamlit Community Cloud prep including the memory fix
(cold-start peak 3.25 GB -> 0.68 GB) and the secrets/SQLite/temp-folder guards. Deployed (2026-10-11)
at https://research-pilot-yarthik.streamlit.app/; the GitHub repo (Yarthik/research-pilot) is public and
its full history was scanned for secrets (none found). After going live: `$...$` maths vs currency now
follows Pandoc's rule (`app/render.py`), and ALL-CAPS PDF titles are title-cased at ingest
(`loaders.title_case_if_all_caps`; existing indexes keep old titles until re-ingested). UI polish
(2026-10-11): visitor-facing copy that adapts to `ALLOW_INGEST`, a "How it works" expander, a blue accent
in `.streamlit/config.toml` (set under `[theme.light]` and `[theme.dark]`; a plain `[theme]` would drop
dark mode), a grouped sidebar (brand, Settings, demo limit, linked Documents, footer), plain-English
agent steps (on by default), and four example questions from the eval set (l1 shortened, m2, re3, u2), each
checked live. Before the first question the chat input sits inline under the intro: a pinned input
makes Streamlit scroll to the bottom on load, which hid the heading on phones. Step and footer wording
lives in `app/render.py`. Then (2026-10-11): landing heading "ResearchPilot" with a fixed subtitle in every
mode; the chat placeholder names the sample papers' topics only when the read-only sample corpus is all
there is. `ALLOW_SESSION_UPLOADS` (default false; UI only, needs `ALLOW_INGEST=false`) gives each browser
session up to 2 private, temporary files (PDF/TXT/MD, 5 MB; only the first 50 pages / 400k chars are
indexed; no URLs), see "Private uploads" below. Also fixed a cold-start race: concurrent first page loads each built a ChromaDB client
(`lru_cache` isn't thread-safe) and some visitors got "Could not reach the document index";
`researchpilot/caching.build_once` now guards the retriever, the ONNX models and the session registry.
UI redesign (2026-10-12): centred 820 px reading column (layout centered), Inter (loaded by an @import in `app/styles.css`; the theme's "Inter:<url>" form is ignored in [theme.light]/[theme.dark]), smaller heading scale, compact hero, 2x2 suggestion cards, citation chips that jump to source cards (snippet from the best-matching sentence, "Open PDF at page N" for arXiv, full passage in an expander), one neutral style for every alert, a first-start setup panel with progress, a questions-left meter, and hidden Streamlit chrome. All styling is in `app/styles.css` (read on every run), the helpers that depend on it in `app/ui.py`, the pure pieces in `app/render.py` (unit-tested). Muted colours are color-mix() of the text colour so one rule works in both themes; a Playwright contrast audit found every styled text at 4.76:1 or more. Don't hide `stToolbar`: it holds the phone's open-sidebar button.
UI v3 (2026-10-17, branch `ui-v3`; approved and merged to main on 2026-10-19 as 51ce8fa; branch since deleted): subtraction pass. Tokens at the top of `app/styles.css` (spacing 4-48, type 12/13/15/28, radius 8/12, colours as color-mix of the text colour on :root so dialogs, which render outside .stApp, get them). Empty state is one vertically centred group (the column's inner block has flex: 1, so it gets justify-content: center too); a submitted question is queued in `session_state.pending` and the page reruns, so the chat layout and live `st.status` appear at once. Private uploads go through `st.chat_input(accept_file="multiple")` into the same session registry (chips by the composer remove them; `st.bottom` holds the chips and the questions-left line when pinned). Steps are one `st.status` collapsing to `render.steps_summary`; sources are a two-column grid of `st.button` cards (label laid out by CSS grid: number, title, page, 2-line snippet) opening `ui.source_dialog`; chips target an anchor before each card. "How it works" is an `st.dialog`; the sidebar is brand, New chat (always present), Search method, Library, Your documents (only when attached), footer; admin controls (ALLOW_INGEST=true) sit in a *Manage library* expander. `render.fix_small_caps` rejoins "A PPLYING"-style splits in displayed passages only. Gotchas: Streamlit gives Markdown containers margin-bottom -16px (cancel it where paragraphs have no margin); Markdown icons are `span[role="img"]`; innerText applies text-transform ("YOUR DOCUMENTS"). Playwright contrast audit: every styled text 4.91:1 or more in both themes.
UI v3 polish (2026-10-19, same branch): one placeholder "Ask a question…" ("Demo limit reached" when disabled, with a dashed composer); source cards sorted by citation number; the live status keeps finished steps plus one "now doing" line (`render.next_activity`); short display names (`render.short_name`: text before the first colon, else word-boundary cut at 30 chars; full title on hover and in the dialog); library arrows share one right edge; footer model on its own line; tooltips capped at `--rp-tooltip-width`; the How-it-works baseline fix is a shared line-height (Streamlit buttons set 1.6). Unexpected answer failures now show a friendly message kept in the history (details only in the log) and refund the question. A screenshot harness that runs the real app with the tests' FakeLLM (scenarios short/long/slow/uncovered/error/ratelimit/setup) lives in Claude's scratchpad, not the repo.
Chat context (2026-10-19, branch `chat-context`; merged to main as 8d02040, branch since deleted):
- Long or failed attachments. A PDF is read only up to its first 50 pages (`load_pdf_bytes(max_pages=...)`,
  `Document.total_pages`) and any file is cut at 400k characters on a word boundary, instead of being rejected;
  `add_file` returns `kept` ({unit, kept, total}) and the chip (`render.file_chip_label`) and a notice
  (`render.kept_note`, "Indexed the first 50 of 160 pages of X.") say so. If any attached file fails (no
  text, over 5 MB, unreadable, a third file, at capacity), the question is not sent or counted, the error
  shows above the composer and the typed text is put back (`session_state.restore_text` -> `composer` key,
  set before the widget is created). Notices stay until the visitor's next action (`clear_notices`). Files that
  did attach stay attached. The composer's `max_upload_size` is the server cap (20 MB), not 5 MB: Streamlit
  refuses a larger file in the browser (red badge) and the page never sees it, so the question used to go
  without it; >20 MB still behaves that way. Every memory cap is unchanged.
- Follow-ups. A `condense` node before `plan` (graph entry is `route_start`) rewrites the question into a
  standalone one (`StandaloneQuestion`, `CONDENSE_PROMPT`) when there is history; it only runs with history (or
  with new attachments the question refers to), falls back to the question as asked on failure, re-raises
  rate limits. State keeps `question` as asked and `standalone`; `nodes._question()` is what plan, grade,
  evidence selection and generate use. History: the UI sends the last 6 messages of answered exchanges
  (answers prefixed "(Sources: titles)", questions with "(attached: ...)"); `conversation.clean_history` caps
  it again (6 messages, 600 chars each). `/ask` and `/ask/stream` take an optional `history` (validated
  `Turn`s, max 20) and return `standalone_question` / `clarification`; the API ignores attachments.
- Attached-file scope. Files attached since the last question ("fresh", tracked in the UI) are passed as
  `attachments`. A vague question with them ("What is it about?") is scoped to them without an LLM call;
  otherwise the condense step's `about_attached_files` decides. `SessionRegistry.retriever(scope=...)` returns
  a `ScopedRetriever` (only those files' chunks, same modes/RRF, plus each file's opening chunk); if the files
  are gone it falls back to the session retriever and the trace says `scope_missing`.
- Vague questions. `conversation.is_vague`: no word left after stop words, references (it, this...), document
  nouns and generic asks (about, summarize...). With no history it routes to `clarify` (no search, no LLM): a
  list of the library's titles plus the visitor's files, "Which document do you mean?" or, for plural
  questions ("What are these papers about?"), "I can search N documents". Not if there's only one document.
  The UI doesn't count it. A test checks every eval question and README example is not vague.
- Three-way grader. `ContextGrade.verdict` is a string ("sufficient" | "retry" | "out_of_scope", parsed by
  `nodes.parse_verdict`); `out_of_scope` skips the retry. Conservative: the prompt says retry when unsure,
  out_of_scope with queries counts as retry, and an unrecognised verdict uses the old rule (retry if new
  queries). The old `sufficient` field is gone (tests now script `{"verdict": "sufficient"}`).
- React vs ReAct (item 4, investigated, no tokenizer change): with a synthetic resume, "What is it about?"
  never retrieved the resume at all (BM25 sees only "about"; results were arbitrary CoT/ReAct chunks), and
  "React experience" pulled ReAct chunks through BOTH signals: BM25 lower-cases (71 shared chunks contain
  "react") and bge-small puts "React" next to the ReAct paper (pure vector mode didn't return the resume in
  its top 5). Case-sensitive BM25 would not fix the vector side and would hurt queries like "lora"; the
  attached-file scope fixes the real case.
- Small caps: `render.fix_small_caps(text, context)` also rejoins a stray last letter ("REAC T" -> "REACT",
  "AC T TRAJECTORY" -> "ACT TRAJECTORY") only if the joined word appears elsewhere in the text or the title;
  words pypdf glued to maths symbols ("betweenW") don't count, and "W AND" is no longer glued into "WAND".
  Checked against every chunk of the sample corpus: 6 changes, all correct.
- Phone header: replaced in the review pass below (the "solid chip" styled the whole header strip).
- Measured (answer eval subset, 10 questions: u1-u4, re3, l5, c2, r3, c3, m1; hybrid, 2 rounds; gpt-oss-120b,
  judge qwen3.8-27b; 84 Groq calls). Before -> after: unanswerable questions that retried 4/4 -> 0/4 (all
  `out_of_scope`); abstention accuracy 4/4 -> 4/4; false abstentions 1/6 -> 1/6 (l5, a retrieval miss);
  correctness 0.83 -> 0.83 (5/6 correct both); answerable questions that retried 3/6 -> 3/6 (re3, l5, c2:
  the same ones, verdict `retry`). Agent LLM calls per unanswerable question stay 3 (the last round's grade
  was already skipped); the answer prompt shrinks from 8-11 passages to 5 and mean latency on those 4 went
  10.7 s -> 4.5 s (noisy). Subset numbers are not in the README tables. Retrieval eval: identical in all four
  modes, per question.

Review pass (2026-10-23, same branch `chat-context`; reviewed by the owner and merged to main as 8d02040):
- Phone sidebar button (A). The old "solid chip" styled Streamlit's whole header, a container whose contents
  vary by host, so it could show as a wide bordered box over the page (not reproducible locally in Chromium,
  WebKit or Firefox; the fix removes the dependency). Now only `stExpandSidebarButton` is styled (<= 820 px
  or a coarse pointer): a fixed 40 px circle (44 px tap target via ::after), frosted = the page colour at 80%
  (`light-dark(#ffffff, #0e1117)`, Canvas fallback; `.stApp` sets color-scheme) + `backdrop-filter:
  blur(12px)`, a hairline at 14% of the text colour, a 3 px shadow. The header stays transparent with
  `pointer-events: none`. Page content starts below the button (`--rp-top`: 56 px + safe area on phones, 48
  elsewhere). Hidden while a dialog is open (`:root:has([data-testid="stDialog"])`), since the header sits
  above dialog scrims. No JavaScript. Desktop (fine pointer, > 820 px) is pixel-identical.
- English only, stated honestly (B). `ingestion/quality.py`: word statistics, no model. "clean" = share of
  words that look like words of some writing system (no symbols inside; a Latin word has natural casing and a
  vowel; no combining mark first; no mixed alphabets, CJK excepted). PDF text is NFKC-normalised, which turns
  legacy-font soup into letters (µ -> Greek μ), hence the script rules. Document threshold 0.75 (sample papers
  >= 0.96, real text in 20 languages >= 0.97 after NFKC, Markdown/code >= 0.88, corrupted layers <= 0.67);
  passage threshold 0.5 (a hyperparameter table scores 0.60). English = Latin letters >= 70% and English
  function words >= 5% (a resume 0.13, other Latin-script languages <= 0.015). Unreadable -> refused at ingest
  (session uploads: "X's text can't be read: the PDF stores its text in a non-standard font encoding or as
  images.", through the existing hold-back flow; shared ingest: a failed item). Not English -> indexed,
  `english: False` in the file info, a notice under the chips (`render.language_note`, `NOT_ENGLISH`), the
  admin report and the CLI. TXT/MD decode as UTF-8, UTF-16 (BOM) or cp1252 (`loaders.decode_text`).
  Calibration data (Wikipedia text in 20 languages, synthetic mojibake) stays in the scratchpad;
  `tests/test_quality.py` uses UDHR excerpts (de, es, hi, zh).
- Grounding (C). The answer prompt rules out titles/file names and outside knowledge and says to ignore garbled
  passages. `retrieve` drops unreadable passages (`readable_passage`; trace `unreadable`); with none left,
  `generate` answers `UNREADABLE_ANSWER` without a model call. `agent/grounding.py` checks each cited
  sentence: a marker whose passage shares < 2 content words with the sentence (1 if the sentence has only one
  or cites several passages; 5-letter stems; reporting words like "the guide describes" ignored) is removed,
  a sentence with no supported marker is dropped, and an answer with nothing cited left becomes
  `UNSUPPORTED_ANSWER`. Garbled passages support nothing; other-language passages aren't word-checked. A
  model's `cited_sources` without inline markers is checked against the whole answer (`check_listed`).
  Measured: 0 real citations removed on both subset runs; 101/111 citations re-pointed at a garbled copy of
  their passage caught. It does not catch a mix-up between two passages on the same topic (true citations
  share 30-85% of their words, wrong ones up to 47%).
- Eval subset (same 10 questions, hybrid, 2 rounds, gpt-oss-120b, judge qwen3.8-27b; ~80 Groq calls), before
  (2026-10-19) -> after (2026-10-22): correctness 0.83 -> 0.83 (5/6, the same questions), abstention accuracy
  4/4 -> 4/4, false abstentions 1/6 -> 1/6 (l5), faithfulness 1.0 -> 1.0, invalid citations 0 -> 0, retried
  3/10 -> 3/10; per question identical apart from c3 citing 4 passages instead of 3. The check removed nothing
  in that run; the changes made after it (listed-citation check, relaxed rules) were re-checked offline on its
  answers and change none. Retrieval eval: identical per question in all four modes.
- Timing (D). Attachments sent with a question are read and checked first (`SessionRegistry.prepare_files`,
  fast, so a refused file holds the question back before anything is shown), then embedded in the answer's
  live status as an `index` step ("Indexing your file: 50 pages…" under "Reading your file…"), timed on its
  own: `result["indexing"]`, summary "Indexed your file in 31 s · searched 2 rounds · 7.9 s" (each part
  non-breaking, so it wraps only at a ·). The kept-pages notice appears once indexing is done. If embedding
  fails there, the question goes back to the box uncounted. Instant steps show no "(0 s)"; step times are
  rounded like the summary.
- Hover (E). Every hover effect is inside `@media (hover: hover)`; each styled element also has a :hover rule
  for every device that keeps its resting look (Streamlit's own hover colours stuck on touch too). Probed: on
  a touch phone nothing changes after a tap; with a mouse every hover effect still shows.
- Docs (F). How it works has an "English only, for now" line; README: English-only note at the top, the
  ingestion line, two design-decision bullets, Limitations (English only; next: multilingual support).
- Also fixed: on a short screen (320 x 568, phones in landscape) the empty state's centred column overflowed
  above the top and cut off the heading (Streamlit's `flex: 1` has a zero basis): the column and its block no
  longer shrink below their content. Scripted test answers that cited passages without their words were made
  consistent.
- Verification lives in the scratchpad, not the repo: `matrix.py` (13 states x 6 viewports x 2 themes on the
  harness; phones and tablet as touch devices), `make_sheets.py`, the review file, a contact sheet, before/after
  sheets against the previous commit (a git worktree served on port 8605), WebKit and Firefox probes.

Stage 7 fixes, batch A: UI (2026-12-16, branch `polish-ui`; merged to main as 421f163):
- H1: display-only citation renumbering. `render.renumber_citations(answer, citations)` numbers cited sources
  1..n by first appearance (markers: single, lists, ranges; code and all four maths delimiters untouched; a
  marker that is already right is kept as written; sources only in `cited_sources` go last) and adds
  `display_n` (`n` kept). `render_result` applies it, so history replay does too; chips, anchors, card labels,
  card order and the dialog title use `render.shown_number`. Agent, API, trace, eval and the stored result
  (and the follow-up history) keep the agent's numbers.
- L7/N2: `render.SHARED_LIBRARY_NOTE` / `PRIVATE_FILES_NOTE` via `keep_together` (NBSP inside parts, U+2011 in
  "read-only"): they wrap only after the "·". N1: `kept_note` drops the full stop after a name ending in "…".
- N3: `render.mark_mid_sentence` puts "…" before a dialog passage that starts lower-case or with punctuation
  (dialog only; card snippets are unchanged). L13: a declined answer keeps the model's sentence; under it,
  `render.declined_hint` (a next step that depends on uploads / editable library; "papers" only while the
  library is the sample corpus). L14: `file_chip_label` is Markdown (`*name* :gray[· 50 of 60 pages]`) and
  the stylesheet ellipsizes only the name. L15: `render.library_line` under the subtitle: "In the library:
  Attention Is All You Need, Chain-of-Thought, LoRA, ReAct and RAG". The sample papers are named by the
  labels after their URLs in `data/sample_sources.txt` (`sample_labels()`, also used by the first-start
  progress; the CLI ignores them); other documents by `render.list_name` (short name cut to whole words, never
  a "…"); if the line passes 100 chars (two lines at 375 px, measured in Inter) the rest become "and N more".
  Hyphens inside names are U+2011, so "Chain-of-Thought" never splits. N5: 8 px under the pinned "N questions left".
- Verified with the fake-LLM harness (before = main in a git worktree on port 8612): header, toolbar, phone
  sidebar button and desktop collapse/expand toggles have identical boxes and computed styles in every state.
- Found on the preview, same branch: (1) the model sometimes writes no [n] markers and the agent falls back to
  its listed sources (nodes.py, "no inline markers"), so cards had no chips (live on the LoRA README question;
  re4/c2 at 1 round, re1/c2 at 2 rounds in the eval files). Display only: when `answer_html` turns no marker
  into a chip (none outside code/maths, or only non-source numbers) and there are citations, it ends with
  `render.sources_line`: a muted "Sources:" label then chips 1..n (copies as "Sources: [1, 2, 3]"). Agent,
  prompts, API and eval unchanged. (2) Card snippets use `render.card_snippet` = `mark_mid_sentence(best_snippet(...))`,
  so a snippet at a chunk's lower-case start gets "…" like the dialog (nothing cut).
- The no-marker line's label is now "Based on" (batch B), not "Sources:", since the SOURCES heading sits right under it.

Stage 7 fixes, batch B: hardening (2026-12-16, branch `hardening`, last commit d3e2a0a; merged to main as 37ba35f on
2026-12-16; batch C was branched from `hardening` before that merge):
- H3 (SSRF): `loaders.load_url` allows only http(s); `check_public_url` resolves the host (`resolve_host`,
  getaddrinfo) and refuses it unless EVERY address is public (`is_public_address`: private, loopback,
  link-local, reserved, multicast, unspecified, IPv4-mapped IPv6 all refused). Redirects are followed by hand,
  at most `MAX_REDIRECTS` = 5, each hop checked before it is requested. The body is streamed and capped at
  MAX_UPLOAD_MB (Content-Length checked first); a PDF is read up to `loaders.MAX_PDF_PAGES` = 50, the
  constant session.py now imports. The five sample papers are 15-43 pages, so the corpus is unchanged
  (all five downloaded through the new loader on 2026-12-16). Not covered: DNS rebinding between the check
  and httpx's own lookup (would need pinning the IP with sni_hostname). The CLI's `ingest` URLs go through
  the same check, so a localhost URL is refused there too. Tests: `tests/test_url_safety.py`
  (httpx.MockTransport + a fake resolver). docker-compose publishes the API on 127.0.0.1:8000;
  `CORS_ORIGINS` defaults to `http://localhost:8501,http://127.0.0.1:8501` (was "*"); the API's lifespan
  logs a warning when ALLOW_INGEST is on and API_KEY unset.
- M6: `api.main.BodySizeLimit` (pure ASGI, inside CORS): 413 when Content-Length or the counted bytes of a
  chunked body pass MAX_UPLOAD_MB + 1 MB multipart allowance (`BODY_OVERHEAD`). It raises an HTTPException
  subclass from `receive`, because FastAPI turns any other body-reading error into a 400.
- H4: `DEMO_DAILY_QUESTIONS` (unset = unlimited): `app/budget.DailyBudget` (lock; `take` checks and counts in
  one step) in `st.cache_resource(max_entries=3)` keyed by `budget.utc_today()`. Taken just before a question
  is queued (after attachments pass their checks); `pending["budget_day"]` records the day so
  `refund_question` gives it back to that day (rate limit, failure, held-back file, clarification), exactly
  where `questions_asked` is refunded. Used up: `render.DAILY_LIMIT_NOTICE` (resets 00:00 UTC / 5:30 AM IST),
  the composer disabled with "Demo limit reached", no suggestions. If another visitor took the last question
  after the page was drawn, the question is silently not sent and the rerun shows the notice (Streamlit
  won't put text back into a disabled chat box). The questions-left meter shows min(session left, daily left)
  of the limits that are set, so it never promises more than can be asked. A restart resets
  the count (documented in DEPLOY.md). AppTest tests use the `day` fixture (patches `budget.utc_today`,
  clears st.cache_resource).
- L1: chat box `max_chars=MAX_QUESTION_CHARS` (2000, from `api/schemas.py`, also AskRequest's cap).
  `llm.is_request_too_large` (HTTP 413, or "Request too large": Groq's text for a request over the TPM/OTPM
  limit, which also says "per minute" and "billing") -> `LLMRateLimitError(too_large=True)`;
  `render.rate_limit_notice(daily, too_large)` asks for a shorter question. The API's 429 body and the stream's
  rate_limit event carry `too_large`; ApiBackend passes it through. Still a rate-limit error everywhere else
  (refunds, eval quota stop, retries).
- M7: `render.unlink_unsourced` (called by `answer_html` on prose segments, before chips): a Markdown
  link/image, a bare http(s):// or www. URL, or a link definition ("[1]: url") stays a link only if
  `url_in_passages` finds the URL in a cited passage (scheme, "www." and trailing punctuation ignored, case
  ignored, must match a whole URL, not a prefix or inside another host). Otherwise: link text only (a
  "[1](url)" keeps its marker so it becomes a chip), bare URLs split by `<span class="rp-url">https:</span>//`
  (or `<span>w</span>ww.`), and any leftover "](" escaped. Display only; code and maths untouched. Checked
  in Chromium on a real Streamlit page: a backslash escape (`https\://`) does NOT stop Streamlit's autolinks
  (they are found per text node after escapes are resolved), and a span around "www." alone still links
  "http://www"; the test helper `_links` in test_render.py models exactly that.
- L2: `nodes.LLM_FAILED_ANSWER` replaces "Sorry, the language model request failed: <provider text>";
  `/ask/stream` sends `{"type": "error", "code": "internal", "detail": UNEXPECTED_ERROR}` (config errors
  keep their message, code "config"); details are logged. Trace steps still carry `error` text (the eval
  reads it), and the UI shows those only as "the model call failed".
- L3: `ingest_document` embeds before `delete_source`, so a failed embedding keeps the old copy (test checked
  to fail on the old order). L4: the API-key test is parametrised over every APIRoute except /health (a test
  pins the list); /health, /docs and /openapi.json stay public. L5: ruff 0.16.10, pytest 9.1.1, pytest-cov
  7.1.0 pinned in requirements-dev.txt. L6: .dockerignore has .env, .env.* (not .env.example) and
  .streamlit/secrets.toml.

Stage 7 fixes, batch C: README and evals (2026-12-16, branch `readme-evals` from `hardening`; merged to main as 8604eea on 2026-12-16):
- M8 key phrases: r1, l3, c2, m1, m4 had phrases copied from the question; replaced (choices and reasons in the commit
  message, decided before re-running) with phrases found only in the answering chunks.
  `test_no_key_phrase_is_in_its_own_question` pins it. Retrieval re-run: hit rates unchanged, MRR / multi-doc recall
  down in every mode (hybrid 0.831/75% -> 0.751/62.5%; MiniLM rerank 0.685/87.5% -> 0.665/75%). The October file is
  `evals/results/previous/retrieval_2026-10-04.json`. Reranker experiments re-run with the new labels (models download
  on first use): jina-turbo now edges RRF on MRR (0.771 vs 0.751, net of 7 up / 5 down), bge-base 0.733; the default
  stays `hybrid`. The stemming experiment was not re-run (code never committed, stemmer not installed) and is labelled.
  Findings corrected: BM25 does match t4 ("position"); its misses are t5 and c1. l5's chunk has none of the
  question's BM25 tokens (lora, matrices, b, initialized).
- Retrieval results carry `meta.labels` (`run.labels_fingerprint`); the reranker table (`report.reranker_table`,
  README markers EVAL:RERANKERS) is generated from `evals/results/experiments/reranker_*.json` and says "same key
  phrases" only if the fingerprints match. `python -m evals retrieval --output PATH` saves an experiment without
  touching retrieval.json or the README. Run experiments with nothing else on the CPU: an AppTest run during the jina
  run inflated its p50 from ~1.3 s to 2.1 s (it was re-run).
- M2: the answers table drops "Answers with citations" when every row is 100%; latency moved out of the table into
  `report.answers_notes` (p50/p95 per configuration + `citation_stats`: answers cited only through the model's source
  list, no inline [n]: 1 round re4, c2; 2 rounds re1, c2). M1: `report.results_line` (README markers EVAL:RESULTS,
  refreshed by either `--update-readme`; needs complete default-config results). M5: `docs/measurements.md` (memory,
  cold start, token costs from the Groq dashboard, the m1-m4 judge cap, text-quality calibration); the answer eval now
  saves per-question `tokens` {agent, judge} and `meta.tokens` via langchain-core's usage callback (`run._Usage`).
- README: screenshot `docs/images/answer.png` (live app, Playwright 1280 wide, 2x, light, RAG-vs-LoRA suggestion,
  177 KB; the app was asleep, so the script wakes it, then opens the app's frame URL `/~/+/`), real Quickstart output,
  shorter Web UI / Design decisions, hardening bullet, DNS-rebinding and citation-check limitations, M3 wording.
  DEPLOY.md checklist updated to the current UI text. UI: no declined-question hint once a session or daily limit is
  reached (`render_result` checks `blocked`). Groq questions used: 2 (Quickstart, screenshot).

Final verification pass (2026-12-16, branch `deploy-note`; merged to main with --no-ff, then `polish-ui`, `hardening`,
`readme-evals` and `deploy-note` were deleted locally and on GitHub, each checked fully merged first):
- Verified every Stage 7 review ID against the code and README (all fixed but L12, done here), the live app at
  1280 and 375 px (one suggestion question: chips and cards both 1, 2, 3), and README numbers against the files.
- DEPLOY.md checklist: reboot from *Manage app* after pushing changes to `app/` modules (a hot reload kept an old
  `render.py` imported and the new page failed with an ImportError after the push that brought main to 08c83f4).
- Evals: a saved run keeps its judge (`judge.get_judge(saved)`, `run._judge_for`), so `--compare-retry`, resuming and
  `rejudge` need no JUDGE_* settings; settings naming another judge stop with both names; no message suggests
  deleting a result file (`run._matching_setting` says which flag or variable matches).
- Retrieval results save each question's top k per mode (`top`: source, page, snippet, relevant). Re-run with the
  three reranker experiments: every per-question score identical, only latencies and dates changed. The t5 BM25
  finding was reworded to what the saved top 5 shows (one hyperparameter table, then LoRA training prose); the
  reranker's t5 finding (table first, Transformer training section fourth) is confirmed.
- Local index re-ingested (LoRA and ReAct titles title-cased; all 583 chunks byte-identical); Quickstart output in
  the README re-run (1 Groq question).

README visuals (2026-12-16, branch `readme-visuals`): `docs/images/answer.png` replaced by a hero `demo.gif` (local app,
real model, dark, 1440x900 @2x, the ReAct suggestion searching 2 rounds, a chip click ringing its card) and a 3-tile
row of phone screens (375x812 @2x, light + dark via `<picture>`), in story order: the ReAct answer (retaken: frame
starts at the question bubble, both cards complete above the message box), the source dialog (RAG p. 9, from a
RAG-vs-LoRA session), the declined GPT-4 question. Gotchas: Chromium's screencast (Playwright video, CDP startScreencast, headless-shell and new headless alike)
sends 1x frames at device scale 2, so the GIF is built from CDP `captureScreenshot` with `clip.scale=2` (~8.7 fps),
re-timed to 15 fps without interpolation; preload `document.fonts` first, or the first code span reflows the answer
when Source Code Pro arrives; the finished answer is preceded by ~0.3 s with the status collapsed and no body (skipped).
Capture scripts and a FakeLLM harness of the real app stayed in the scratchpad.
Chip groups never split (same branch): `render.cite_chips` puts a run of adjacent groups ("[1][2]", "[1] [2]") in
one nowrap `.rp-cites` wrapper and turns the space before the run into a no-break space (`render.NBSP`); the
"Based on" line is glued the same way. Each group keeps its hidden brackets, so copy text is unchanged (Chromium
copies the NBSP as a plain space, checked with a real Ctrl+C). Checked on the harness with the phone tile's answer
at 320-430 px, 375 and 1440, both themes; the phone answer tile was then retaken (ReAct, 2 rounds), and once more
because that take's badge read 23.9 s (Groq was slow; README 2-round p95 is 10.0 s): the tile now shows 7.7 s.
The hero GIF has the tiles' hairline and rounded corners (corners transparent, 1-bit), written by Pillow: ffmpeg's
GIF encoder stores whole frames once the palette has a transparent colour (17 MB vs 454 KB). The tiles are a
borderless centred <p> (3 x width=32%) with one caption line, no table (GitHub draws cell borders); the caption is
plain paragraph text (no <sub>, which GitHub renders tiny). demo.gif was re-recorded on 2026-12-17 after the
chip-group fix (the first try wrote no inline markers, only the "Based on" line; the second, 2 rounds, 7.1 s, chips
[1][2] and [2], qualified): 11.47 s, 467 KB. In that take card 2 was drawn 1.45 s after the answer text, so those
frames are skipped like the collapse blink (cut from the last live-steps frame to the complete answer).

**Tests:** 462 collected = 461 fast (`-m "not slow"`) + 1 slow; ruff clean (readme-visuals, 2026-12-17). Update when it changes.

**Hosting plan:** the main host is Streamlit Community Cloud (free, ~2.7 GB RAM): entry point
`app/streamlit_app.py`, Python 3.12, settings as quoted top-level TOML secrets
(`.streamlit/secrets.toml.example`; steps in `docs/DEPLOY.md`). Live at
https://research-pilot-yarthik.streamlit.app/ (linked at the top of the README); it redeploys on every
push to `main`. The Hugging Face Docker Space (`scripts/deploy_hf_space.sh`) now needs a paid plan and
stays optional, as do Docker Compose and any container host.

**Open follow-ups:**
1. Partly done (2026-12-16): on the live app, the checklist's landing, suggestion-answer, read-only-library and
   questions-left items pass, and the app indexes and answers, so the host's SQLite and storage folder work.
   Still to check by hand: the private-upload item (attach a PDF, a second browser can't see it).
2. Done: CI is green on the public repo on every push (latest checked: 08c83f4, 2026-12-16).
3. `l5` (how LoRA initialises A and B) is never retrieved by any mode, so the agent honestly abstains. The
   passage exists (page 4), but pypdf glues maths letters to words ("forB") and BM25 has no stemming.
4. BM25 has no stemming. Snowball stemming was tried and reverted (hybrid hit rate 96% -> 92%, lower MRR);
   retry only with a larger eval set.
5. Optional: ship the sample corpus's chunks and vectors as a snapshot, so a cold start or wake-up
   doesn't download and embed five PDFs (about 90 s here, 2-4 min expected on the free tier).
6. Minor: a rate-limited visitor waits ~13 s before the friendly message (3 agent retries x 3 SDK
   retries). The daily-vs-per-minute wording depends on Groq's message text (per-minute markers such as
   "(OTPM)" now win over "billing", which Groq's per-minute messages also contain).
7. Done (2026-12-15): full answer eval re-run, README table and Findings refreshed. 1 round (2026-12-14) /
   2 rounds (2026-12-15): correctness 90% / 94%, fully correct 84% / 92%, faithfulness 96.3% / 96.5%,
   abstention 100%, false abstentions 4% (l5), retried 0% / 17.2% (re3, l5, c2, m2, u2). October's runs
   are in `evals/results/previous/` (88% both). Retrieval eval identical per question. Start a NEW run with
   `JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b` (without them a new run's judge is the agent model); a saved
   run (resume, `--compare-retry`, `rejudge`) uses the judge in its file's meta, and settings naming another judge
   stop the command without changing anything.
   Measured cost: ~75K agent tokens for 1 round, ~140K for 2, 40-60K judge tokens. qwen on Groq caps output
   at 1000 tokens/minute: the judge states max_tokens=1000 (`JUDGE_MAX_TOKENS`), the eval waits out
   per-minute limits (65 s, twice), and `llm._with_schema` falls back to JSON mode when qwen's reply fails
   both JSON-schema mode and tool calling.
8. A file over 20 MB attached in the composer is refused by Streamlit in the browser and the question goes
   without it (no server-side signal); raising the server cap would trade memory for this edge case.
9. Multilingual support (multilingual embeddings, Unicode-aware keyword search, answers in the question's
   language). Until then other languages are indexed with a notice.
10. The citation check can't tell two passages on the same topic apart; an LLM verifier (or quotes in the
   answer schema) would, at extra cost. The passage-level unreadable filter misses some garbled passages; the
   document-level check at ingest is what refuses them.
11. Clicking anything while an answer is streaming reruns the page and drops that answer (Streamlit stops the
   run), and the question stays counted. Pre-existing.

## Status

Current state (2026-12-16): complete, deployed and live.

- **Live demo** at https://research-pilot-yarthik.streamlit.app/ (Streamlit Community Cloud, deployed 2026-10-11,
  redeploys on every push to `main`). Checked on 2026-12-16 at 1280 px and 375 px: the landing page, the library
  line, "5 questions left", and one suggestion answered with chips and source cards in the same order.
- **Runs on the real libraries and models**: Groq `openai/gpt-oss-120b` end to end (CLI, API, UI); ChromaDB,
  FastEmbed embeddings and rerankers, and LangGraph streaming (slow test and evals); pinned in `requirements.txt`.
- **Evaluations on real models**: retrieval eval (no LLM) last run 2026-12-16 with the answer-only key phrases,
  reranker experiments the same day; answer eval on all 29 questions, 1 round on 2026-12-14 and 2 rounds on
  2026-12-15 (agent `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`); October's runs are in `evals/results/previous/`.
- **Stage 7 whole-repo review**: done; every item fixed in batches A (UI), B (hardening) and C (README and evals),
  merged on 2026-12-16 and verified in a final pass the same day (see the batch notes above).
- **Tests**: see the **Tests** line above; CI is green on every push.
- **Not run against their real services**: the LLM providers other than Groq (initialised with dummy keys only) and
  `docker compose up --build` on the owner's machine (no virtualization; CI builds the image and smoke-tests the API
  container instead). The Hugging Face Docker Space path (Stage 6) is kept but needs a paid plan.

The notes below record how each stage was verified, in order. Python 3.12+ (tested on 3.12.4; 3.14 is untested).
Stage 1 verified against the real libraries: ChromaDB calls in `retrieval/vector_store.py`, FastEmbed embeddings
and reranker (slow test, all four retrieval modes), the LangGraph `stream(..., stream_mode=["updates", "values"])`
in `agent/graph.py` (run by the graph tests with a fake LLM), and `init_chat_model` + `with_structured_output` for
all five providers (initialised with dummy keys, no network call).

Verified in Stage 2 with Groq `openai/gpt-oss-120b` (the old default `llama-3.3-70b-versatile` is
no longer served): the five sample papers ingest with correct titles (LoRA and ReAct in ALL CAPS until
`title_case_if_all_caps`, added after going live); `ask` returns cited answers
from the right papers, retries when round 1 misses part of a question, and says when the documents
don't cover a question. PDF text is NFKC-normalised (ligatures) and lines from fonts without a
Unicode map are dropped; gpt-oss's `【1†L1-L4】` citation markers are rewritten to `[1]`.

Stage 3: the retrieval eval runs and its table is in the README. Every answerable question's key
phrases match real chunk text (`l1`/`m2` gained "decomposition matrices", which a chunk boundary
split from "rank"). `l5` is never retrieved: a genuine failure (BM25 has no stemming, so
"initialized" misses "initialization", and pypdf glues math letters to words, e.g. "forB"). The
cross-encoder lowers MRR versus plain hybrid; see the Stage 3 commit message for the analysis.

Stage 3b: default `RETRIEVAL_MODE` is now `hybrid` (best hit rate and MRR, ~11 ms); three
rerankers (MiniLM-L-6, jina-v1-turbo, bge-reranker-base) all scored below plain RRF, so
`hybrid_rerank` is opt-in and `RERANKER_MODEL` stays MiniLM-L-6. Snowball stemming for BM25 was
tried and reverted (lower hybrid hit rate and MRR). Without a scorer, retrieve interleaves results
by rank across sub-queries so evidence trimming can't drop a whole sub-query. Experiment results are
in `evals/results/experiments/`; README "Findings" summarises them. Don't re-tune on these 25
questions without a larger eval set.

Stage 4: the answer eval ran on all 29 questions, 1 round (2026-10-09) and 2 rounds (2026-10-10),
agent `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b` (set via `JUDGE_PROVIDER`/`JUDGE_MODEL` env
vars), judge prompt v2. Both configs score 88% correctness; only 6 questions retried and only `re3`
improved. Runs checkpoint to `evals/results/answers_<mode>_<n>round.json`, resume on re-run, and stop
cleanly on 429/quota errors (including ones the agent swallows in its fallbacks). Judge prompt v1
penalised reference details the question didn't ask for; `python -m evals rejudge` re-grades saved
answers.

Stage 5: `llm.structured` uses Groq's native JSON-schema mode (`method="json_schema"`, strict on
gpt-oss), falling back to tool calling on a 400; this fixed gpt-oss's intermittent `tool_use_failed`.
The answer eval predates it. The API was checked end to end against a live server (all endpoints,
upload/URL ingest/delete, `API_KEY` 401s, `ALLOW_INGEST=false` 403s). The owner checked the
Streamlit UI by hand (sources, live steps, citations, mode switch, PDF upload/delete, URL ingest,
retry, out-of-scope question, clear chat). UI text goes through `app/render.py` (LaTeX delimiters,
currency escaping, word-boundary titles); `.streamlit/config.toml` sets the minimal toolbar and the
20 MB upload limit.

Stage 6 (Hugging Face Space prep): `DEMO_MAX_QUESTIONS` caps UI questions per browser session
(unset = unlimited; "Clear chat" doesn't reset it; tested with Streamlit AppTest in
`tests/test_ui_app.py`). `AUTO_INGEST_SAMPLES` in the UI now ingests only missing sample papers and
retries on the next page load if a download failed. A simulated fresh Space (empty storage,
`AUTO_INGEST_SAMPLES=true`, `ALLOW_INGEST=false`) ingested the 5 papers in about 2 minutes and hid
upload/delete. `scripts/deploy_hf_space.sh` exports with `core.autocrlf=false` (Git for Windows'
`git archive` otherwise writes CRLF) and has `DRY_RUN=1`; it was dry-run from Git Bash, never
pushed by Claude. Steps and Space variables are in docs/DEPLOY.md.

Rate limits: a provider 429/quota error becomes `LLMRateLimitError` (generic message, `daily` flag, raw
text only in `detail` and the logs) in `llm._Guarded`. The agent nodes re-raise it (`FATAL_LLM_ERRORS`)
instead of degrading, since before that a quota-exhausted question ended with the raw Groq JSON, org id
included, as its answer. The API returns 429 (`/ask`) or a typed `rate_limit` stream event; the UI
shows `render.rate_limit_notice` and doesn't count the question. The daily-vs-minute wording relies on
Groq's message containing "per day" / (TPD) / (RPD); otherwise the per-minute notice is shown. The
eval's quota stop recognises the new exception.

Stage 7 (Streamlit Community Cloud prep; ~2.7 GB RAM limit): profiled the real `streamlit run` server
over a websocket session with an empty index and model cache and settings delivered only through
`secrets.toml`. The first measurement was 3.25 GB peak, caused by ONNX Runtime: fastembed's default
batch of 64 peaked near 2 GB and the arena allocator never gave it back. `embeddings.BATCH_SIZE` and
`reranker.BATCH_SIZE` are now 8 (vectors are bit-identical, so the retrieval eval is unchanged;
cold-start ingest went from 145 s to 91 s); peak is now 0.68 GB, 0.95 GB with the reranker selected.
Don't raise those batch sizes without re-measuring (`tests/test_runtime_env.py` pins them). Streamlit
promotes root-level string/int/float secrets to os.environ at server start but NOT booleans, so
`app/runtime_env.py` copies the rest (`ALLOW_INGEST = false` would otherwise leave uploads on for a
public demo); the docs still tell the owner to quote every value. Also added: an old-system-SQLite
guard for ChromaDB (swap in `pysqlite3` if installed, else a clear error), and a fallback to a temp
folder when the index folder isn't writable. The friendly Groq-quota message was verified end to end
by pointing the real Groq SDK at a local server that returns HTTP 429. Not verifiable from here at the
time: the Community Cloud host itself (its SQLite version, CPU count, folder permissions); `docs/DEPLOY.md` has
the troubleshooting for each. The app has run there since 2026-10-11, so the SQLite and storage paths work. Optional follow-up for a faster cold start: ship the sample corpus's
chunks and vectors as a snapshot instead of downloading and embedding five PDFs on every wake-up.

Private uploads (`researchpilot/retrieval/session.py`): each session's files live in their own in-memory
index (chunks, normalised vectors, BM25 over shared chunks + own); `SessionRetriever` subclasses
`HybridRetriever` and only overrides `vector_search` (shared top-k merged with own top-k by cosine) and
`bm25`, so modes and RRF are unchanged. A session without uploads gets the shared retriever object itself.
The shared ChromaDB collection is never written. Chosen over an owner field + filtered search because that
would write to the shared index, could reorder shared HNSW results, and would let other sessions' files
shift BM25 IDF. The agent gets the session via `ask_stream(..., owner=...)` -> state `owner` -> retrieve
node. Limits: 2 files, 5 MB, first 50 pages / 400k chars indexed per file, 10 sessions at once, 1 h idle (lazy clean-up on
any page load plus a daemon thread every 5 min); embedding is serialised by a lock. Verified: retrieval
eval and all 232 exact rankings unchanged (u4, an unanswerable question, varies run to run in vector modes
even on the old code: HNSW on an off-topic query); two concurrent sessions each adding a 5 MB PDF and asking
peaked at 457 MB; live, session A answered from its private PDF while session B, at the same time, could
not see it. arXiv was unreachable from Claude's sandbox at the time, so those test PDFs were generated locally.

## Commands

```bash
pip install -r requirements-dev.txt
pytest -m "not slow"                  # fast suite, uses fakes (no keys, no downloads)
pytest -m slow                        # real local models + ChromaDB
ruff check . && ruff format --check .
python -m researchpilot ingest --file data/sample_sources.txt
python -m researchpilot ask "How does LoRA reduce the number of trainable parameters?" --trace
streamlit run app/streamlit_app.py
uvicorn researchpilot.api.main:app --port 8000
python -m evals retrieval --update-readme
JUDGE_PROVIDER=groq JUDGE_MODEL=qwen/qwen3.8-27b python -m evals answers --rounds 1 --delay 30  # new run; then --rounds 2
python -m evals answers --compare-retry --update-readme # combine the two saved runs (their own judge), no LLM calls
docker compose up --build              # can't run on the owner's machine (no virtualization); CI covers it
```

## Conventions

- Environment: Windows + Git Bash, venv in `.venv` (Python 3.12.4), so call `.venv/Scripts/python.exe -m ...`.
  `.gitattributes` forces LF for code files; `core.fileMode` is false locally.
- Never open or print `.env` (it holds the Groq key; the app loads it itself). Pass other settings as
  environment variables, and never write a real key into a file.
- Groq free tier: about 8K tokens/min and 200K tokens/day per model. A question costs 2-3 LLM calls, the
  answer eval about 4-5 per question per config, so keep LLM use modest and run evals one config per day.

- Fix the code to match the real library APIs; keep the architecture and public behaviour.
- Tests must not need API keys or downloads (except `-m slow`); use the fakes in `tests/conftest.py`.
- Pin versions in `requirements.txt` to the ones that actually work once verified.
- Never commit `.env` or API keys. Never invent evaluation numbers: README tables are filled only by `--update-readme` from real runs.
- If an eval question is never retrieved by any mode, check its key phrases against the actual chunk text before changing anything else.
- Commit after each working step with a clear message.

## Definition of done

1. `pytest -m "not slow"` and `pytest -m slow` pass; ruff is clean.
2. Sample papers ingest; `ask` returns cited answers for the README example questions, including one that triggers a retry and one that is not in the documents.
3. Streamlit UI works: sources list, upload, URL ingest, live agent steps, citations, mode switch.
4. API works: `/docs`, `/ask`, `/ask/stream`, upload, delete, API-key and read-only modes.
5. Retrieval eval runs and its table is in the README; the answer eval runs on a subset.
6. `docker compose up --build` works and the image builds (checked by CI only; see Commands).
7. Pushed to the public GitHub repo with CI green; the README links the live demo.
