"""Text clean-up and small HTML pieces for the Streamlit page (pure functions, unit-tested)."""

from __future__ import annotations

import html
import re

from researchpilot.agent.citations import parse_citations
from researchpilot.retrieval.bm25 import tokenize

_DISPLAY_MATH = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATH = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_CODE = re.compile(r"(```.*?```|`[^`\n]+`)", re.DOTALL)  # Markdown code: shown verbatim, left alone


def _inline_math_end(text: str, start: int) -> int | None:
    """Index of the "$" closing inline maths opened at `start`, or None if that "$" is a literal dollar.

    Pandoc's rule: the opening "$" must be followed by a non-space; the closing "$" is the next
    unescaped one, which must follow a non-space and not be followed by a digit. So "$2dr$," and
    "$d^2$" are maths, while "costs $5 and $10" is currency. Maths doesn't span a blank line.
    """
    if start + 1 >= len(text) or text[start + 1].isspace():
        return None
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text.startswith("\n\n", i):
            return None
        if text[i] == "$":
            after = text[i + 1 : i + 2]
            return None if text[i - 1].isspace() or after.isdigit() else i
        i += 1
    return None


def _escape_literal_dollars(text: str) -> str:
    """Escape every "$" that doesn't delimit $...$ or $$...$$ maths, so Streamlit can't pair it up."""
    out = []
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\":
            out.append(text[i : i + 2])  # an escape, e.g. an already escaped \$
            i += 2
        elif char != "$":
            out.append(char)
            i += 1
        elif text.startswith("$$", i):
            end = text.find("$$", i + 2)
            if end == -1:
                out.append(r"\$\$")
                i += 2
            else:
                out.append(text[i : end + 2])
                i = end + 2
        elif (end := _inline_math_end(text, i)) is not None:
            out.append(text[i : end + 1])
            i = end + 1
        else:
            out.append(r"\$")
            i += 1
    return "".join(out)


def _prose_markdown(text: str) -> str:
    text = _escape_literal_dollars(text)
    text = _DISPLAY_MATH.sub(lambda m: f"$${m.group(1).strip()}$$", text)
    return _INLINE_MATH.sub(lambda m: f"${m.group(1).strip()}$", text)


def streamlit_markdown(text: str) -> str:
    """Make LLM output and PDF passages render correctly in Streamlit Markdown.

    Streamlit renders LaTeX only between $...$ and $$...$$, so models' \\( ... \\) and \\[ ... \\]
    delimiters are converted. It also treats any pair of dollar signs as maths, which would garble
    amounts like "$36,500 ... $50", so dollars that aren't maths delimiters (by Pandoc's rule) are
    escaped first. Code spans and fenced code blocks are left as they are.
    """
    parts = _CODE.split(text or "")
    return "".join(part if n % 2 else _prose_markdown(part) for n, part in enumerate(parts))


SHORT_NAME_CHARS = 30  # about one line in the sidebar and in a half-width source card


def short_name(title: str, limit: int = SHORT_NAME_CHARS) -> str:
    """A short display name: the part before the first colon ("LoRA: Low-Rank ..." -> "LoRA"),
    otherwise the title cut at a word boundary. Display only; the full title stays in the metadata."""
    title = " ".join((title or "").split())
    head, colon, _ = title.partition(":")
    if colon and head.strip() and len(head.strip()) <= limit:
        return head.strip()
    return short_title(title, limit)


def short_title(title: str, limit: int = 80) -> str:
    """Shorten a title on a word boundary, with an ellipsis, instead of cutting a word in half."""
    title = " ".join((title or "").split())
    if len(title) <= limit:
        return title
    cut = title[: limit + 1].rsplit(" ", 1)[0] if " " in title[:limit] else title[:limit]
    return cut.rstrip(" ,;:-–—") + "…"


GITHUB_URL = "https://github.com/Yarthik/research-pilot"
PROVIDER_NAMES = {
    "groq": "Groq",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google_genai": "Google",
    "ollama": "Ollama",
}


def plural(count: int, word: str, many: str | None = None) -> str:
    """E.g. "1 search round", "2 search rounds"."""
    return f"{count} {word if count == 1 else many or word + 's'}"


def model_label(provider: str, model: str) -> str:
    """E.g. "openai/gpt-oss-120b" on groq -> "gpt-oss-120b via Groq"."""
    return f"{(model or '').rsplit('/', 1)[-1]} via {PROVIDER_NAMES.get(provider, provider)}"


NBSP = "\u00a0"
NB_HYPHEN = "\u2011"  # a hyphen that never ends a line ("read-only" stays whole)


def keep_together(*parts: str) -> str:
    """Parts joined by " \u00b7 ", each part unbreakable, so a narrow line wraps only after a "\u00b7"."""
    return f"{NBSP}\u00b7 ".join(part.replace(" ", NBSP).replace("-", NB_HYPHEN) for part in parts)


SHARED_LIBRARY_NOTE = keep_together("Shared with every visitor", "read-only")
PRIVATE_FILES_NOTE = keep_together("Private to this tab", "removed after an hour idle")


def _secs(seconds) -> str:
    """11.01 -> "11", 4.42 -> "4.4"."""
    return f"{round(float(seconds or 0), 1):g}"


def steps_summary(result: dict) -> str:
    """The collapsed agent-steps line, e.g. "Searched 1 round · 5 passages · 4.4 s".

    Indexing a file sent with the question is timed on its own, and the answer's time excludes it:
    "Indexed your file in 31 s · searched 2 rounds · 7.9 s".
    """
    rounds = result.get("round") or 0
    passages = result.get("evidence_count", 0)
    seconds = _secs(result.get("seconds"))
    if result.get("clarification"):  # answered with the list of documents, without searching
        return "No search needed"
    indexing = result.get("indexing")
    if indexing:
        files = "your file" if indexing.get("files", 1) == 1 else "your files"
        parts = [
            f"Indexed {files} in {_secs(indexing['seconds'])} s",
            f"searched {plural(rounds, 'round')}",
            f"{seconds} s",
        ]
    else:
        parts = [f"Searched {plural(rounds, 'round')}", plural(passages, "passage"), f"{seconds} s"]
    # Each part keeps its words together, so a narrow screen wraps the line only between parts.
    return " · ".join(part.replace(" ", NBSP) for part in parts)


def questions_left(left: int) -> str:
    """'4 questions left', '1 question left', 'No questions left'."""
    return "No questions left" if left <= 0 else f"{plural(left, 'question')} left"


def how_it_works(mode_labels: dict[str, str], mode_help: dict[str, str], mode: str, max_rounds: int) -> str:
    """The "How it works" dialog: the agent's loop, the search methods and the selected one."""
    retry = (
        f"If something is missing, it rewrites the searches and looks again (up to {plural(max_rounds, 'round')})."
        if max_rounds > 1
        else "Retrying is switched off, so it answers after one search round."
    )
    modes = "\n".join(f"- **{label}**: {mode_help[m]}" for m, label in mode_labels.items())
    return f"""
1. **Plan**: splits your question into one to three focused searches.
2. **Retrieve**: finds the most relevant passages in the documents.
3. **Grade**: checks whether those passages are enough to answer.
4. **Retry or answer**: {retry} When the passages are about something else entirely, it stops early: \
searching again can't help. Then it answers, citing the passages it used, or says the documents don't cover it.

**Follow-up questions**: it remembers the last few turns, so you can ask "What about its memory use?" or \
"Which paper was that?". Before planning, it rewrites a follow-up into a question that stands on its own (one \
extra model call, skipped for a first question). If a question doesn't say which document it means, it lists \
them and asks.

**English only, for now**: search is tuned for English, so answers about documents in other languages are less reliable.

**Search methods** (choose one in the sidebar):

{modes}

Currently selected: **{mode_labels.get(mode, mode)}**. How well each method works is measured in the
[evaluation]({GITHUB_URL}#evaluation).
"""


def _names(titles: list[str]) -> str:
    """ "your file X" / "your files X and Y" (short names)."""
    names = [short_name(t) for t in titles]
    return f"your file {names[0]}" if len(names) == 1 else f"your files {', '.join(names[:-1])} and {names[-1]}"


def _that(titles: list[str]) -> str:
    return "that file" if len(titles) == 1 else "those files"


NOT_ENGLISH = "ResearchPilot is tuned for English; answers about this document may be less reliable."


def language_note(docs: list[dict]) -> str | None:
    """The notice beside the file chips when an attached file isn't English (None if all are)."""
    other = [d for d in docs if d.get("english") is False]
    if not other:
        return None
    if len(docs) == 1:
        return NOT_ENGLISH
    names = " and ".join(short_name(d["title"]) for d in other)
    return f"{names}: {NOT_ENGLISH.replace('this document', 'it' if len(other) == 1 else 'them')}"


def kept_note(doc: dict) -> str | None:
    """For a file cut to the demo's limits: "Indexed the first 50 of 160 pages of X." (None otherwise)."""
    kept = doc.get("kept")
    if not kept:
        return None
    name = short_name(doc["title"])
    end = "" if name.endswith("…") else "."  # "…." reads as a typo
    return f"Indexed the first {kept['kept']:,} of {kept['total']:,} {kept['unit']} of {name}{end}"


def file_chip_label(doc: dict) -> str:
    """An attached file's chip (Markdown): its short name, and how much was indexed if it was cut.

    The name is in italics and the amount in a grey span, so the stylesheet can shorten only the name on
    a narrow screen and keep "50 of 160 pages" whole (the italics are styled upright).
    """
    kept = doc.get("kept")
    name = escape_markdown(short_name(doc["title"]))
    if not kept:
        return name
    if kept["unit"] == "pages":
        amount = f"{kept['kept']} of {kept['total']} pages"
    else:
        amount = f"first {kept['kept'] // 1000}k characters"
    return f"*{name}* :gray[· {amount}]"


LIBRARY_LINE_CHARS = 100  # two lines of 13 px Inter in a 375 px wide phone's column (measured: 101 chars fit)


def list_name(name: str) -> str:
    """A name for a list: a short label stays as it is; a title becomes its short name, cut to whole words
    without a "…" (in a list, an ellipsis reads as a truncation bug)."""
    return short_name(name).removesuffix("…").rstrip(" ,;:-–—")


def library_line(names: list[str], noun: str = "papers", limit: int = LIBRARY_LINE_CHARS) -> str | None:
    """The landing page's line naming the library: "In the library: A, B, C and D".

    `names` are short labels where there are any (the sample papers': data/sample_sources.txt), else
    titles, which `list_name` shortens. If they don't fit in `limit` characters (one or two lines on
    a phone), the last ones are counted instead ("and 3 more papers"). Hyphens inside a name don't
    break ("Chain-of-" / "Thought" read as two names). None for an empty library.
    """
    names = [list_name(n).replace("-", NB_HYPHEN) for n in names if (n or "").strip()]
    if not names:
        return None

    def line(shown: list[str], rest: int) -> str:
        items = shown + ([f"{rest} more {noun if rest > 1 else noun.removesuffix('s')}"] if rest else [])
        listed = items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
        return f"In the library: {listed}"

    for count in range(len(names), 0, -1):  # too many to name: the first few and a count
        text = line(names[:count], len(names) - count)
        if len(text) <= limit or count == 1:
            return text
    return None  # unreachable


def declined_hint(partial: bool, uploads: bool, can_edit: bool, noun: str = "papers") -> str:
    """A next step under an answer the documents don't (fully) cover; the answer itself says why.

    `uploads`: visitors can attach their own files; `can_edit`: the shared library is editable (sidebar).
    """
    if partial:
        if uploads:
            return "The documents answer only part of this question. To cover the rest, attach a file about it."
        if can_edit:
            return "The documents answer only part of this question. To cover the rest, add a document in the sidebar."
        return "The documents answer only part of this question."
    tail = ", or attach your own file." if uploads else ", or add your own in the sidebar." if can_edit else "."
    return f"Try a question about the {noun} in the library{tail}"


def indexing_activity(doc: dict, number: int = 1, count: int = 1) -> str:
    """The live line while a file sent with a question is embedded: "Indexing your file: 50 pages…"."""
    which = "your file" if count == 1 else f"{short_name(doc['title'])} ({number} of {count})"
    if doc.get("pages") and doc["source"].lower().endswith(".pdf"):
        return f"Indexing {which}: {plural(doc['pages'], 'page')}…"
    return f"Indexing {which}…"


def describe_step(event: dict) -> str:
    """One plain-English line for an agent step (a streamed step event or a trace entry)."""
    step = event.get("step")
    # The time a step took; none for an instant one, where "(0 s)" would be noise.
    seconds = f" ({_secs(event['seconds'])} s)" if round(float(event.get("seconds") or 0), 1) else ""
    if step == "index":
        pages = f": {plural(event['pages'], 'page')}" if event.get("pages") else ""
        return f"Indexed your file {short_name(event.get('title', ''))}{pages}{seconds}"
    if step == "condense":
        files = event.get("files")
        if files:
            return f"Your question is about {_names(files)}, so it searches only {_that(files)}{seconds}"
        if event.get("error"):
            return f"Couldn't use the earlier messages (the model call failed), so it searches as asked{seconds}"
        if event.get("rewritten"):
            return f"Read with the earlier messages as: {event.get('question')}{seconds}"
        return f"Checked the earlier messages: the question stands on its own{seconds}"
    if step == "clarify":
        if event.get("kind") == "library":
            return "You asked about the documents as a whole, so it lists them instead of searching"
        return "Your question doesn't say which document it means, so it lists them instead of searching"
    if step == "plan":
        queries = event.get("queries", [])
        if event.get("error"):
            return f"Couldn't plan (the model call failed), so it searches for the question as asked{seconds}"
        web = " and a web search" if event.get("needs_web") else ""
        return f"Planned {plural(len(queries), 'search', 'searches')}{web}: {'; '.join(queries)}{seconds}"
    if step == "retrieve":
        web = f" and {plural(event['new_web_results'], 'web result')}" if event.get("new_web_results") else ""
        found = f"{plural(event.get('new_chunks', 0), 'new passage')}{web}"
        skipped = f", skipped {plural(event['unreadable'], 'unreadable passage')}" if event.get("unreadable") else ""
        return f"Search round {event.get('round')}: found {found}{skipped}; {event.get('evidence', 0)} in use{seconds}"
    if step == "grade":
        if event.get("skipped"):
            return "Last search round done, so it answers with what it found"
        if event.get("error"):
            return f"Couldn't check the passages (the model call failed), so it answers with what it found{seconds}"
        if event.get("sufficient"):
            return f"Checked the passages: enough to answer{seconds}"
        if event.get("verdict") == "out_of_scope":
            return f"Checked the passages: the documents don't cover this, so it doesn't search again{seconds}"
        if event.get("new_queries"):
            return f"Missing: {event.get('missing')} → searching again: {'; '.join(event['new_queries'])}{seconds}"
        return f"Something is missing: {event.get('missing')}{seconds}"
    if step == "generate":
        if event.get("unreadable"):
            return "The passages found can't be read (garbled text), so it doesn't answer from them"
        if event.get("abstained_unsupported"):
            return f"The passages don't state an answer, so it says so instead of guessing{seconds}"
        cited = len(event.get("cited", [])) or "none"
        removed = event.get("unsupported") or []
        cut = f"; removed {plural(len(removed), 'citation')} the passages don't support" if removed else ""
        return f"Wrote the answer from {plural(event.get('sources', 0), 'passage')}, citing {cited}{cut}{seconds}"
    return str(event)


def next_activity(event: dict) -> str | None:
    """The live status's "now doing" line after a step finishes (None once the answer is written)."""
    step = event.get("step")
    if step == "condense":
        return "Planning the searches…"
    if step == "plan":
        return "Searching the documents…"
    if step == "retrieve":
        return "Checking the passages…"
    if step == "grade":
        return "Searching again…" if event.get("new_queries") else "Writing the answer…"
    return None


DAILY_LIMIT_NOTICE = (
    "Thanks for trying ResearchPilot! The demo has reached its daily question limit, shared by all visitors "
    "to keep it free. It resets at 00:00 UTC (5:30 AM IST). To keep exploring now, run it yourself from the "
    f"[GitHub repository]({GITHUB_URL})."
)


def rate_limit_notice(daily: bool, too_large: bool = False) -> str:
    """What visitors see when the LLM provider's rate limit or quota stops a question (never the raw error).

    `too_large`: one request was bigger than the free tier's per-minute token limit, so waiting won't help.
    """
    if too_large:
        return (
            "This question needed more text than the demo's model accepts in one request (a free-tier limit). "
            "Please try a shorter or more specific question, or start a new chat."
        )
    if daily:
        return (
            "The demo has reached today's free-tier limit. Please try again later, "
            f"or see the [GitHub repository]({GITHUB_URL}) to run it yourself."
        )
    return "The demo is very busy right now (the free tier's per-minute limit was hit). Please try again in a minute."


# --------------------------------------------------------------------------- citation chips
# The marker forms the agent's parser accepts: [1], [2][3], [1, 4], [2-4]. Not a Markdown link "[1](url)".
_CITE_GROUP = re.compile(r"\[(\s*\d+(?:\s*[-–—]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–—]\s*\d+)?)*\s*)\](?!\()")
# Maths left by streamlit_markdown: unescaped $$...$$ or $...$ (literal dollars are already escaped).
_MATH_SPAN = re.compile(r"(\$\$.+?\$\$|(?<!\\)\$(?:\\.|[^$\\\n])+\$)", re.DOTALL)
_TAG_START = re.compile(r"<(?=[A-Za-z/!?])")


def shown_number(citation: dict) -> int:
    """The number a source is shown with: its display number if the answer was renumbered, else its own."""
    return citation.get("display_n", citation["n"])


def _protected_spans(text: str) -> list[tuple[str, bool]]:
    """Split an answer into (segment, protected) pieces; code and maths (all four delimiters) are protected."""
    out: list[tuple[str, bool]] = []
    for n, part in enumerate(_CODE.split(text or "")):
        if n % 2:
            out.append((part, True))
            continue
        i = start = 0
        while i < len(part):
            end = None
            if part.startswith(("\\(", "\\["), i):
                close = part.find("\\)" if part[i + 1] == "(" else "\\]", i + 2)
                end = close + 2 if close != -1 else None
            elif part[i] == "\\":  # an escape such as \$
                i += 2
                continue
            elif part.startswith("$$", i):
                close = part.find("$$", i + 2)
                end = close + 2 if close != -1 else None
            elif part[i] == "$":
                close = _inline_math_end(part, i)
                end = close + 1 if close is not None else None
            if end is None:
                i += 2 if part.startswith("$$", i) else 1
                continue
            out += [(part[start:i], False), (part[i:end], True)]
            i = start = end
        out.append((part[start:], False))
    return out


_MAX_RANGE = 50  # as the agent's parser: a range like [1-9999] isn't read as citations


def _group_numbers(group: str) -> list[int] | None:
    """The numbers in a marker's inside ("4, 1-2" -> [4, 1, 2]); None for an absurd range."""
    numbers = []
    for piece in re.split(r"\s*,\s*", group.strip()):
        bounds = [int(x) for x in re.findall(r"\d+", piece)]
        if len(bounds) == 2:
            if not 0 <= bounds[1] - bounds[0] <= _MAX_RANGE:
                return None
            numbers.extend(range(bounds[0], bounds[1] + 1))
        else:
            numbers.extend(bounds)
    return numbers


def _format_numbers(numbers: list[int]) -> str:
    """Sorted numbers as a marker's inside: runs of three or more become ranges ([1, 2], [1-3, 5])."""
    parts, run = [], []
    for number in [*numbers, None]:
        if run and number == run[-1] + 1:
            run.append(number)
            continue
        if run:
            parts += [f"{run[0]}-{run[-1]}"] if len(run) >= 3 else [str(x) for x in run]
        run = [number] if number is not None else []
    return ", ".join(parts)


def renumber_citations(answer: str, citations: list[dict]) -> tuple[str, list[dict]]:
    """Number the cited sources 1..n in order of first appearance in the answer, for display only.

    The agent numbers sources by retrieval order, so an answer can read "[4] ... [1] ... [2]". This
    returns the answer with its markers rewritten (single, lists, ranges; code and maths left alone)
    and copies of the citations with a `display_n`, sorted by it; `n` is kept. A source the answer
    lists but never marks inline comes after the marked ones, in its own order. A marker whose
    numbers are already right is left exactly as written; numbers that aren't sources stay as they are.
    """
    known = {c["n"] for c in citations}
    segments = _protected_spans(answer)
    order = []
    for segment, protected in segments:
        if not protected:
            for match in _CITE_GROUP.finditer(segment):
                order += [n for n in _group_numbers(match.group(1)) or [] if n in known]
    order = list(dict.fromkeys(order))
    order += sorted(known - set(order))
    mapping = {old: new for new, old in enumerate(order, start=1)}

    def rewrite(match: re.Match) -> str:
        numbers = _group_numbers(match.group(1))
        if not numbers or not any(n in mapping for n in numbers):
            return match.group(0)
        if all(mapping.get(n, n) == n for n in numbers):
            return match.group(0)  # already right: keep the model's own spacing and ranges
        return f"[{_format_numbers(sorted(set(mapping.get(n, n) for n in numbers)))}]"

    text = "".join(segment if protected else _CITE_GROUP.sub(rewrite, segment) for segment, protected in segments)
    shown = [dict(c, display_n=mapping[c["n"]]) for c in citations]
    return text, sorted(shown, key=shown_number)


def source_anchor(prefix: str, number: int) -> str:
    """The HTML id of a source card, the target of its citation chips."""
    return f"{prefix}-{number}"


NBSP = " "


def cite_chips(text: str, valid: set[int], prefix: str, titles: dict[int, str] | None = None) -> str:
    """Turn citation markers into chips linking to their source cards; copying still gives "[1]".

    The brackets and commas stay in the HTML, visually hidden, so selecting and copying the answer
    yields the original plain text. Numbers that aren't valid sources stay as they were.

    Chip groups never split across lines: a run of adjacent groups ("[1][2]", "[1] [2]") shares one
    nowrap wrapper (.rp-cites), and the space before the run becomes a no-break space, so the chips move
    to the next line together with the word before them.
    """
    titles = titles or {}

    def hidden(text: str) -> str:
        return f'<span class="rp-cite-copy">{html.escape(text)}</span>'

    def chip(token: str, number: int) -> str:
        label = f"Source {number}: {titles[number]}" if titles.get(number) else f"Source {number}"
        return (
            f'<a class="rp-cite" href="#{source_anchor(prefix, number)}" title="{html.escape(label)}">'
            f"{html.escape(token.strip())}</a>"
        )

    def group(match: re.Match) -> str | None:
        """One group's chips (brackets and separators hidden), or None if it cites no valid source."""
        pieces = re.split(r"(\s*,\s*)", match.group(1))  # numbers or ranges, with the separators kept
        firsts = [int(re.search(r"\d+", piece).group()) for piece in pieces[::2]]
        if not any(number in valid for number in firsts):
            return None
        out = [hidden("[")]
        for i, piece in enumerate(pieces):
            if i % 2:
                out.append(hidden(piece))
            else:
                number = firsts[i // 2]
                out.append(chip(piece, number) if number in valid else html.escape(piece))
        out.append(hidden("]"))
        return "".join(out)

    matches = list(_CITE_GROUP.finditer(text))
    out, pos, i = [], 0, 0
    while i < len(matches):
        first = group(matches[i])
        if first is None:
            i += 1
            continue
        parts, end, i = [first], matches[i].end(), i + 1
        start = matches[i - 1].start()
        while i < len(matches):  # the run goes on while only spaces separate it from the next chip group
            gap = text[end : matches[i].start()]
            following = group(matches[i]) if not gap.strip(" \t") else None
            if following is None:
                break
            parts += [gap, following]
            end, i = matches[i].end(), i + 1
        before = text[pos:start]
        glued = before.rstrip(" \t")
        if glued != before and not glued.endswith("\n"):  # glue the run to the word before it
            before = glued + NBSP
        out += [before, '<span class="rp-cites">', *parts, "</span>"]
        pos = end
    out.append(text[pos:])
    return "".join(out)


def answer_html(answer: str, citations: list[dict], prefix: str) -> str:
    """The answer as Markdown with citation chips, safe to render with unsafe_allow_html=True.

    Maths and code are left alone. Anything in the model's text that could open an HTML tag is
    escaped, so only the chips added here are HTML (an answer can quote an uploaded file). A link
    whose URL isn't in one of the cited passages is shown as plain text (unlink_unsourced).
    """
    valid = {shown_number(c) for c in citations}
    titles = {shown_number(c): c.get("title", "") for c in citations}
    passages = "\n".join(c.get("text", "") for c in citations)
    out, chipped = [], False
    for n, part in enumerate(_CODE.split(streamlit_markdown(answer))):
        if n % 2:  # a code span or block: shown verbatim
            out.append(part)
            continue
        for m, segment in enumerate(_MATH_SPAN.split(part)):
            if m % 2:
                out.append(segment)
                continue
            escaped = unlink_unsourced(_TAG_START.sub("&lt;", segment), passages)
            chips = cite_chips(escaped, valid, prefix, titles)
            chipped = chipped or chips != escaped
            out.append(chips)
    if valid and not chipped:  # cited sources but no chip in the text: list them at the end
        out.append("\n\n" + sources_line(sorted(valid), prefix, titles))
    return "".join(out)


def sources_line(numbers: list[int], prefix: str, titles: dict[int, str] | None = None) -> str:
    """A muted "Based on 1 2 3" line of chips, for an answer that cites sources without inline markers.

    The model sometimes writes no [n] markers and the agent falls back to its listed sources, so the
    cards would have no chip pointing at them. "Based on", not "Sources:", as the SOURCES heading sits
    right under it. Copying gives "Based on [1, 2, 3]" (a no-break space after "on": the chips never
    go to a line of their own).
    """
    group = "[" + ", ".join(map(str, numbers)) + "]"
    chips = cite_chips(group, set(numbers), prefix, titles)
    return f'<p class="rp-sources-line"><span class="rp-sources-label">Based on</span>{NBSP}{chips}</p>'


# --------------------------------------------------------------------------- links in answers
# A Markdown link or image: [text](url "title"); and what GFM turns into a link by itself: http(s):// and www.
_MD_LINK = (
    r"(?P<bang>!?)\[(?P<text>[^\[\]\n]*)\]\(\s*(?:<(?P<aurl>[^<>\n]*)>|(?P<url>(?:[^\s()<>]|\([^\s()<>]*\))+))"
    r"""(?:\s+(?:"[^"\n]*"|'[^'\n]*'))?\s*\)"""
)
_BARE_URL = r"(?P<bare>(?:https?://|www\.)[^\s<>()\[\]{}\"'`]+)"
_LINKISH = re.compile(f"{_MD_LINK}|{_BARE_URL}", re.IGNORECASE)
# A link reference definition ("[1]: https://..." on its own line) would turn every "[1]" into a link.
_LINK_DEFINITION = re.compile(r"^(?P<label> {0,3}\[[^\]\n]+\]):[ \t]*<?(?P<url>[^\s<>]+)>?", re.MULTILINE)
_URL_TAIL = ".,;:!?*_~/"
_KEPT = "\x00"  # marks a link that stays, while every other "](" is escaped


def _url_key(url: str) -> str:
    """A URL without its scheme, "www." and trailing punctuation: "https://www.x.org/a/." -> "x.org/a"."""
    return re.sub(r"^(?:https?://)?(?:www\.)?", "", url, flags=re.IGNORECASE).rstrip(_URL_TAIL)


def url_in_passages(url: str, passages: str) -> bool:
    """True if `url` appears in the passages (with or without its scheme and "www.", case ignored).

    The match must end where the passage's URL ends, so a shortened path ("github.com/micro" for
    "github.com/microsoft/LoRA") doesn't count, and start at a URL's start ("evilgithub.com" isn't "github.com").
    """
    key = _url_key(url)
    if "." not in key.split("/", 1)[0]:  # no domain
        return False
    start = r"(?<![\w.@-])(?:https?://)?(?:www\.)?"
    end = r"/?(?![\w/%?#=&~+@-]|[.,;:!?][\w/%])"
    return re.search(start + re.escape(key) + end, passages or "", re.IGNORECASE) is not None


_SPLIT = '<span class="rp-url">{}</span>'


def _unlinked(text: str, url: bool = True) -> str:
    """Text that reads (and copies) as typed, without a URL in it becoming a link.

    Streamlit's GFM autolinks URLs in each text node after Markdown escapes are resolved, so a backslash
    escape doesn't help (checked in the browser). Wrapping "https:" (or the first "w" of "www.") in a span
    splits the URL across text nodes, and no single node holds a whole URL. With `url`, "_", "*" and "~" are escaped
    too, so they can't start emphasis (link text keeps its formatting).
    """
    if url:
        text = re.sub(r"([*_~])", r"\\\1", text)
    text = re.sub(r"(?i)(https?:)(?=//)", lambda m: _SPLIT.format(m.group(1)), text)
    # "www." on its own is still linked, so the split goes after the first "w".
    return re.sub(r"(?i)(w)(ww\.)", lambda m: _SPLIT.format(m.group(1)) + m.group(2), text)


def unlink_unsourced(text: str, passages: str) -> str:
    """Show a link as plain text unless its URL appears in one of the cited passages (display only).

    A model can write a URL that no passage contains (made up, or taken from the question), and a link
    in a cited answer looks endorsed. Markdown links and images become their text, bare URLs and www.
    addresses stay readable but aren't clickable, and a link definition ("[1]: url") stops being one.
    A link whose text is a citation marker ("[1](url)") keeps the marker, so it still becomes a chip.
    """

    def definition(match: re.Match) -> str:
        if url_in_passages(match["url"], passages):
            return match.group(0)
        rest = match.group(0)[len(match["label"]) + 1 :]  # after "]:"; an escaped colon ends the definition
        return f"{match['label']}\\:{_unlinked(rest)}"

    def replace(match: re.Match) -> str:
        if match["bare"] is not None:
            bare = match["bare"]
            return bare if url_in_passages(bare, passages) else _unlinked(bare)
        url = match["url"] if match["url"] is not None else match["aurl"]
        if url_in_passages(url, passages):
            return match.group(0).replace("](", f"]{_KEPT}(", 1)
        label = match["text"].strip()
        if _CITE_GROUP.fullmatch(f"[{label}]"):
            return f"[{label}]"
        return _unlinked(label, url=False) if label else _unlinked(url)

    text = _LINKISH.sub(replace, _LINK_DEFINITION.sub(definition, text))
    # Any other "](" is a link form the patterns above don't read: escaped, it shows as typed and links nowhere.
    return text.replace("](", "]\\(").replace(f"]{_KEPT}(", "](")


# --------------------------------------------------------------------------- source cards
_URL = re.compile(r"https?://[^\s<>()\[\]{}\"'`]+")
_ARXIV = re.compile(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:\.pdf)?/?$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]$])")
SNIPPET_CHARS = 250


def short_url(url: str, limit: int = 40) -> str:
    """'https://www.example.com/a/very/long/path' -> 'example.com/a/very/lo…'."""
    text = re.sub(r"^https?://(www\.)?", "", url).rstrip("/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def shorten_urls(text: str, limit: int = 40, markdown: bool = False) -> str:
    """Shorten URLs in passage text so they don't dominate; with `markdown`, keep them as links."""

    def replace(match: re.Match) -> str:
        url, tail = match.group(0), ""
        while url and url[-1] in ".,;:!?":  # sentence punctuation isn't part of the URL
            url, tail = url[:-1], url[-1] + tail
        # PDF text sometimes glues a URL to the word before it ("athttps://..."); keep them apart.
        lead = " " if match.start() and match.string[match.start() - 1].isalnum() else ""
        short = short_url(url, limit)
        if markdown:
            return f"{lead}[{_MARKDOWN_SPECIAL.sub(r'\\\1', short)}]({url}){tail}"
        return lead + short + tail

    return _URL.sub(replace, text or "")


def citing_sentences(answer: str, number: int) -> str:
    """The answer's sentences that cite `number` (the whole answer if none do)."""
    sentences = [s for s in _SENTENCE_END.split(answer or "") if number in parse_citations(s)]
    return " ".join(sentences) or answer or ""


def best_snippet(passage: str, context: str, limit: int = SNIPPET_CHARS) -> str:
    """About `limit` characters of `passage`, starting at the sentence that best matches `context`.

    Falls back to the start of the passage when no sentence shares a word with the context.
    """
    text = " ".join((passage or "").split())
    if len(text) <= limit:
        return text
    wanted = set(tokenize(context or ""))
    best_start, best_score, offset = 0, 0, 0
    for sentence in _SENTENCE_END.split(text):
        start = text.find(sentence, offset)
        score = len(set(tokenize(sentence)) & wanted)
        if score > best_score:
            best_start, best_score = start, score
        offset = start + len(sentence)
    start = best_start
    if len(text) - start < limit:  # near the end: show a full window that still contains the sentence
        start = text.find(" ", len(text) - limit) + 1
    window = text[start : start + limit + 1]
    if start + limit < len(text):  # cut on a word boundary
        window = window.rsplit(" ", 1)[0].rstrip(" ,;:.-–—") + "…"
    return ("…" if start > 0 else "") + window


_MID_SENTENCE_START = re.compile(r"[a-z,;:)\]}.]")


def mark_mid_sentence(passage: str) -> str:
    """Begin a passage with "…" when it starts mid-sentence (a lower-case word or trailing punctuation),
    as chunks cut from running text often do. Nothing is removed."""
    text = (passage or "").lstrip()
    return f"…{text}" if _MID_SENTENCE_START.match(text) else text


def card_snippet(passage: str, context: str, limit: int) -> str:
    """A source card's snippet: the best-matching window of the passage (best_snippet), with a leading "…"
    when that window starts mid-sentence, as the dialog's passage does (mark_mid_sentence). Nothing is cut."""
    return mark_mid_sentence(best_snippet(passage, context, limit=limit))


def pdf_page_url(source: str, page: int | None) -> str | None:
    """A link that opens an arXiv paper's PDF at `page` (#page=N), or None for other sources."""
    match = _ARXIV.match(source or "")
    if not match or not page:
        return None
    return f"https://arxiv.org/pdf/{match.group(1)}#page={page}"


# --------------------------------------------------------------------------- display text
_SMALL_CAPS_SPLIT = re.compile(r"\b([A-Z]) ([A-Z]{2,})\b")
_VOWELS = set("AEIOUY")
# Consonant pairs that can begin an English word; "PP", "NT", "XP" can't.
# fmt: off
_ONSETS = {
    "BL", "BR", "CH", "CL", "CR", "DR", "DW", "FL", "FR", "GH", "GL", "GN", "GR", "KN", "KR", "PH", "PL", "PR",
    "PS", "PT", "QU", "RH", "SC", "SH", "SK", "SL", "SM", "SN", "SP", "SQ", "ST", "SW", "SZ", "TH", "TR", "TS",
    "TW", "WH", "WR",
}
# fmt: on


# A word with its last letter split off ("REAC T", "AC T"): kerning in small-caps titles and headings.
_STRAY_LAST_LETTER = re.compile(r"\b([A-Z]{2,}) ([A-Z])\b(?![.\d])")
_WORDS = re.compile(r"[A-Za-z]+")
_GLUED_SYMBOL = re.compile(r"[a-z]+[A-Z]")
# Short words that often follow a one-letter symbol ("BETWEEN W AND ∆W"): "W AND" isn't "WAND".
_FUNCTION_WORDS = {"AND", "ARE", "AS", "AT", "BE", "BY", "FOR", "FROM", "IN", "IS", "IT", "OF", "ON", "OR", "THE", "TO"}


def fix_small_caps(text: str, context: str = "") -> str:
    """Rejoin words that PDF extraction split at a small-caps boundary ("A PPLYING" -> "APPLYING").

    Display only (passages and snippets), so the index and the retrieval eval are unaffected.
    A capital other than A or I is never a word on its own, so "R ELATED" is rejoined; after A or I
    the rest is rejoined only if it can't start a word, which keeps "A NEW", "A STUDY" and "I AM".

    A stray last letter ("REAC T: S YNERGIZING") is rejoined only when the joined word also appears
    elsewhere in the text or in `context` (e.g. the title "ReAct: ..."), since "PLAN B", "ROUGE L",
    "QK T" and "BETWEEN W" are real separate words: nothing else marks those splits. The same check
    applies when a single capital is followed by a short function word ("W AND" stays, "F OR" -> "FOR").
    """
    text = text or ""
    # Not words that pypdf glued to a maths symbol ("betweenW", "forB"): they would vouch for "BETWEEN W".
    known = {word.lower() for word in _WORDS.findall(f"{text} {context}") if not _GLUED_SYMBOL.fullmatch(word)}

    def rejoin_last(match: re.Match) -> str:
        head, letter = match.groups()
        return head + letter if (head + letter).lower() in known else match.group(0)

    def replace(match: re.Match) -> str:
        head, tail = match.groups()
        if tail in _FUNCTION_WORDS:
            return head + tail if (head + tail).lower() in known else match.group(0)
        if head in "AI":
            pair = tail[:2]
            if pair[0] in _VOWELS or pair[1] in _VOWELS or pair in _ONSETS:
                return match.group(0)
        return head + tail

    # Stray last letters first, so "AC T TRAJECTORY" becomes "ACT TRAJECTORY", not "AC TTRAJECTORY".
    return _SMALL_CAPS_SPLIT.sub(replace, _STRAY_LAST_LETTER.sub(rejoin_last, text))


_MARKDOWN_LABEL = re.compile(r"([\\`*_~#|<>$:])")


def escape_markdown(text: str) -> str:
    """Plain text for a Streamlit Markdown label: no formatting, maths, links or colour directives."""
    text = " ".join((text or "").split()).replace("[", "(").replace("]", ")")
    return _MARKDOWN_LABEL.sub(r"\\\1", text)


def source_button_label(citation: dict, snippet: str) -> str:
    """A source card's label: number, title, page, then a snippet (laid out by app/styles.css).

    The parts are a grey span (number), bold (title), an optional grey span (page) and a final
    grey span (snippet), so the stylesheet can place each one without per-card rules.
    """
    page = f" :gray[p. {citation['page']}]" if citation.get("page") else ""
    return (
        f":gray[{shown_number(citation)}] **{escape_markdown(citation.get('title', ''))}**{page}  \n"
        f":gray[{escape_markdown(snippet)}]"
    )


def doc_list_html(items: list[tuple[str, str, str | None]]) -> str:
    """One-line entries of (short name, full title, URL): the full title on hover, a ↗ if there's a URL."""
    rows = []
    for name, title, url in items:
        label = f'<span class="rp-doc-t">{html.escape(name)}</span>'
        if url:
            rows.append(
                f'<li><a href="{html.escape(url)}" title="{html.escape(title)}" target="_blank" '
                f'rel="noopener noreferrer">{label}<span class="rp-doc-x" aria-hidden="true">↗</span></a></li>'
            )
        else:
            rows.append(f'<li title="{html.escape(title)}">{label}</li>')
    return f'<ul class="rp-docs">{"".join(rows)}</ul>'
