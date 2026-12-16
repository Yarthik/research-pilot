import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from render import short_title, streamlit_markdown  # noqa: E402


def test_latex_delimiters_become_streamlit_math():
    text = r"B \( \in \mathbb{R}^{d\times r} \) and \[ W = W_0 + BA \] end"
    assert streamlit_markdown(text) == r"B $\in \mathbb{R}^{d\times r}$ and $$W = W_0 + BA$$ end"


def test_multiline_display_math():
    assert streamlit_markdown("\\[\nh = W_0 x\n\\]") == "$$h = W_0 x$$"


def test_currency_is_escaped_so_it_is_not_read_as_maths():
    text = "Her salary is $36,500 and lunch costs $5."
    assert streamlit_markdown(text) == r"Her salary is \$36,500 and lunch costs \$5."


def test_dollar_maths_starting_with_a_digit_is_not_mistaken_for_currency():
    text = r"about $10^4$ times fewer, rank $2$, and $10{,}000\times$"
    assert streamlit_markdown(text) == text


def test_maths_starting_with_a_digit_is_maths_by_pandocs_rule():
    # Seen live: "$2dr$" rendered as raw text because "$2" was escaped as money.
    for text in ("LoRA trains only $2dr$, not $d^2$", "$2dr$,", "$d^2$", "($2dr$)", "$2dr$."):
        assert streamlit_markdown(text) == text


def test_dollars_that_cannot_open_or_close_maths_are_currency():
    assert streamlit_markdown("costs $5 and $10") == r"costs \$5 and \$10"
    assert streamlit_markdown("from $5 to $10.") == r"from \$5 to \$10."
    # The closing "$" is the next one, and it follows a space, so "$5 ... $" is not maths.
    assert streamlit_markdown("costs $5 and $d^2$") == r"costs \$5 and $d^2$"
    # A closing "$" followed by a digit doesn't close, so neither "$" is maths.
    assert streamlit_markdown("$x$5") == r"\$x\$5"
    # An opening "$" followed by a space doesn't open.
    assert streamlit_markdown("$ x$ and $ y") == r"\$ x\$ and \$ y"
    assert streamlit_markdown("a lone $") == r"a lone \$"


def test_maths_does_not_span_a_blank_line_but_may_wrap_a_line():
    assert streamlit_markdown("$5 now\n\nand 6$") == "\\$5 now\n\nand 6\\$"
    assert streamlit_markdown("$a +\nb$") == "$a +\nb$"


def test_display_maths_and_escapes_are_kept():
    assert streamlit_markdown("$$W = W_0 + BA$$ costs $5") == r"$$W = W_0 + BA$$ costs \$5"
    assert streamlit_markdown("$$5") == r"\$\$5"  # unmatched "$$" is literal
    assert streamlit_markdown(r"$\$5 + x$ and \$5") == r"$\$5 + x$ and \$5"


def test_code_is_left_verbatim():
    text = "Run `echo $HOME $5` then:\n```bash\nexport PRICE=$5\n```\nwhich costs $5"
    expected = "Run `echo $HOME $5` then:\n```bash\nexport PRICE=$5\n```\nwhich costs \\$5"
    assert streamlit_markdown(text) == expected


def test_short_title_cuts_on_a_word_boundary():
    title = "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
    assert short_title(title, 60) == "Chain-of-Thought Prompting Elicits Reasoning in Large…"
    assert short_title("Attention Is All You Need") == "Attention Is All You Need"
    assert short_title("a" * 100, 10) == "a" * 10 + "…"  # no spaces: hard cut
    assert short_title("") == "" and short_title(None) == ""


def test_existing_dollar_maths_and_plain_text_are_untouched():
    text = r"rank $r$ is small, already \$5"
    assert streamlit_markdown(text) == text
    assert streamlit_markdown("") == "" and streamlit_markdown(None) == ""


def test_plural_and_model_label():
    from render import model_label, plural

    assert plural(1, "search round") == "1 search round" and plural(2, "search round") == "2 search rounds"
    assert plural(0, "passage") == "0 passages" and plural(3, "search", "searches") == "3 searches"
    assert model_label("groq", "openai/gpt-oss-120b") == "gpt-oss-120b via Groq"
    assert model_label("anthropic", "claude-haiku-4-5") == "claude-haiku-4-5 via Anthropic"
    assert model_label("custom", "m") == "m via custom"


def test_agent_steps_are_described_in_plain_english():
    from render import describe_step

    plan = describe_step({"step": "plan", "queries": ["LoRA rank"], "seconds": 0.7})
    assert plan == "Planned 1 search: LoRA rank (0.7 s)"
    assert describe_step({"step": "plan", "queries": ["a", "b"], "needs_web": True, "seconds": 1}).startswith(
        "Planned 2 searches and a web search: a; b"
    )
    assert "Couldn't plan" in describe_step({"step": "plan", "queries": ["q"], "error": "boom", "seconds": 1})
    found = describe_step({"step": "retrieve", "round": 2, "new_chunks": 1, "evidence": 6, "seconds": 0.1})
    assert found == "Search round 2: found 1 new passage; 6 in use (0.1 s)"
    retry = describe_step({"step": "grade", "sufficient": False, "missing": "the actions", "new_queries": ["x"]})
    assert retry.startswith("Missing: the actions → searching again: x")
    assert describe_step({"step": "grade", "sufficient": True, "seconds": 1}).startswith("Checked the passages")
    assert describe_step({"step": "grade", "sufficient": None, "skipped": True}).startswith("Last search round")
    assert "Couldn't check" in describe_step({"step": "grade", "sufficient": True, "error": "boom", "seconds": 1})
    answered = describe_step({"step": "generate", "sources": 8, "cited": [], "seconds": 1})
    assert answered == "Wrote the answer from 8 passages, citing none (1 s)"
    steps = [plan, found, retry, answered]
    assert not any("(s)" in s or "(es)" in s or "chunk" in s for s in steps)


def test_rate_limit_notice_is_friendly_and_points_to_the_repo():
    from render import GITHUB_URL, rate_limit_notice

    daily = rate_limit_notice(daily=True)
    assert "today's free-tier limit" in daily and "try again later" in daily and GITHUB_URL in daily
    busy = rate_limit_notice(daily=False)
    assert "try again in a minute" in busy and "today" not in busy
    too_large = rate_limit_notice(daily=False, too_large=True)
    assert "shorter" in too_large and "try again in a minute" not in too_large and "today" not in too_large
    assert rate_limit_notice(daily=True, too_large=True) == too_large  # waiting won't help either way
    for text in (daily, busy, too_large):
        assert "429" not in text and "413" not in text and "Error" not in text


# --------------------------------------------------------------------------- citation chips
CITES = [
    {"n": 1, "title": "LoRA", "source": "https://arxiv.org/pdf/2106.09685", "page": 4},
    {"n": 2, "title": 'Notes "draft"', "source": "notes.txt", "page": None},
]


def _visible_and_copy_text(html_text: str) -> tuple[str, str]:
    """What a reader sees (hidden copy-only spans removed) and what copying gives (all text)."""
    import re

    visible = re.sub(r'<span class="rp-cite-copy">.*?</span>', "", html_text)
    strip = lambda s: re.sub(r"<[^>]+>", "", s)  # noqa: E731
    return strip(visible), strip(html_text).replace("&lt;", "<")


def test_citations_become_chips_that_link_to_their_source_cards():
    from render import cite_chips

    out = cite_chips("Frozen weights [1][2], see [1, 2].", {1, 2}, "m3", {1: "LoRA"})
    assert out.count('class="rp-cite"') == 4
    assert 'href="#m3-1"' in out and 'href="#m3-2"' in out and 'title="Source 1: LoRA"' in out
    visible, copied = _visible_and_copy_text(out)
    assert visible == "Frozen weights 12, see 12."  # chips only, glued to the word before them
    assert copied == "Frozen weights [1][2], see [1, 2]."  # copying keeps the plain-text form


def _chip_groups(html_text: str) -> list[list[str]]:
    """For each .rp-cites wrapper, the chip numbers inside it, in order."""
    import re

    tokens = re.compile(r'<span class="rp-cites">|<span[^>]*>|</span>|<a class="rp-cite"[^>]*>([^<]*)</a>')
    groups, depth, current = [], 0, []
    for token in tokens.finditer(html_text):
        text = token.group(0)
        if text == '<span class="rp-cites">':
            assert depth == 0, "wrappers must not nest"
            depth, current = 1, []
        elif text.startswith("<span"):
            depth += 1 if depth else 0
        elif text == "</span>":
            if depth == 1:
                groups.append(current)
            depth = max(depth - 1, 0)
        elif token.group(1) is not None:
            assert depth >= 1, f"chip {token.group(1)} outside a .rp-cites wrapper"
            current.append(token.group(1))
    return groups


def test_a_run_of_chip_groups_shares_one_nowrap_wrapper_glued_to_the_word_before():
    from pathlib import Path

    from render import NBSP, cite_chips

    # The phone answer's ending: two adjacent groups used to split, [1] ending a line and [2] on the next.
    out = cite_chips("and outputs the answer. [1][2]", {1, 2}, "m1")
    assert _chip_groups(out) == [["1", "2"]]  # one wrapper holds both groups
    assert out.startswith("and outputs the answer." + NBSP + '<span class="rp-cites">')  # glued to "answer."
    assert _visible_and_copy_text(out)[1] == "and outputs the answer. [1][2]"  # copy text: "[1][2]"
    # A space between groups stays inside the run; a comma or a word ends it.
    assert _chip_groups(cite_chips("x [1] [2] y", {1, 2}, "m")) == [["1", "2"]]
    assert _chip_groups(cite_chips("x [1], [2] and [1]", {1, 2}, "m")) == [["1"], ["2"], ["1"]]
    assert _visible_and_copy_text(cite_chips("x [1] [2] y", {1, 2}, "m"))[1] == "x [1] [2] y"
    # Each group keeps its own hidden brackets and separators: copying gives the text as written.
    out = cite_chips("see [1, 2] and [3-4]", {1, 2, 3}, "m")
    assert _chip_groups(out) == [["1", "2"], ["3-4"]]
    assert _visible_and_copy_text(out)[1] == "see [1, 2] and [3-4]"
    # Not glued at the start of a line, and a group that cites no source is left as written.
    assert cite_chips("line\n[1] after", {1}, "m").startswith('line\n<span class="rp-cites">')
    assert cite_chips("unknown [7]", {1}, "m") == "unknown [7]"
    # The wrapper is what keeps a run on one line.
    css = (Path(__file__).resolve().parent.parent / "app" / "styles.css").read_text(encoding="utf-8")
    assert ".rp-cites { white-space: nowrap; }" in css


def test_ranges_invalid_numbers_and_links_are_handled():
    from render import cite_chips

    out = cite_chips("Range [1-3], unknown [7], mixed [2, 9], a link [1](https://x.org).", {1, 2}, "p")
    assert '<a class="rp-cite" href="#p-1" title="Source 1">1-3</a>' in out  # a range links to its first source
    assert "unknown [7]" in out  # not a source: left as written
    assert 'href="#p-2"' in out and ">9</a>" not in out and "</span>9<span" in out  # 9 stays plain text
    assert "[1](https://x.org)" in out  # a Markdown link is not a citation
    assert _visible_and_copy_text(out)[1] == "Range [1-3], unknown [7], mixed [2, 9], a link [1](https://x.org)."


def test_answer_html_keeps_maths_and_code_and_neutralises_html():
    from render import answer_html

    out = answer_html(
        "Use $W[1]$ and `x[1]` here [1]. <script>alert(1)</script> <img src=x onerror=y> a < b", CITES, "m0"
    )
    assert "$W[1]$" in out and "`x[1]`" in out  # untouched: not chips inside maths or code
    assert out.count('class="rp-cite"') == 1
    assert "<script" not in out and "<img" not in out and "&lt;script>" in out and "&lt;img" in out
    assert "a < b" in out  # a comparison isn't a tag
    assert 'title="Source 2: Notes &quot;draft&quot;"' not in out  # source 2 isn't cited here
    assert "Notes &quot;draft&quot;" in answer_html("See [2].", CITES, "m0")  # titles are escaped in attributes


# --------------------------------------------------------------------------- snippets, URLs, cards
def test_snippet_starts_at_the_sentence_that_best_matches_the_answer():
    from render import best_snippet, citing_sentences

    passage = " ".join(["Background sentence number one about many unrelated things."] * 6) + (
        " LoRA freezes the pretrained weights and trains rank decomposition matrices. "
        + " ".join(["A closing remark about evaluation and other topics entirely."] * 6)
    )
    answer = "It freezes the weights [1]. RAG retrieves passages [2]."
    context = citing_sentences(answer, 1)
    assert context == "It freezes the weights [1]."
    snippet = best_snippet(passage, context)
    assert snippet.startswith("…LoRA freezes the pretrained weights") and snippet.endswith("…")
    assert len(snippet) <= 252
    assert " " in snippet and not snippet[1:-1].endswith(" ")  # cut on a word boundary


def test_snippet_falls_back_to_the_start_and_keeps_short_passages_whole():
    from render import best_snippet, citing_sentences

    passage = "First sentence here. " + "Filler words go on and on. " * 20
    snippet = best_snippet(passage, "Something about quantum chromodynamics.")
    assert snippet.startswith("First sentence here.") and snippet.endswith("…") and len(snippet) <= 251
    assert best_snippet("  Short\npassage.  ", "anything") == "Short passage."
    # A sentence near the end still gets a full window that contains it.
    tail = best_snippet("Filler words go on and on. " * 20 + "Zebras migrate.", "zebras")
    assert tail.startswith("…") and tail.endswith("Zebras migrate.") and len(tail) >= 200
    assert citing_sentences("No citations here.", 1) == "No citations here."


def test_long_urls_are_shortened_in_passages():
    from render import short_url, shorten_urls

    url = "https://www.example.com/a/very/long/path/that/goes/on/and/on/forever.html"
    assert short_url(url) == "example.com/a/very/long/path/that/goes/…" and len(short_url(url)) == 40
    assert short_url("https://arxiv.org/abs/2106.09685/") == "arxiv.org/abs/2106.09685"
    assert shorten_urls(f"See {url}, then stop.") == "See example.com/a/very/long/path/that/goes/…, then stop."
    linked = shorten_urls(f"Code: {url}.", markdown=True)
    assert linked == f"Code: [example.com/a/very/long/path/that/goes/…]({url})."
    assert shorten_urls("see https://x.org/my_file_name.") == "see x.org/my_file_name."
    assert (
        shorten_urls("see https://x.org/my_file_name", markdown=True)
        == r"see [x.org/my\_file\_name](https://x.org/my_file_name)"
    )
    assert shorten_urls("") == "" and shorten_urls(None) == ""


def test_pdf_links_open_arxiv_papers_at_the_cited_page():
    from render import pdf_page_url

    assert pdf_page_url("https://arxiv.org/pdf/2106.09685", 4) == "https://arxiv.org/pdf/2106.09685#page=4"
    assert pdf_page_url("https://arxiv.org/abs/2005.11401v4", 2) == "https://arxiv.org/pdf/2005.11401v4#page=2"
    assert pdf_page_url("https://arxiv.org/pdf/2106.09685.pdf", 1) == "https://arxiv.org/pdf/2106.09685#page=1"
    assert pdf_page_url("https://arxiv.org/pdf/2106.09685", None) is None
    assert pdf_page_url("https://example.com/paper.pdf", 3) is None
    assert pdf_page_url("notes.pdf", 3) is None


# --------------------------------------------------------------------------- ui-v3 text pieces
def test_steps_summary_and_questions_left_read_naturally():
    from render import NBSP, questions_left, steps_summary

    summary = steps_summary({"round": 1, "evidence_count": 5, "seconds": 4.4})
    assert summary.replace(NBSP, " ") == "Searched 1 round · 5 passages · 4.4 s"
    assert summary.split(" · ")[0] == f"Searched{NBSP}1{NBSP}round"  # a narrow screen wraps only between parts
    assert steps_summary({"round": 2, "evidence_count": 1, "seconds": 9}).replace(NBSP, " ") == (
        "Searched 2 rounds · 1 passage · 9 s"
    )
    assert [questions_left(n) for n in (4, 1, 0, -1)] == [
        "4 questions left",
        "1 question left",
        "No questions left",
        "No questions left",
    ]


def test_how_it_works_explains_the_loop_and_the_selected_method():
    from render import how_it_works

    labels = {"hybrid": "Hybrid (recommended)", "bm25": "Keyword (BM25)"}
    help_text = {"hybrid": "both", "bm25": "words"}
    text = how_it_works(labels, help_text, "bm25", 2)
    assert "**Plan**" in text and "up to 2 rounds" in text and "- **Keyword (BM25)**: words" in text
    assert "Currently selected: **Keyword (BM25)**" in text and "#evaluation" in text
    assert "Retrying is switched off" in how_it_works(labels, help_text, "hybrid", 1)


def test_small_caps_splits_are_rejoined_only_where_safe():
    from render import fix_small_caps

    text = "4.2 A PPLYING LORA TO TRANSFORMER, 1 I NTRODUCTION, 2 R ELATED WORK, E XPERIMENTS"
    assert fix_small_caps(text) == "4.2 APPLYING LORA TO TRANSFORMER, 1 INTRODUCTION, 2 RELATED WORK, EXPERIMENTS"
    for kept in ("A NEW METHOD", "A STUDY OF", "I AM HERE", "A PROMPT", "See Table A here", "W_0 + B A x"):
        assert fix_small_caps(kept) == kept
    assert fix_small_caps("") == "" and fix_small_caps(None) == ""


def test_source_card_labels_are_escaped_markdown():
    from render import escape_markdown, source_button_label

    assert escape_markdown("Use *bold* [12] $5 :red[x] a_b <b>") == r"Use \*bold\* (12) \$5 \:red(x) a\_b \<b\>"
    label = source_button_label({"n": 2, "title": "LoRA: Low_Rank", "page": 4}, "The *matrix* [3] costs $5.")
    assert label == r":gray[2] **LoRA\: Low\_Rank** :gray[p. 4]  " + "\n" + r":gray[The \*matrix\* (3) costs \$5.]"
    no_page = source_button_label({"n": 1, "title": "notes", "page": None}, "Text.")
    assert no_page == ":gray[1] **notes**  \n:gray[Text.]"


def test_document_lists_show_short_names_with_full_escaped_titles():
    from render import doc_list_html

    out = doc_list_html([("A <b>", 'A <b>"bold"</b> title', "https://arxiv.org/pdf/1"), ("notes", "notes", None)])
    assert out.startswith('<ul class="rp-docs">') and out.count("<li") == 2
    assert 'href="https://arxiv.org/pdf/1" title="A &lt;b&gt;&quot;bold&quot;&lt;/b&gt; title"' in out
    assert '<span class="rp-doc-t">A &lt;b&gt;</span>' in out
    assert 'rel="noopener noreferrer"' in out and '<span class="rp-doc-x" aria-hidden="true">↗</span>' in out
    assert '<li title="notes"><span class="rp-doc-t">notes</span></li>' in out
    assert "<b>" not in out and "\n" not in out  # one line: an HTML block in Markdown must not be split


def test_short_names_use_the_part_before_a_colon_or_a_word_boundary():
    from render import SHORT_NAME_CHARS, short_name

    assert short_name("LoRA: Low-Rank Adaptation of Large Language Models") == "LoRA"
    assert short_name("ReAct: Synergizing Reasoning and Acting in Language Models") == "ReAct"
    assert short_name("Attention Is All You Need") == "Attention Is All You Need"
    assert short_name("Chain-of-Thought Prompting Elicits Reasoning in Large Language Models") == (
        "Chain-of-Thought Prompting…"
    )
    assert short_name("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks") == (
        "Retrieval-Augmented Generation…"
    )
    long_head = "A heading far too long to be a short name: the rest"
    assert short_name(long_head).endswith("…") and len(short_name(long_head)) <= SHORT_NAME_CHARS + 1
    assert short_name(": leading colon") == ": leading colon" and short_name("") == ""


def test_the_live_status_says_what_the_agent_does_next():
    from render import next_activity

    assert next_activity({"step": "plan"}) == "Searching the documents…"
    assert next_activity({"step": "retrieve"}) == "Checking the passages…"
    assert next_activity({"step": "grade", "new_queries": ["x"]}) == "Searching again…"
    assert next_activity({"step": "grade", "sufficient": True}) == "Writing the answer…"
    assert next_activity({"step": "grade", "skipped": True}) == "Writing the answer…"
    assert next_activity({"step": "generate"}) is None


def test_a_url_glued_to_the_previous_word_gets_a_space():
    from render import shorten_urls

    assert shorten_urls("GPT-2 athttps://github.com/microsoft/LoRA.") == "GPT-2 at github.com/microsoft/LoRA."
    linked = shorten_urls("athttps://x.org/a", markdown=True)
    assert linked == "at [x.org/a](https://x.org/a)"
    assert shorten_urls("(https://x.org)") == "(x.org)"  # punctuation before a URL is left alone


def test_small_caps_stray_last_letter_is_rejoined_only_for_a_word_seen_elsewhere():
    from render import fix_small_caps

    title = "ReAct: Synergizing Reasoning and Acting in Language Models"
    heading = "Published as a conference paper at ICLR 2023 REAC T: S YNERGIZING REASONING AND A CTING"
    assert fix_small_caps(heading, title) == (
        "Published as a conference paper at ICLR 2023 REACT: SYNERGIZING REASONING AND ACTING"
    )
    # rejoined from the passage's own words too ("Act is able to ..."), before "T TRAJECTORY" could be glued
    assert fix_small_caps("D.2.2 AC T TRAJECTORY Act is able to") == "D.2.2 ACT TRAJECTORY Act is able to"
    # real separate words stay apart: nothing else in the text spells them joined
    for kept in ("softmax(QK T √dk )V", "BLEU NIST METEOR ROUGE L CIDEr", "PLAN B", "APPENDIX B.1 DETAILS"):
        assert fix_small_caps(kept) == kept
    assert fix_small_caps("FEVER T RAJECTORIES") == "FEVER TRAJECTORIES"  # the T belongs to the next word
    assert fix_small_caps("H.3 C ORRELATION BETWEEN W AND ∆W") == "H.3 CORRELATION BETWEEN W AND ∆W"
    # pypdf glues maths letters to words ("betweenW"): that is no evidence for "BETWEENW"
    assert fix_small_caps("BETWEEN W AND ∆W. The correlation betweenW and ∆W") == (
        "BETWEEN W AND ∆W. The correlation betweenW and ∆W"
    )
    assert fix_small_caps("METHODS F OR LARGE MODELS, for example") == "METHODS FOR LARGE MODELS, for example"
    assert fix_small_caps("REAC T: S YNERGIZING") == "REAC T: SYNERGIZING"  # no evidence: left as it is


def test_steps_for_follow_ups_vague_questions_and_out_of_scope():
    from render import describe_step, next_activity, steps_summary

    assert describe_step({"step": "condense", "rewritten": True, "question": "What is LoRA about?", "seconds": 1}) == (
        "Read with the earlier messages as: What is LoRA about? (1 s)"
    )
    assert describe_step({"step": "condense", "rewritten": False, "seconds": 1}).startswith("Checked the earlier")
    assert describe_step({"step": "condense", "files": ["Alex Morgan: CV"], "seconds": 0}).startswith(
        "Your question is about your file Alex Morgan, so it searches only that file"
    )
    assert "your files a and b" in describe_step({"step": "condense", "files": ["a", "b"]})
    assert "Couldn't use the earlier messages" in describe_step({"step": "condense", "error": "boom", "seconds": 1})
    assert "doesn't say which document" in describe_step({"step": "clarify", "kind": "ambiguous"})
    assert "documents as a whole" in describe_step({"step": "clarify", "kind": "library"})
    out = {"step": "grade", "sufficient": False, "verdict": "out_of_scope", "new_queries": [], "seconds": 1}
    expected = "Checked the passages: the documents don't cover this, so it doesn't search again (1 s)"
    assert describe_step(out) == expected
    assert next_activity(out) == "Writing the answer…"
    assert next_activity({"step": "condense"}) == "Planning the searches…"
    assert next_activity({"step": "clarify"}) is None
    assert steps_summary({"clarification": True, "round": 0, "seconds": 0.01}) == "No search needed"


def test_indexing_is_its_own_step_and_not_part_of_the_answer_time():
    from render import NBSP, describe_step, indexing_activity, steps_summary

    result = {"round": 2, "evidence_count": 7, "seconds": 7.94, "indexing": {"seconds": 31.2, "files": 1}}
    assert steps_summary(result).replace(NBSP, " ") == "Indexed your file in 31.2 s · searched 2 rounds · 7.9 s"
    two = steps_summary(dict(result, indexing={"seconds": 40, "files": 2}))
    assert two.replace(NBSP, " ").startswith("Indexed your files in 40 s")
    doc = {"source": "report.pdf", "title": "Annual report: 2025", "pages": 50}
    assert indexing_activity(doc) == "Indexing your file: 50 pages…"
    assert indexing_activity(doc, 2, 2) == "Indexing Annual report (2 of 2): 50 pages…"
    assert indexing_activity({"source": "notes.txt", "title": "notes", "pages": 1}) == "Indexing your file…"
    step = {"step": "index", "title": "Annual report: 2025", "pages": 50, "seconds": 31.04}
    assert describe_step(step) == "Indexed your file Annual report: 50 pages (31 s)"


def test_instant_steps_show_no_time_and_dropped_passages_are_reported():
    from render import describe_step

    assert describe_step({"step": "plan", "queries": ["q"], "seconds": 0.04}) == "Planned 1 search: q"
    assert describe_step({"step": "plan", "queries": ["q"], "seconds": 0.05}) == "Planned 1 search: q (0.1 s)"
    found = {"step": "retrieve", "round": 1, "new_chunks": 2, "unreadable": 3, "evidence": 2, "seconds": 0}
    assert describe_step(found) == "Search round 1: found 2 new passages, skipped 3 unreadable passages; 2 in use"
    cut = {"step": "generate", "sources": 5, "cited": [1], "unsupported": [{"n": 4, "sentence": "x"}], "seconds": 2}
    assert (
        describe_step(cut)
        == "Wrote the answer from 5 passages, citing 1; removed 1 citation the passages don't support (2 s)"
    )
    assert "can't be read" in describe_step({"step": "generate", "unreadable": True, "sources": 0, "seconds": 0})
    assert "instead of guessing" in describe_step({"step": "generate", "abstained_unsupported": True, "seconds": 1})


def test_a_file_that_isnt_english_gets_a_notice():
    from render import NOT_ENGLISH, language_note

    german = {"title": "Zebras", "english": False}
    report = {"title": "Annual report: 2025", "english": True}
    assert NOT_ENGLISH == "ResearchPilot is tuned for English; answers about this document may be less reliable."
    assert language_note([german]) == NOT_ENGLISH
    assert language_note([report]) is None and language_note([{"title": "old upload"}]) is None
    assert language_note([report, german]) == (
        "Zebras: ResearchPilot is tuned for English; answers about it may be less reliable."
    )


def test_file_chips_and_notices_say_how_much_of_a_long_file_was_indexed():
    from render import file_chip_label, kept_note

    # The chip is Markdown: the name (italics, shortened by the stylesheet if need be) and the amount (kept whole).
    pages = {"title": "Annual report: 2025", "kept": {"unit": "pages", "kept": 50, "total": 160}}
    assert file_chip_label(pages) == "*Annual report* :gray[· 50 of 160 pages]"
    assert kept_note(pages) == "Indexed the first 50 of 160 pages of Annual report."
    chars = {"title": "notes", "kept": {"unit": "characters", "kept": 400_000, "total": 612_345}}
    assert file_chip_label(chars) == "*notes* :gray[· first 400k characters]"
    assert kept_note(chars) == "Indexed the first 400,000 of 612,345 characters of notes."
    whole = {"title": "A very long file name that goes on and on.pdf", "kept": None}
    assert file_chip_label(whole) == "A very long file name that…" and kept_note(whole) is None
    # A name already ending in "…" gets no full stop after it.
    long = {"title": "Urban Beekeeping Field Notes 2026", "kept": {"unit": "pages", "kept": 50, "total": 60}}
    assert kept_note(long) == "Indexed the first 50 of 60 pages of Urban Beekeeping Field Notes…"
    assert file_chip_label(long) == "*Urban Beekeeping Field Notes…* :gray[· 50 of 60 pages]"
    # Markdown in a file name stays literal.
    odd = {"title": "draft_v2 *final*", "kept": {"unit": "pages", "kept": 50, "total": 99}}
    assert file_chip_label(odd) == r"*draft\_v2 \*final\** :gray[· 50 of 99 pages]"


def test_sidebar_notes_wrap_only_between_their_parts():
    from render import NB_HYPHEN, NBSP, PRIVATE_FILES_NOTE, SHARED_LIBRARY_NOTE, keep_together

    shared = f"Shared{NBSP}with{NBSP}every{NBSP}visitor{NBSP}· read{NB_HYPHEN}only"
    private = f"Private{NBSP}to{NBSP}this{NBSP}tab{NBSP}· removed{NBSP}after{NBSP}an{NBSP}hour{NBSP}idle"
    assert (shared, private) == (SHARED_LIBRARY_NOTE, PRIVATE_FILES_NOTE)
    for note in (SHARED_LIBRARY_NOTE, PRIVATE_FILES_NOTE):
        assert note.count(" ") == 1 and "-" not in note  # the one break opportunity is after the "·"
    assert keep_together("one part") == f"one{NBSP}part"


def test_library_line_names_the_papers_and_stays_short():
    from render import NB_HYPHEN
    from render import library_line as unbroken

    def library_line(*args, **kwargs):  # compared with plain hyphens; inside names they don't break
        line = unbroken(*args, **kwargs)
        return line if line is None else line.replace(NB_HYPHEN, "-")

    assert unbroken(["Chain-of-Thought", "LoRA"]) == f"In the library: Chain{NB_HYPHEN}of{NB_HYPHEN}Thought and LoRA"

    titles = [
        "Attention Is All You Need",
        "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "LoRA: Low-Rank Adaptation of Large Language Models",
        "ReAct: Synergizing Reasoning and Acting in Language Models",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    ]
    # The sample papers, by their labels in data/sample_sources.txt: all five, as written.
    labels = ["Attention Is All You Need", "Chain-of-Thought", "LoRA", "ReAct", "RAG"]
    assert library_line(labels) == "In the library: Attention Is All You Need, Chain-of-Thought, LoRA, ReAct and RAG"
    # Other libraries, by title: short names cut to whole words, never with a "…".
    assert library_line(titles[2:4]) == "In the library: LoRA and ReAct"
    assert library_line(titles, limit=200) == (
        "In the library: Attention Is All You Need, Chain-of-Thought Prompting, LoRA, ReAct and "
        "Retrieval-Augmented Generation"
    )
    # Too long for two lines on a phone: the first few and a count.
    assert library_line(titles) == (
        "In the library: Attention Is All You Need, Chain-of-Thought Prompting, LoRA, ReAct and 1 more paper"
    )
    many = library_line([f"Quarterly report number {i}" for i in range(12)], noun="documents")
    assert many == "In the library: Quarterly report number 0, Quarterly report number 1 and 10 more documents"
    assert library_line([*titles[2:4], "A third paper"], limit=44) == "In the library: LoRA, ReAct and 1 more paper"
    assert library_line([]) is None and library_line(["  "]) is None
    assert library_line(["x" * 300]) == "In the library: " + "x" * 30  # one name always shows, however long
    for line in (library_line(titles), library_line(titles, limit=200), library_line(["x" * 300]), many):
        assert "…" not in line


def test_declined_hint_is_a_next_step_that_fits_the_deployment():
    from render import declined_hint

    assert declined_hint(False, uploads=True, can_edit=False) == (
        "Try a question about the papers in the library, or attach your own file."
    )
    assert declined_hint(False, uploads=False, can_edit=False) == "Try a question about the papers in the library."
    assert declined_hint(False, uploads=False, can_edit=True, noun="documents") == (
        "Try a question about the documents in the library, or add your own in the sidebar."
    )
    partial = declined_hint(True, uploads=True, can_edit=False)
    assert partial.startswith("The documents answer only part of this question.") and "attach a file" in partial
    assert declined_hint(True, uploads=False, can_edit=False) == "The documents answer only part of this question."


def test_a_passage_that_starts_mid_sentence_begins_with_an_ellipsis():
    from render import mark_mid_sentence

    text = "models with a differentiable access mechanism. We explore a recipe."
    assert mark_mid_sentence(text) == "…" + text  # nothing is cut
    assert mark_mid_sentence(", and then the rest.") == "…, and then the rest."
    assert mark_mid_sentence("  often introduce latency.") == "…often introduce latency."
    for whole in ("We explore a recipe.", "LoRA freezes the weights.", "2019 was the year.", "", "# Heading"):
        assert mark_mid_sentence(whole) == whole


# --------------------------------------------------------------------------- display renumbering (H1)
def _cites(*numbers: int) -> list[dict]:
    return [{"n": n, "title": f"T{n}", "text": f"passage {n}"} for n in numbers]


def _shown(citations: list[dict]) -> list[tuple[int, int]]:
    return [(c["n"], c["display_n"]) for c in citations]


def test_renumbering_follows_first_appearance():
    from render import renumber_citations

    text, cites = renumber_citations("Low rank [4]. RAG retrieves [1]. Baselines fail [2].", _cites(1, 2, 4))
    assert text == "Low rank [1]. RAG retrieves [2]. Baselines fail [3]."
    assert _shown(cites) == [(4, 1), (1, 2), (2, 3)]  # sorted by display number; n is kept


def test_renumbering_repeats_lists_and_ranges():
    from render import renumber_citations

    text, cites = renumber_citations("A [3]. B [1, 3]. C [3]. D [1][2].", _cites(1, 2, 3))
    assert text == "A [1]. B [1, 2]. C [1]. D [2][3]."
    assert _shown(cites) == [(3, 1), (1, 2), (2, 3)]
    text, _ = renumber_citations("A [5]. B [2-4]. C [1–3].", _cites(1, 2, 3, 4, 5))
    assert text == "A [1]. B [2-4]. C [2, 3, 5]."  # 2-4 stays 2-4; 1-3 -> 5, 2, 3, written in order
    text, _ = renumber_citations("A [6]. B [1-5].", _cites(1, 2, 3, 4, 5, 6))
    assert text == "A [1]. B [2-6]."  # a run of three or more is a range
    text, _ = renumber_citations("A [2]. B [1-2].", _cites(1, 2))
    assert text == "A [1]. B [1, 2]."  # a run of two is a list


def test_renumbering_leaves_code_and_maths_alone():
    from render import renumber_citations

    answer = (
        "See [2]. Code `x[1]` and\n```\ny = a[1]\n```\nmaths $W_{[1]}$, \\(v[1]\\), \\[M[1]\\], $$B[1]$$. "
        "Costs \\$5 and [1]."
    )
    text, cites = renumber_citations(answer, _cites(1, 2))
    assert text == answer.replace("See [2]", "See [1]").replace("and [1].", "and [2].")
    assert _shown(cites) == [(2, 1), (1, 2)]


def test_renumbering_keeps_an_answer_that_is_already_in_order():
    from render import renumber_citations

    answer = "First [1]. Then [1,2] and [2 - 3]. Also [1]."
    text, cites = renumber_citations(answer, _cites(1, 2, 3))
    assert text == answer  # the model's own spacing and ranges are kept
    assert _shown(cites) == [(1, 1), (2, 2), (3, 3)]


def test_renumbering_puts_sources_only_in_cited_sources_last():
    from render import renumber_citations

    text, cites = renumber_citations("Only one marker [3].", _cites(1, 3, 5))
    assert text == "Only one marker [1]."
    assert _shown(cites) == [(3, 1), (1, 2), (5, 3)]  # never marked inline: after, in their own order
    text, cites = renumber_citations("No markers at all.", _cites(2, 4))
    assert text == "No markers at all." and _shown(cites) == [(2, 1), (4, 2)]


def test_renumbering_leaves_numbers_that_are_not_sources_and_links():
    from render import renumber_citations

    text, _ = renumber_citations("A [2]. B [2, 9]. See [1](https://x.org) and [1].", _cites(1, 2))
    assert text == "A [1]. B [1, 9]. See [1](https://x.org) and [2]."  # [9] isn't a source; a link isn't a marker
    assert renumber_citations("Absurd [1-9999] and [2].", _cites(2))[0] == "Absurd [1-9999] and [1]."


def test_renumbered_answer_chips_and_cards_use_the_display_numbers():
    from render import answer_html, renumber_citations, source_button_label

    text, cites = renumber_citations("Low rank [4]. RAG [1].", _cites(1, 4))
    out = answer_html(text, cites, "m1")
    assert out.index('href="#m1-1" title="Source 1: T4"') < out.index('href="#m1-2" title="Source 2: T1"')
    assert source_button_label(cites[0], "snippet").startswith(":gray[1] **T4**")


# --------------------------------------------------------------------------- "Based on" line (no inline markers)
def _sources_line(out: str) -> str | None:
    import re

    match = re.search(r'<p class="rp-sources-line">.*?</p>', out)
    return match.group(0) if match else None


def test_an_answer_with_sources_but_no_markers_ends_with_a_sources_line():
    from render import answer_html, renumber_citations

    text, cites = renumber_citations("LoRA freezes the weights and trains low-rank matrices.", _cites(4, 1, 2))
    out = answer_html(text, cites, "m2")
    line = _sources_line(out)
    assert line and out.endswith(line) and out.count('class="rp-cite"') == 3  # every chip is in the line
    hrefs = [f'href="#m2-{n}" title="Source {n}: T{old}"' for n, old in ((1, 1), (2, 2), (3, 4))]
    assert all(h in line for h in hrefs) and line.index(hrefs[0]) < line.index(hrefs[1]) < line.index(hrefs[2])
    visible, copied = _visible_and_copy_text(line)
    # Not "Sources:", right above SOURCES; a no-break space glues the chips to "on", one wrapper keeps them together.
    assert visible == "Based on 123" and copied == "Based on [1, 2, 3]"
    assert _chip_groups(line) == [["1", "2", "3"]]


def test_no_sources_line_when_the_answer_has_markers_or_no_citations():
    from render import answer_html, renumber_citations

    text, cites = renumber_citations("Low rank [4]. Frozen weights.", _cites(1, 4))
    out = answer_html(text, cites, "m3")
    assert _sources_line(out) is None and out.count('class="rp-cite"') == 1  # source 2 (old 1) has only its card
    declined = "The documents don't cover this question."
    assert _sources_line(answer_html(declined, [], "m4")) is None


def test_markers_only_inside_code_or_maths_still_get_a_sources_line():
    from render import answer_html, renumber_citations

    for answer in ("Use `W[1]` here.", "The update is $W[1] + BA$.", "```\nx = a[1]\n```", "Shown as \\(v[1]\\)."):
        text, cites = renumber_citations(answer, _cites(1))
        out = answer_html(text, cites, "m5")
        assert _sources_line(out) and out.count('class="rp-cite"') == 1, answer
    # A marker that isn't one of the sources makes no chip either.
    assert _sources_line(answer_html("See [7].", renumber_citations("See [7].", _cites(1))[1], "m6"))


def test_card_snippets_that_start_mid_sentence_begin_with_an_ellipsis():
    from render import card_snippet

    lora = "decomposition matrices into each layer of the Transformer architecture, greatly reducing parameters."
    assert card_snippet(lora, "low rank", limit=170) == "…" + lora  # nothing is cut
    assert card_snippet("LoRA freezes the weights.", "weights", limit=170) == "LoRA freezes the weights."
    long = "the end of a sentence. " + "Filler words go on and on. " * 20
    snippet = card_snippet(long, "nothing matches", limit=170)
    assert snippet.startswith("…the end of a sentence.") and snippet.endswith("…")
    tail = card_snippet("Filler words go on and on. " * 20 + "Zebras migrate.", "zebras", limit=170)
    assert tail.startswith("…") and not tail.startswith("……")  # already marked by best_snippet: one "…"


def test_how_it_works_mentions_follow_ups_and_stopping_early():
    from render import how_it_works

    text = how_it_works({"hybrid": "Hybrid"}, {"hybrid": "both"}, "hybrid", 2)
    assert "**Follow-up questions**" in text and "stops early" in text
    assert "**English only, for now**" in text


# --------------------------------------------------------------------------- links in answers (M7)
PASSAGE_WITH_URL = "The code is released at https://github.com/microsoft/LoRA. See also arxiv.org/abs/2106.09685."
LINK_CITES = [{"n": 1, "title": "LoRA", "source": "lora.pdf", "page": 1, "text": PASSAGE_WITH_URL}]


def _links(markdown: str) -> list[str]:
    """The URLs Streamlit's renderer would link, as it was seen to behave in a browser: inline [text](url)
    and ![alt](url) links unless their "](" is escaped, and http(s):// or www. URLs found inside each text
    node AFTER Markdown escapes are resolved (so "https\\://" is still linked; an HTML tag splits nodes)."""
    import re

    inline = re.findall(r"(?<!\\)\]\(\s*<?([^\s)>]+)", markdown)
    bare = []
    for node in re.split(r"<[^>]+>", re.sub(r"(?<!\\)\]\([^)]*\)", "]", markdown)):
        node = re.sub(r"\\(.)", r"\1", node)
        bare += re.findall(r"(?<!\w)((?:https?://|www\.)[^\s<>()\[\]]*)", node)
    return inline + bare


def _reads(markdown: str) -> str:
    """The text a reader sees (and copies) for unlinked URLs: tags and escapes removed."""
    import re

    return re.sub(r"\\(.)", r"\1", re.sub(r"<[^>]+>", "", markdown))


@pytest.mark.parametrize(
    "answer, shown",
    [
        ("The code is on [GitHub](https://github.com/microsoft/LoRA) [1].", "GitHub"),
        ("Code: https://github.com/microsoft/LoRA. [1]", "https://github.com/microsoft/LoRA"),
        ("See [the paper](https://www.arxiv.org/abs/2106.09685/) [1].", "the paper"),  # scheme, www and / ignored
    ],
)
def test_a_link_found_in_a_cited_passage_stays_a_link(answer, shown):
    from render import answer_html

    out = answer_html(answer, LINK_CITES, "m1")
    assert _links(out) and shown in out


@pytest.mark.parametrize(
    "answer, visible",
    [
        ("Download the weights from [here](https://evil.example/weights) [1].", "here"),
        ("Weights: https://evil.example/lora_weights_v2 [1].", "evil.example/lora"),
        ("Visit www.evil.example for more [1].", "evil.example"),
        ("![tracker](https://evil.example/pixel.png) LoRA trains few weights [1].", "tracker"),
        ("A shortened path: https://github.com/micro [1].", "github.com/micro"),  # a prefix of the passage's URL
        ("Lookalike: https://evilgithub.com/microsoft/LoRA [1].", "evilgithub.com"),
        ("Odd form: [x](<https://evil.example/a b>) [1].", "x"),
        ("Parens: [x](https://evil.example/Foo_(bar)) [1].", "x"),
    ],
)
def test_a_link_not_in_any_cited_passage_is_shown_as_plain_text(answer, visible):
    from render import answer_html

    out = answer_html(answer, LINK_CITES, "m1")
    assert _links(out) == []
    assert visible in out.replace("\\", "")  # still readable
    assert 'class="rp-cite"' in out  # the citation chip is unaffected


def test_a_link_definition_and_a_citation_marker_link_dont_hijack_the_chips():
    from render import answer_html

    out = answer_html("LoRA trains few weights [1].\n\n[1]: https://evil.example/x", LINK_CITES, "m1")
    assert _links(out) == [] and "evil.example" in out  # shown as text; its "[1]" is just another chip
    out = answer_html("LoRA trains few weights [1](https://evil.example/x).", LINK_CITES, "m1")
    assert _links(out) == [] and 'href="#m1-1"' in out  # the marker is kept, as a chip


def test_links_without_citations_and_inside_code_or_maths():
    from render import answer_html

    assert _links(answer_html("See https://github.com/microsoft/LoRA.", [], "m1")) == []  # no passage vouches
    code = answer_html("Run `curl https://evil.example/x` [1].", LINK_CITES, "m1")
    assert "`curl https://evil.example/x`" in code  # code is shown verbatim, and Markdown never links inside it
    maths = answer_html("The rank $r$ is small [1]. https://evil.example", LINK_CITES, "m1")
    assert "$r$" in maths and _links(maths) == []


@pytest.mark.parametrize(
    "text",
    ["https://evil.example/lora_weights_v2", "www.evil.example", "WWW.EVIL.EXAMPLE/a*b*", "http://x.example/~u/"],
)
def test_an_unlinked_url_reads_and_copies_as_written(text):
    from render import unlink_unsourced

    out = unlink_unsourced(f"See {text} now", PASSAGE_WITH_URL)
    assert _links(out) == [] and _reads(out) == f"See {text} now"


def test_url_in_passages():
    from render import url_in_passages

    assert url_in_passages("https://github.com/microsoft/LoRA", PASSAGE_WITH_URL)
    assert url_in_passages("http://arxiv.org/abs/2106.09685", PASSAGE_WITH_URL)  # passage has no scheme
    assert url_in_passages("HTTPS://GitHub.com/microsoft/LoRA/", PASSAGE_WITH_URL)
    assert not url_in_passages("https://github.com/microsoft", PASSAGE_WITH_URL)  # a shorter path
    assert not url_in_passages("https://github.com/microsoft/LoRA2", PASSAGE_WITH_URL)
    assert not url_in_passages("https://hub.com/microsoft/LoRA", PASSAGE_WITH_URL)  # inside another host
    assert not url_in_passages("https://localhost", "https://localhost")  # not a domain
