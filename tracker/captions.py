"""Captions with hover footnotes (`_fn_caption`, `_fn_line`), tab intros and section anchors.

A caveat goes on the thing it qualifies (docs/conventions.md)."""

import html
import re

import streamlit as st

from tracker.dates import _fmt_day, _today


def _fn(note, marker="?", right=False):
    """A standalone hover-footnote marker, for a note with no phrase to sit on.

    Prefer anchoring — `_fn_caption()` wraps a note's marker where it occurs
    in the visible line, so the footnote hangs off the words it qualifies
    rather than trailing the sentence. This is the fallback for the rare
    note whose subject isn't nameable in the text.
    """
    return _fn_span(marker, note, cls="vp-fn", right=right)


def _fn_span(text, note, cls="vp-fn-a", right=False):
    """`text`, hoverable, with `note` in the bubble."""
    body = html.escape(str(note).strip()).replace("\n", " ")
    if right:
        cls += " vp-fn-r"
    return (f'<span class="{cls}">{text}'
            f'<span class="vp-fn-body">{body}</span></span>')


def _fn_anchor(text, notes, right=None):
    """Attach each note to its own phrase in `text`.

    A note is a `(phrase, note)` pair; the phrase is looked up in the visible
    line and wrapped in place, so the dotted underline sits on the words the
    note is about. A phrase that isn't in the line (or a bare string note)
    falls back to a trailing `?` marker — the anchored form is the default
    and the trailing one is the exception, not the other way round.

    Occurrences are spliced back-to-front so earlier offsets stay valid, and
    a phrase that would land inside an already-wrapped span is skipped
    rather than nesting.
    """
    def _find(phrase):
        """First whole-word occurrence, or -1.

        Word-bounded on purpose: a bare `find` once wrapped "check" inside
        "Cross-checked", splitting the word across a tag.
        """
        for m in re.finditer(re.escape(phrase), text):
            a, b = m.start(), m.end()
            if (a and (text[a - 1].isalnum() or text[a - 1] == '_')):
                continue
            if b < len(text) and (text[b].isalnum() or text[b] == '_'):
                continue
            return a
        return -1

    spans, trailing = [], []
    for n in notes:
        phrase, note = n if isinstance(n, (tuple, list)) else (None, n)
        i = _find(phrase) if phrase else -1
        if i < 0 or any(i < e and s_ < i + len(phrase) for s_, e, _ in spans):
            trailing.append((phrase, note))
            continue
        spans.append((i, i + len(phrase), note))
    out = text
    # Right-anchor a bubble whose phrase starts past ~⅔ of the line, where a
    # left-anchored one would run off the column.
    cut = len(text) * 2 // 3
    for start, end, note in sorted(spans, reverse=True):
        out = (out[:start]
               + _fn_span(out[start:end], note,
                          right=(start > cut) if right is None else right)
               + out[end:])
    return out + "".join(
        _fn(note, phrase or "?", right=True) for phrase, note in trailing)


def _fn_caption(text, *notes, right=None):
    """A caption whose footnotes hang off the phrases they qualify.

    Stays an `st.caption` rather than an `st.markdown` — the element type is
    what tells fine print from body text, both to the reader and to the
    tests that address one and not the other.
    """
    st.caption(_fn_anchor(text, notes, right), unsafe_allow_html=True)


def _fn_line(text, *notes, right=None, parent=None):
    """Body-prominent prose with anchored footnotes, for a line that must not
    read as fine print (the pause panel's *Assumes*)."""
    (parent or st).markdown(_fn_anchor(text, notes, right),
                            unsafe_allow_html=True)


def _tab_intro(title, lead, through=()):
    """A tab's title, its *Data through* line (`through` is `_data_through`'s
    sources) and its one- or two-sentence lead, above the first chart."""
    st.header(title)
    _data_through(*through)
    st.markdown(lead)


def _newest(dates):
    """The newest of `dates` on or before today, or None; a planned or
    projected entry dated later does not count as data."""
    today = _today()
    past = [d for d in dates if d is not None and d <= today]
    return max(past) if past else None


def _data_through(*sources):
    """The *Data through* caption under a tab title, from `(name, newest date)`
    pairs: the oldest of the newest dates, so every source is current to it,
    with each source's own date footnoted when there are several. Undated
    sources are skipped; none at all prints nothing."""
    srcs = [(n, d) for n, d in sources if d is not None]
    if not srcs:
        return
    day = _fmt_day(min(d for _, d in srcs))
    if len(srcs) == 1:
        st.caption(f"Data through {day}")
    else:
        _fn_caption(f"Data through {day}",
                    (day, "Newest entry per source: "
                          + "; ".join(f"{n}, {_fmt_day(d)}" for n, d in srcs) + "."))


def _heading_anchor(text):
    """Streamlit's `id` for a heading, as its frontend builds it: `&` reads
    "and", apostrophes drop, camelCase splits (CoBench → co-bench), and runs
    of anything else collapse to one hyphen."""
    text = text.replace("&", " and ").replace("'", "").replace("’", "")
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", text)
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
