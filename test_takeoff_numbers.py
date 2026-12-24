"""The numbers `TAKEOFF_MODEL.md` and the Takeoff tab's help texts quote from the model
match what the model computes (`check_takeoff_numbers.py`, `tracker/models/takeoff_numbers.py`).

    pytest test_takeoff_numbers.py -v -n0
    _TK_NUMBERS_FULL=1 pytest test_takeoff_numbers.py -k ablation -n0   # also the 33 ablation runs, over a minute
"""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from check_takeoff_numbers import DOC, TABLE, doc_stale, doc_tags

HERE = Path(__file__).resolve().parent
TAB = HERE / "tracker" / "tabs" / "takeoff.py"


def _table():
    return json.loads(Path(TABLE).read_text())["numbers"]


def _check(*args):
    """Run the checker in its own process, at the suite's sample count: the table's
    numbers are computed at production samples whatever `_VP_SAMPLES` says."""
    env = {**os.environ, "_VP_SAMPLES": "400", "NUMBA_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "check_takeoff_numbers.py"), *args],
                          capture_output=True, text=True, env=env, cwd=HERE)


# ── TAKEOFF_MODEL.md ─────────────────────────────────────────────────────────────

def test_every_doc_tag_holds_the_tables_value():
    stale = doc_stale(Path(DOC).read_text(), _table())
    assert not stale, (
        "TAKEOFF_MODEL.md disagrees with takeoff_numbers.json (name, doc, table): "
        f"{stale}. Refresh with: python check_takeoff_numbers.py --write")


def test_doc_tags_are_found_and_rewritten_in_place():
    from check_takeoff_numbers import doc_rewrite
    text = "r is <!--=d.returns-->9<!--/--> and <!--=nope-->7<!--/-->, <!--=cut"
    assert doc_tags(text) == [("d.returns", "9"), ("nope", "7")]
    assert doc_stale(text, {"d.returns": "1"}) == [
        ("d.returns", "9", "1"), ("nope", "7", None), ("<!--=", "1 unclosed", None)]
    assert doc_rewrite(text, {"d.returns": "1"}) == (
        "r is <!--=d.returns-->1<!--/--> and <!--=nope-->7<!--/-->, <!--=cut")


def test_table_matches_the_model_at_any_sample_count():
    """Defaults, fits, evidence and the default run, recomputed as of the table's day
    with `_VP_SAMPLES=400` in the environment; also that `live()` draws nothing."""
    run = _check("--quick")
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.skipif(not os.environ.get("_TK_NUMBERS_FULL"),
                    reason="33 ablation runs, over a minute: set _TK_NUMBERS_FULL=1")
def test_ablation_numbers_match_the_model():
    run = _check()
    assert run.returncode == 0, run.stdout + run.stderr


# ── The Takeoff tab's help texts and captions ────────────────────────────────────

def _prose(src, words=6):
    """[(line, text)] for every string of `words` or more in the source, an f-string's
    computed parts as `{}`; docstrings and hover templates left out."""
    tree = ast.parse(src)
    skip = set()
    for n in ast.walk(tree):
        if (isinstance(n, (ast.FunctionDef, ast.Module, ast.ClassDef)) and n.body
                and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)):
            skip.add(id(n.body[0].value))
        if isinstance(n, ast.JoinedStr):
            skip.update(id(c) for c in ast.walk(n) if c is not n)
    out = []
    for n in ast.walk(tree):
        if id(n) in skip:
            continue
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            text = n.value
        elif isinstance(n, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in n.values)
        else:
            continue
        if len(text.split()) >= words and "%{" not in text and "<extra>" not in text:
            out.append((n.lineno, text))
    return sorted(out)


# Numbers that are never a model value, by shape.
_SHAPES = re.compile("|".join([
    r"\b(?:19|20)\d\d(?:[–-]\d\d)?\b",                    # years
    r"\bAL\d\b", r"\bS-1\b", r"\bGPT-\d\b", r"\bR1\b",    # names
    r"\b[Cc]hart \d\b", r"\bsection \d\b", r"^\d\. ",     # the page's own numbering
    r"\b1(?:,000|00|0)×",                                 # orders of magnitude: per 10×, 100×
    r"\b1×", r"\b100%", r"\b0%", r"×100\b",               # the unit, all and none
    r"\b1σ", r"\b12 months\b", r"\b\d+(?:st|nd|rd|th)\b",
    r"~?\b\d+% (?:range|interval|CI)\b", r"[Mm]iddle \d+%", r"\(\d+%:",   # which band
]))

# Typed numbers that stay typed: an outside source's finding, or what a setting's
# value means. Each is the phrase as it stands in the tab; the test fails when one
# no longer occurs, so the list tracks the text.
_TYPED_OK = (
    # outside sources
    "Anthropic's AECI (15.0 points a year over 32.6)",
    "METR's own ~2×", "methods give roughly 0.25–1, on pretraining",
    "Eth & Davidson 1–4, or 0.5–2 with hardware fixed", "Davidson & Houlden 1.2",
    "Davidson & Houlden's 0.4–3.6 around 1.2",
    "at about 4× the best human researcher", "their baseline near 2.6", "near 0 and 2.6",
    "gain ~40% as fast", "at 88% of measured gains", "the Transformer near 20%",
    "gives 57% of scenarios 3 years of progress in RSI's first year and 18% 10 years",
    "Forethought's 57% and 18%", "Forethought's range is 6–16 orders",
    "grew ~170% in the year", "up ~170% in a year", "~5,300", "at Sep 30", "grew over 250×",
    "a chip generation is 1–2 years, a new fab 2–4", "95% CI 4.5–14.3",
    "TasteVal's 4.9× compute multiplier", "at ~350× extrapolated",
    "AlphaEvolve's kernel ~1%", "2 of 3, on a sample of three",
    "OpenAI's measured 2% of research compute", "the 20% assumed before it",
    "distillers get [90-99% less](https://www.anthropic.com/news/distillation-defenses)",
    "10× less data costs China", "METR's rough guess of 80% for Anthropic in Oct 2026",
    "put it at 44–58%", "Aug 1–Nov 24", "with its 95% interval",
    # what a setting's value means, and fixed thresholds
    "−1 is a harmonic mean", "at −0.5, 4×", "0.5 gives square-root returns",
    "At 0.5, AI judgment 4× today's halves", "at least 0.5 under the largest",
    "3 is 1,000×", "rises past 2 to hold", "100 keeps today's growth",
    "100 is no defenses",
    "50% would match the historical count", "multiple of 5 past a year",
    "90% of them within", "kept inside 1-25%", "90% between", "anchors 95% automation",
    "under 5% in", "under 1% in",
    "make 3+ years", "make 10+", "make 3 years or more and {}% make 10",
    "the share making 3 and 10 years", "first 2× and 3× year",
)
_DEFAULT_TYPED = re.compile(r"[Dd]efaults?(?: is| of|:)? [−-]?\d")


def _typed_numbers(text):
    """The numbers left in a help text once the shapes and the listed phrases are out;
    a bare 0 or 1 (a setting's off and on, a formula's constant) is not one."""
    rest = text
    for phrase in _TYPED_OK:
        rest = rest.replace(phrase, " ")
    rest = _SHAPES.sub(" ", rest)
    found = []
    for m in re.finditer(r"\d[\d,.]*\d|\d", rest):
        after = rest[m.end():m.end() + 1]
        if m[0] in ("0", "1") and after not in ("%", "×", "–", "-"):
            continue
        found.append(rest[max(0, m.start() - 40):m.end() + 25].strip())
    return found


def test_help_texts_type_no_model_number():
    """A default, fit or model output in a Takeoff help text or caption is computed
    (`num()`, a default's own name), so it cannot go stale."""
    src = TAB.read_text()
    typed = [f"line {line}: …{hit}…" for line, text in _prose(src)
             for hit in _typed_numbers(text) + _DEFAULT_TYPED.findall(text)]
    assert not typed, (
        "tracker/tabs/takeoff.py types a number in a help text or caption. A model "
        "default, fit or output reads num('name') (tracker/models/takeoff_numbers.py); "
        "an outside source's figure or a setting's meaning joins _TYPED_OK:\n"
        + "\n".join(typed))
    texts = "\n".join(text for _line, text in _prose(src))
    gone = [p for p in _TYPED_OK if p not in texts]
    assert not gone, f"_TYPED_OK lists phrases the tab no longer has: {gone}"


def test_the_scan_catches_a_typed_number():
    assert len(_typed_numbers("r = 1.5 would need it at 1.2× a year")) == 2
    assert _typed_numbers("0 off; 1 counts them in full, per 10× at the 80% range") == []
    assert _typed_numbers("about 1% a year") and _typed_numbers("a 0–1 scale")
    assert _DEFAULT_TYPED.findall("Default 21 days") and _DEFAULT_TYPED.findall("the default is −0.2")
    src = 'def f():\n    """Doc 3.5 x y z w v."""\n    st.caption(f"about {x:.1f} of 7.5 points a year now")\n'
    assert [(line, _typed_numbers(text)) for line, text in _prose(src)] == [
        (3, ["about {} of 7.5 points a year now"])]


def test_every_number_a_help_text_reads_is_in_the_table():
    """`num(name)` falls back to the table, so a name the checker does not write
    would raise at render."""
    names = {n.args[0].value for n in ast.walk(ast.parse(TAB.read_text()))
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "num"}
    assert names, "the tab reads no number"
    missing = sorted(names - set(_table()))
    assert not missing, f"takeoff_numbers.json lacks {missing}: run check_takeoff_numbers.py --write"
