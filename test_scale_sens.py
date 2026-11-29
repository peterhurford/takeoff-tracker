import scale_sens


def test_the_card_reads_as_the_help_text_phrase():
    assert scale_sens.phrase("After 2031", "37% of samples by 2031") == \
        "by end-2031 in 37% of samples"
    assert scale_sens.phrase("Jun 2031", "Nov 2028 – past 2031 (80%)") == \
        "at a median of Jun 2031"


def test_write_rewrites_the_app_line_it_reads():
    """The app holds exactly one `_PC_SCALE_SENS_AT` line, and the script
    writes that line back unchanged from its own values."""
    from tracker.models import pacing
    src = open(scale_sens.SRC).read()
    (current,) = scale_sens.LINE.findall(src)
    at = pacing._PC_SCALE_SENS_AT
    found = {k: at[k] for k in scale_sens.SHARES}
    assert scale_sens.line(found, at["measured"]).replace("'", '"') == current
