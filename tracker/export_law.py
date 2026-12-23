"""Whether US export controls include the Export Controls Modernization Act: the shared setting."""

import streamlit as st


# S. 6088, passed by Congress Dec 21, 2026 and assumed in force from early
# 2027. App-wide (drawn on Takeoff, China and Pacing by `_export_law_input`);
# what it does to China's chips is `china_sources._CN_LAW_*`
# (CHINA_COMPUTE_JUDGMENTS.md, 16).
_EXPORT_LAW_KEY = "cn_export_law"
_EXPORT_LAW_DEFAULTS = {_EXPORT_LAW_KEY: True}
_EXPORT_LAW_URL = "https://www.govtrack.us/congress/bills/119/s6088/text/enr"


def _export_law_on():
    return bool(st.session_state.get(_EXPORT_LAW_KEY, _EXPORT_LAW_DEFAULTS[_EXPORT_LAW_KEY]))
