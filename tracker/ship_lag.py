"""How long a lab holds a trained model before release: the shared setting and its default."""

import streamlit as st


# How long a lab's best *trained* model leads its best *released* one: run
# finished to public release, prep plus queue. US labs hold models longer
# (GPT-5.5 Pro's run finished ~Feb 2026 and shipped Apr 23; Mythos Preview
# ran restricted first); Chinese labs, mostly open-weight, ship soon after
# the run ends. App-wide sidebar settings, drawn on Takeoff and Pacing
# (`_ship_lag_inputs`); every date there is on trained models.
_SHIP_LAG_DEFAULTS = {"us_ship_lag": 60, "cn_ship_lag": 21}
_SHIP_LAG_MAX = 365
# A different question, for a US data center: days from one model's run finishing to that
# same model's release (the median 2026 release, *Release Lag*). Data Centers' own setting.
_US_MODEL_LAG_KEY, _US_MODEL_LAG = "dc_us_model_lag", 21


def _ship_lag(country):
    """Days the `country` ('us' or 'cn') trained frontier leads its released one."""
    key = f"{country}_ship_lag"
    return float(st.session_state.get(key, _SHIP_LAG_DEFAULTS[key]))


def _us_model_lag():
    """Days from a US model's run finishing to its own release."""
    return float(st.session_state.get(_US_MODEL_LAG_KEY, _US_MODEL_LAG))
