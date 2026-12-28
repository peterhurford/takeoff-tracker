"""Sidebar controls shared by several tabs."""

import streamlit as st

from tracker.export_law import _EXPORT_LAW_DEFAULTS, _EXPORT_LAW_KEY, _EXPORT_LAW_URL
from tracker.widgets import _ss_number_input
from tracker.ship_lag import _SHIP_LAG_DEFAULTS, _SHIP_LAG_MAX
from tracker.models.eci import _rl_leads, _rl_median, _rl_model_days


def _ship_lag_inputs(parent, china=True):
    """The sidebar's lag settings; shared keys, so Takeoff and Pacing agree."""
    for key, label, help_ in (
            ("us_ship_lag", "US trained-to-release lag (days)",
             "How long the US's best trained model leads its best released "
             "one. Dates on Takeoff and Pacing are for trained models, so "
             "release-dated evidence is pulled back by this. Default 70, "
             "above the measured median: from each known internal model's training "
             "finish, itself an assumed date, to the first US release at its ECI is "
             f"{_rl_median(_rl_leads('us')):.0f} (against its own lab's releases, "
             f"Anthropic {_rl_median(_rl_leads('own', 'Anthropic')):.0f} and "
             f"OpenAI {_rl_median(_rl_leads('own', 'OpenAI')):.0f}), and "
             f"Fable 5.2 shipped {_rl_model_days('Model 3 Early')} days after "
             "it finished as Model 3 Early. "
             "Evidence: the *Release Lag* tab."),
            ("cn_ship_lag", "Chinese models' internal lead before release (days)",
             "How long a Chinese lab has a model internally before it ships: "
             "China's trained-to-release lag. Labs mostly ship open weights soon "
             "after a run ends. Default 21. Takeoff's China settings use the "
             "same value.")):
        if key == "cn_ship_lag" and not china:
            continue
        _ss_number_input(parent, label, key, _SHIP_LAG_DEFAULTS[key],
                         min_value=0, max_value=_SHIP_LAG_MAX, step=7, help=help_)


def _export_law_input(parent):
    """The shared switch for the export-control law, on or off; returns it."""
    st.session_state.setdefault(_EXPORT_LAW_KEY, _EXPORT_LAW_DEFAULTS[_EXPORT_LAW_KEY])
    return parent.checkbox(
        "New US export-control law in force", key=_EXPORT_LAW_KEY,
        help=f"The [Export Controls Modernization Act]({_EXPORT_LAW_URL}), passed by "
             "Congress on Dec 21, 2026 and awaiting the president. On, China's chips "
             "follow our reading of it: no new DUV immersion tools or parts for "
             "advanced fabs from about mid-2027, licences to rent US chips anywhere "
             "from about March 2027, and location checks on exported chips from 2028. "
             "It does not ban H200 or workstation-card sales, and we give its "
             "distillation section no effect. Off: US rules as of November 2026. "
             "Shared by Takeoff, China and Pacing.")
