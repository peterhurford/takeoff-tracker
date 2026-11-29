"""Sidebar controls shared by several tabs."""


from tracker.widgets import _ss_number_input
from tracker.ship_lag import _SHIP_LAG_DEFAULTS, _SHIP_LAG_MAX
from tracker.models.eci import _rl_leads_claude, _rl_leads_us, _rl_median, _rl_model_days


def _ship_lag_inputs(parent, china=True):
    """The sidebar's lag settings; shared keys, so Takeoff and Pacing agree."""
    for key, label, help_ in (
            ("us_ship_lag", "US trained-to-release lag (days)",
             "How long the US's best trained model leads its best released "
             "one. Dates on Takeoff and Pacing are for trained models, so "
             "release-dated evidence is pulled back by this. Default 70: the "
             "median days from each Anthropic internal model's training finish "
             "to the first US release at its ECI "
             f"({_rl_median(_rl_leads_us()):.0f}; Claude's own, "
             f"{_rl_median(_rl_leads_claude()):.0f}), and "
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
