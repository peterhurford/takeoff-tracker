"""The tab list, its URL slugs and the default tab."""


# The first `_TAB_MAIN_N` show as chips; the rest sit under *More*, as buttons
# that set the same radio, whose own chips for them the style block hides.
_TAB_OPTIONS = ["ECI", "Remote Labor Index", "Data Centers", "China", "Takeoff", "Pacing",
                "METR Horizon", "Revenue", "Employment", "Frontier Thresholds", "Release Lag",
                "Lab Acceleration"]
_TAB_MAIN_N = 6
_TAB_LABEL = {"ECI": "Epoch ECI"}
_SLUG_FOR_TAB = {"METR Horizon": "metr", "ECI": "eci", "Remote Labor Index": "rli", "Takeoff": "takeoff", "Frontier Thresholds": "thresholds", "Revenue": "revenue", "Employment": "employment", "Data Centers": "datacenters", "China": "china", "Pacing": "pacing", "Release Lag": "releaselag",
                 "Lab Acceleration": "labs"}

# Current slugs only: an unknown ?tab= opens the default tab
# (`test_retired_links_get_no_special_handling`).
_TAB_SLUG = {_SLUG_FOR_TAB[t]: i for i, t in enumerate(_TAB_OPTIONS)}

# Read ?tab= from URL for deep-linking; with none, the app opens on `_DEFAULT_TAB`.
_DEFAULT_TAB = "Takeoff"
