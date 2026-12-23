"""Every tab's tracked settings, in URL order (`_all_tracked`)."""

import frontier_thresholds as thresholds

from tracker.today_forward import _TODAY_FWD_DEFAULTS, _TODAY_FWD_KEY
from tracker.url_state import _URL_EXCLUDED_SUFFIXES
from tracker.export_law import _EXPORT_LAW_DEFAULTS
from tracker.ship_lag import _SHIP_LAG_DEFAULTS
from tracker.models.eci import _eci_tab_defaults, _eci_tab_reset_keys
from tracker.models.datacenters import _DC_DEFAULTS, _DC_RESET_KEYS
from tracker.models.china import _CC_DEFAULTS, _CC_RESET_KEYS
from tracker.models.rsi_evidence import _RSI_DEFAULTS, _RSI_RESET_KEYS
from tracker.models.takeoff import _TK_DEFAULTS
from tracker.models.pacing import _PC_DEFAULTS, _PC_RESET_KEYS
from tracker.tabs.metr import _METR_DEFAULTS, _METR_RESET_KEYS
from tracker.tabs.rli import _RLI_DEFAULTS, _RLI_RESET_KEYS
from tracker.tabs.revenue import _REV_DEFAULTS, _REV_TRACKED_KEYS
from tracker.tabs.employment import _EMP_DEFAULTS, _EMP_RESET_KEYS


def every_tab():
    """(ordered keys, combined defaults) across every tab, in URL order."""
    keys = []
    defaults = {}
    for ks, ds in [
        (_METR_RESET_KEYS, _METR_DEFAULTS),
        (_eci_tab_reset_keys("eci"), _eci_tab_defaults("eci")),
        (_eci_tab_reset_keys("ecicn"), _eci_tab_defaults("ecicn")),
        (_RLI_RESET_KEYS, _RLI_DEFAULTS),
        (_RSI_RESET_KEYS, _RSI_DEFAULTS),
        (list(_TK_DEFAULTS), _TK_DEFAULTS),
        (list(thresholds.DEFAULTS), thresholds.DEFAULTS),
        (_EMP_RESET_KEYS, _EMP_DEFAULTS),
        (_REV_TRACKED_KEYS, _REV_DEFAULTS),
        (_DC_RESET_KEYS, _DC_DEFAULTS),
        (_CC_RESET_KEYS, _CC_DEFAULTS),
        (_PC_RESET_KEYS, _PC_DEFAULTS),
        ([_TODAY_FWD_KEY], _TODAY_FWD_DEFAULTS),
        (list(_SHIP_LAG_DEFAULTS), _SHIP_LAG_DEFAULTS),
        (list(_EXPORT_LAW_DEFAULTS), _EXPORT_LAW_DEFAULTS),
    ]:
        keys.extend(ks)
        defaults.update(ds)
    # Dedupe while preserving order
    seen = set()
    deduped = []
    for k in keys:
        if k in seen or any(k.endswith(s) for s in _URL_EXCLUDED_SUFFIXES):
            continue
        seen.add(k)
        deduped.append(k)
    return deduped, defaults
