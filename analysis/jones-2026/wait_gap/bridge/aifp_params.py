"""AIFP explorer, one parameter moved at a time (eli-adjusted, Anthropic + ByteDance): ASI delay of a 3-month and a
120-month US wait from 2027, and the indefinite wait's ECI pace. Calls the explorer's public endpoint, ~1 s apart."""
import json, sys, time, urllib.request, numpy as np
URL = "https://www.aifuturesmodel.com/api/policy-explorer/answer"
base = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__file__), "aifp_body.json")))
def call(params, months):
    b = json.loads(json.dumps(base)); b["params"] = params
    b["policies"][0]["params"]["months"] = months
    req = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    a = json.load(urllib.request.urlopen(req, timeout=180)); time.sleep(1); return a
def pace(t, e, at): return float(np.interp(at, t[1:], np.diff(e) / np.diff(t)))
cases = [("default", {})]
for k, vals in [("software_progress_rate_at_reference_year", [0.627, 3.0]),
                ("software_returns_shift_factor", [1.24, 1.6]),
                ("inv_compute_anchor_exp_cap", [1.42, 2.93]),
                ("inf_compute_asymptote", [58.1, 1e5]),
                ("excess_uplift_doubling_time", [1.92, 3.27, 6.0]),
                ("serial_uplift_at_reference_date", [2.0, 10.0]),
                ("ai_research_taste_slope", [1.56, 3.38])]:
    cases += [(f"{k}={v}", {k: v}) for v in vals]
print(f"{'case':48s} noPolASI  wait3   waitInf | pace J27  inf:+1y +2y +4y (ECI/yr) | wait3 lost/gap at +1y")
for name, p in cases:
    try:
        a3, ai = call(p, 3), call(p, 120)
    except Exception as ex:
        print(name, "ERR", ex); continue
    t = np.array(a3["t"]); o3, oi = a3["labs"]["o1"], ai["labs"]["o1"]
    nb, d3, di = o3["noPolicy"]["dates"]["asi"], o3["run"]["dates"]["asi"], oi["run"]["dates"]["asi"]
    eb = np.array(o3["noPolicy"]["series"]["eci"], float); ei = np.array(oi["run"]["series"]["eci"], float); e3 = np.array(o3["run"]["series"]["eci"], float)
    f = lambda x: f"{12*(x-nb):6.1f}" if x else "  none"
    print(f"{name:48s} {nb:8.2f} {f(d3)} {f(di)} | {pace(t,eb,2027):5.1f}   {pace(t,ei,2028):5.1f} {pace(t,ei,2029):5.1f} {pace(t,ei,2031):5.1f} | {np.interp(2028,t,eb)-np.interp(2028,t,e3):5.1f} ECI", flush=True)
    
