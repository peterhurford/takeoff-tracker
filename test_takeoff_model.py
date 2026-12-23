"""Model invariants and numerical checks for conditional takeoff scenarios."""

import numpy as np
import pytest

import takeoff_model as tk


def test_workflow_trajectory_observes_deployments_and_keeps_all_draws():
    """Human hours fall only after deployments, and every draw stays in the bands."""
    result = tk.simulate(dict(years=2, **tk.POINT_ESTIMATE), n=3,
                         onset_years=np.array([0, 20, np.inf]))
    progress = result["workflow_progress"]
    grid = progress["years"]
    human = progress["human_quantiles"]
    assert grid[0] == 0 and grid[-1] == 2
    assert human.shape == (len(grid), 3, 3)
    assert progress["capability_log"].shape == (3, len(grid))
    starts = np.array([tk.DEFAULTS["human_" + s] for s in tk.WORKFLOW_KEYS]) / 100
    np.testing.assert_allclose(human[0], np.tile(starts, (3, 1)))
    # No improvement before the first fast validation cycle finishes.
    before_deployment = grid < 1 / 12 - 1e-12
    np.testing.assert_allclose(human[before_deployment],
                              np.broadcast_to(human[0], human[before_deployment].shape))
    assert np.all(np.diff(human, axis=0) <= 1e-12)
    assert np.all(human >= tk.DEFAULTS["human_floor"] / 100)
    assert np.all(human[-1] < human[0])
    # Even a never-arriving coding milestone retains a research trajectory.
    never = tk.simulate(dict(years=2, **tk.POINT_ESTIMATE), n=1,
                        onset_years=np.array([np.inf]))["workflow_progress"]
    assert np.all(never["human_quantiles"][-1] < never["human_quantiles"][0])


def test_all_stage_quantiles_are_of_the_weighted_draws():
    """One draw: the all-stage band is the stages at their weights exactly.
    Many: still ordered, and a quantile of a sum, so not the sum of quantiles."""
    one = tk.simulate(dict(years=2, **tk.POINT_ESTIMATE), n=1,
                      onset_years=np.array([0.0]))["workflow_progress"]
    np.testing.assert_allclose(one["overall_human_quantiles"],
                               one["human_quantiles"] @ tk.WORKFLOW_WEIGHTS)
    many = tk.simulate(dict(years=2), n=200)["workflow_progress"]["overall_human_quantiles"]
    assert many.shape == (len(one["years"]), 3)
    assert (np.diff(many, axis=1) >= -1e-12).all()


def test_seeded_draws_and_rng_isolation():
    before = np.random.get_state()
    a = tk.simulate(n=100)
    b = tk.simulate(n=100)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    for name in tk.MILESTONES:
        np.testing.assert_array_equal(a["events"][name], b["events"][name])
    np.testing.assert_array_equal(a["onset"], b["onset"])


def test_baseline_growth_and_zero_transfer_remove_feedback():
    """With zero transfer, AI skill slopes cannot change the software path."""
    p = dict(transfer=0, compute_growth=1.0, **tk.POINT_ESTIMATE, years=2, baseline_inputs=0,
             ceiling_high_oom=0.0)
    a = tk.simulate(p, n=1)
    rate = np.log(2) * 12 / tk.DEFAULTS["software_months"]
    beta = tk.DEFAULTS["difficulty"]
    expected = rate * tk.DEFAULTS["pipeline_months"] / 12 + np.log1p(beta * rate * p["years"]) / beta
    assert a["software_log"][0] == pytest.approx(expected)
    b = tk.simulate(dict(p, coding_slope=2.0, taste_slope=2.0), n=1)
    np.testing.assert_allclose(a["software_log"], b["software_log"])


def test_compute_budget_conservation():
    for growth in [1.0, 2.0]:
        p = dict(compute_growth=growth, **tk.POINT_ESTIMATE, years=2,
                 training_share=30, experiment_share=50)
        r = tk.simulate(p, n=5)
        np.testing.assert_allclose(r["allocated"].sum(axis=0), r["budget"])
        np.testing.assert_allclose(r["allocated"] / r["budget"],
                                   np.tile([[0.3], [0.5], [0.2]], (1, 5)))
        expected = 2 if growth == 1 else np.expm1(np.log(growth) * 2) / np.log(growth)
        np.testing.assert_allclose(r["budget"], expected)
        assert np.all(r["training_used"] <= r["allocated"][0] + 1e-10)


def test_validation_reserves_but_does_not_spend_training_compute():
    r = tk.simulate(dict(compute_growth=1.0, **tk.POINT_ESTIMATE, transfer=0, serial_speedup=0,
                         years=2, training_months=3.0, validation_months=3.0),
                    n=1, step=1/120)
    # Four 3-month runs in two years; half the reserved training allocation
    # sits idle during validation rather than being spent twice.
    assert r["training_used"][0] == pytest.approx(0.4)
    assert r["allocated"][0, 0] == pytest.approx(0.8)


def test_algorithms_wait_for_the_next_run_and_validation():
    p = dict(compute_growth=1.0, **tk.POINT_ESTIMATE, training_months=3.0, serial_speedup=0,
             validation_months=0.0, transfer=0, fast_share=0, pipeline_months=0)
    first = tk.simulate(dict(p, years=0.25), n=1, step=1/120)
    assert first["software_log"][0] > 0
    assert first["deployed_log"][0] == pytest.approx(0, abs=1e-10)
    second = tk.simulate(dict(p, years=0.5), n=1, step=1/120)
    assert second["deployed_log"][0] == pytest.approx(first["software_log"][0])
    delayed = tk.simulate(dict(p, years=0.5, validation_months=3.0), n=1, step=1/120)
    assert delayed["deployed_log"][0] == pytest.approx(0, abs=1e-10)


def test_later_coding_does_not_postpone_the_start_of_research():
    """Research improves before the coding date; only RSI waits for it."""
    p = dict(years=.5, **tk.POINT_ESTIMATE)
    a = tk.simulate(p, n=1, onset_years=np.array([1.]))
    b = tk.simulate(p, n=1, onset_years=np.array([10.]))
    assert a["software_log"][0] >= b["software_log"][0] > 0
    assert b["fast_software_log"][0] > 0
    assert np.isinf(b["events"]["RSI"][0])


def test_external_onset_preserves_past_dates_and_censored_tail():
    onset = np.array([-1.0, .25, 2.0, 20.0, np.inf])
    b = tk.simulate(n=5, onset_years=onset)
    np.testing.assert_array_equal(b["onset"], onset)
    # A runaway reaches RSI whatever its coding date says
    # (test_a_runaway_reaches_rsi_unless_the_floor_blocks_it).
    held = b["software_log"] < 1e6
    for name in tk.MILESTONES:
        assert np.all(b["events"][name][held] >= np.maximum(onset, 0)[held])
    assert np.isnan(b["outcomes"]["Full coding automation"]["human_mean"][-1])
    assert np.all(np.isfinite(b["outcomes"]["Today"]["human_mean"]))
    durations = tk.after_coding(b["events"][tk.MILESTONES[-1]], onset)
    assert not np.isnan(durations).any()
    assert np.isinf(durations[-1])


def test_rsi_needs_low_human_work_and_the_coding_date():
    """With every stage already under the bar, RSI arrives with coding automation."""
    p = dict(**tk.POINT_ESTIMATE, onset_low=0, onset_high=0, human_floor=0.0, human_direction=0.0,
             human_experiments=0.0, human_verification=0.0)
    assert tk.simulate(p, n=1)["events"]["RSI"][0] == 0
    later = tk.simulate(p, n=1, onset_years=np.array([.5]))["events"]["RSI"][0]
    assert .5 <= later < .5 + 1 / 12


def test_rsi_turns_on_research_direction_alone():
    """RSI is direction handed off: other stages still needing people do not
    block it, and a low average does not count while direction is above it."""
    base = dict(years=0.1, **tk.POINT_ESTIMATE, human_floor=0.0)
    onset = np.array([0.0])
    handed_off = tk.simulate(dict(base, human_direction=0.0, human_experiments=60.0,
                                  human_verification=60.0), n=1, onset_years=onset)
    assert handed_off["events"]["RSI"][0] == 0
    still_human = tk.simulate(dict(base, human_direction=9.0, human_experiments=0.0,
                                   human_verification=0.0), n=1, onset_years=onset)
    assert still_human["outcomes"]["Today"]["human_mean"][0] < tk.DEFAULTS["full_human"] / 100
    assert np.isinf(still_human["events"]["RSI"][0])


def test_persistent_human_floor_above_the_bar_prevents_rsi():
    """A human-work floor above the RSI bar rules RSI out: in every draw when
    the bar is fixed, in each draw whose own bar sits under it when drawn."""
    r = tk.simulate(dict(human_floor=6.0, full_human_spread=1), n=30)
    assert np.isinf(r["events"]["RSI"]).all()
    r = tk.simulate(dict(human_floor=6.0), n=100)
    under = r["draws"]["full_human"] < 6.0
    assert 0 < under.mean() < 1
    assert np.isinf(r["events"]["RSI"][under]).all()
    assert np.isfinite(r["events"]["RSI"][~under]).any()


def test_research_difficulty_is_sampled_with_the_other_rates():
    drawn = np.log(tk.simulate(dict(years=0.5), n=500)["draws"]["difficulty"])
    # Lognormal around the setting, at the returns-to-research spread.
    assert np.median(drawn) == pytest.approx(np.log(0.5), abs=0.1)
    assert drawn.std() == pytest.approx(tk.DEFAULTS["returns_spread"] / 100, abs=0.1)
    tk.simulate(dict(years=0.5, difficulty=0), n=5)  # the undiscounted branch still runs


def test_a_runaway_reaches_rsi_unless_the_floor_blocks_it():
    """A diverged draw has automated coding whatever its inherited date says, so
    it reaches RSI, even before that date. Under a floor above the bar no draw
    can reach RSI, so a runaway never does."""
    explosive = dict(difficulty=0.0, taste_slope=2.0, transfer=100, **tk.POINT_ESTIMATE, years=12)
    early = tk.simulate(explosive, n=1, onset_years=np.array([11.0]))
    assert early["software_log"][0] == 1e6
    assert early["events"]["RSI"][0] < 11.0
    reached = tk.simulate(explosive, n=1, onset_years=np.array([0.5]))
    assert reached["software_log"][0] == 1e6          # it did diverge
    assert np.isfinite(reached["events"]["RSI"][0])
    blocked = dict(explosive, human_floor=6.0)
    waiting = tk.simulate(blocked, n=1, onset_years=np.array([20.0]))
    assert np.isinf(waiting["events"]["RSI"][0])
    inside = tk.simulate(blocked, n=1, onset_years=np.array([0.5]))
    assert np.isinf(inside["events"]["RSI"][0])


@pytest.mark.parametrize("compiled", [True, False])
def test_a_runaway_with_no_internal_validation_still_steps_forward(monkeypatch, compiled):
    """Cycles shrink as growth speeds up; with no validation before internal
    use, a runaway's cycle is the run alone, so it is floored at
    `MIN_RUN_YEARS` and time keeps moving."""
    monkeypatch.setattr(tk, "COMPILED", compiled and tk.COMPILED)
    explosive = dict(difficulty=0.0, taste_slope=2.0, transfer=100, **tk.POINT_ESTIMATE,
                     years=3, internal_validation=0.0, serial_speedup=1.0)
    r = tk.simulate(explosive, n=1, onset_years=np.array([0.5]))
    assert r["software_log"][0] == 1e6


def test_progress_years_reads_the_capability_gain_after_rsi():
    """Forethought's readout: capability gained in the year after RSI over the
    base rate. A runaway inside the window counts as more than any number; a
    window running past the horizon, or no RSI, is not measured."""
    r = tk.simulate(dict(tk.POINT_ESTIMATE, years=6), n=3,
                    onset_years=np.array([0.5, 1.0, np.inf]))
    wp, rsi = r["workflow_progress"], r["events"]["RSI"]
    years = tk.progress_years(r, 2.0)
    i = int(np.flatnonzero(np.isfinite(rsi))[0])
    gain = (np.interp(rsi[i] + 1, wp["years"], wp["capability_log"][i])
            - np.interp(rsi[i], wp["years"], wp["capability_log"][i]))
    assert years[i] == pytest.approx(gain / 2.0)
    assert np.isnan(years[2])
    assert np.isnan(tk.progress_years(r, 2.0, window=10)[i])
    explosive = dict(difficulty=0.0, taste_slope=2.0, transfer=100, **tk.POINT_ESTIMATE, years=12)
    runaway = tk.simulate(explosive, n=1, onset_years=np.array([0.5]))
    assert np.isinf(tk.progress_years(runaway, 2.0)[0])


def test_compute_boost_starts_at_each_draws_rsi_and_spares_the_reference():
    """`rsi_compute_boost` multiplies log compute growth from each draw's own
    RSI date, slowdown included; before RSI, and in the frozen-AI reference,
    nothing changes."""
    onset = np.array([0.5, 1.0, 2.0])
    base = dict(tk.POINT_ESTIMATE, years=6, rsi_compute_boost=1.0, serial_speedup=0,
                rsi_compute_delay=0.0, rsi_compute_ramp=0.0)
    a = tk.simulate(base, n=3, onset_years=onset)
    b = tk.simulate(dict(base, rsi_compute_boost=2.0), n=3, onset_years=onset)
    rsi, c = a["events"]["RSI"], a["compute"]
    np.testing.assert_array_equal(rsi, b["events"]["RSI"])
    extra = (tk.log_level(6.0, c["rate"], c["late"], c["slow_at"])
             - tk.log_level(rsi, c["rate"], c["late"], c["slow_at"]))
    gap = b["workflow_progress"]["compute_log"][:, -1] - a["workflow_progress"]["compute_log"][:, -1]
    np.testing.assert_allclose(gap, extra, rtol=1e-6)
    years = a["workflow_progress"]["years"]
    before = years[None, :] < rsi[:, None]
    np.testing.assert_allclose(b["workflow_progress"]["compute_log"][before],
                               a["workflow_progress"]["compute_log"][before])
    np.testing.assert_allclose(b["workflow_progress"]["reference_pace"],
                               a["workflow_progress"]["reference_pace"])
    assert (b["workflow_progress"]["capability_log"][:, -1]
            > a["workflow_progress"]["capability_log"][:, -1]).all()


def test_compute_boost_waits_its_delay_then_ramps_in():
    """After RSI the boost is off for `rsi_compute_delay` months, then ramps
    linearly to full over `rsi_compute_ramp`: the extra log compute is the
    rate times (ramp / 2 + the time at full strength)."""
    onset = np.array([0.5])
    base = dict(tk.POINT_ESTIMATE, years=3.5, rsi_compute_boost=1.0, compute_slow_years=50.0)
    a = tk.simulate(base, n=1, onset_years=onset)
    b = tk.simulate(dict(base, rsi_compute_boost=2.0, rsi_compute_delay=12.0,
                         rsi_compute_ramp=6.0), n=1, onset_years=onset)
    rsi, rate = a["events"]["RSI"][0], a["compute"]["rate"][0]
    gap = b["workflow_progress"]["compute_log"] - a["workflow_progress"]["compute_log"]
    years = a["workflow_progress"]["years"]
    assert np.all(gap[0, years <= rsi + 1.0] == 0)
    assert gap[0, -1] == pytest.approx(rate * (0.25 + (3.5 - rsi - 1.5)), rel=1e-3)


def test_coding_weights_measure_capability_by_its_parts():
    """Unit weights reproduce the plain log-effective-compute test; weighting
    the algorithmic part up reaches the same level sooner."""
    onset = np.full(20, np.inf)
    base = dict(years=6)
    plain = tk.simulate(base, n=20, onset_years=onset, coding_capability=3.0)
    unit = tk.simulate(base, n=20, onset_years=onset, coding_capability=3.0,
                       coding_weights=(1.0, 1.0))
    np.testing.assert_allclose(plain["coding_at"], unit["coding_at"])
    heavy = tk.simulate(base, n=20, onset_years=onset, coding_capability=3.0,
                        coding_weights=(0.5, 2.0))
    assert (heavy["coding_at"] <= plain["coding_at"]).all()
    assert (heavy["coding_at"] < plain["coding_at"]).any()


def test_scale_dependent_gains_pay_off_only_as_compute_scales():
    """A share of algorithmic gains counts only up to what compute has grown
    into: with none, the paid-off software is the delivered software; with
    AI frozen it never binds; once AI races ahead of compute it holds
    capability back, and more compute after RSI gives some of it back."""
    onset = np.full(100, 1.0)
    base = dict(years=6, rsi_compute_boost=1.0, serial_speedup=0)
    none = tk.simulate(dict(base, scale_dependent=0.0), n=100, onset_years=onset)
    wp = none["workflow_progress"]
    np.testing.assert_allclose(wp["software_realized_log"], wp["validated_log"], atol=1e-12)
    frozen = dict(base, transfer=0)
    a = tk.simulate(dict(frozen, scale_dependent=0.0), n=100, onset_years=onset)
    b = tk.simulate(dict(frozen, scale_dependent=50.0), n=100, onset_years=onset)
    np.testing.assert_allclose(a["workflow_progress"]["capability_log"],
                               b["workflow_progress"]["capability_log"], atol=1e-9)
    half = tk.simulate(dict(base, scale_dependent=50.0), n=100, onset_years=onset)
    cap0, cap1 = wp["capability_log"][:, -1], half["workflow_progress"]["capability_log"][:, -1]
    assert (cap1 <= cap0 + 1e-9).all() and (cap1 < cap0 - 1e-3).any()
    boosted = tk.simulate(dict(base, scale_dependent=50.0, rsi_compute_boost=3.0,
                               rsi_compute_delay=0.0, rsi_compute_ramp=0.0),
                          n=100, onset_years=onset)
    assert np.median(boosted["workflow_progress"]["capability_log"][:, -1]) > np.median(cap1)


def test_scale_dependent_gains_wait_on_compute_rather_than_vanish():
    """The scale-dependent share waits for compute to grow `scale_lag_oom`
    past where it was when a gain was found, then counts in full: a vanishing
    lag is no scale-dependence at all, and a longer one holds capability back
    more."""
    onset = np.full(100, 1.0)
    base = dict(years=6, scale_dependent=50.0, scale_lag_spread=0.0, serial_speedup=0)
    end = lambda q: tk.simulate(dict(base, **q), n=100, onset_years=onset)[
        "workflow_progress"]["capability_log"][:, -1]
    none = end(dict(scale_dependent=0.0))
    np.testing.assert_allclose(end(dict(scale_lag_oom=1e-6)), none, rtol=1e-3, atol=1e-3)
    short, long = end(dict(scale_lag_oom=0.5)), end(dict(scale_lag_oom=2.0))
    assert (long <= short + 1e-9).all() and (long < short - 1e-3).any()
    # Fast gains (tooling, kernels) are scale-invariant: with every gain fast,
    # nothing waits.
    all_fast = dict(fast_share=100.0, scale_lag_oom=2.0)
    np.testing.assert_allclose(end(all_fast), end(dict(all_fast, scale_dependent=0.0)))


def test_the_lag_cancels_until_compute_outgrows_it():
    """Before today history is balanced, so while compute has grown less than
    the lag since today, scale-dependent gains are held to history's software-
    per-compute ratio whatever the lag: 1 and 2 OOM agree over a year at 2x
    compute growth (0.3 OOM), and the 0.1 OOM lag, outgrown, lets more through."""
    onset = np.full(100, 1.0)
    base = dict(years=1, scale_dependent=50.0, scale_lag_spread=0.0, serial_speedup=0,
                compute_growth=2.0)
    end = lambda q: tk.simulate(dict(base, **q), n=100, onset_years=onset)[
        "workflow_progress"]["capability_log"][:, -1]
    np.testing.assert_allclose(end(dict(scale_lag_oom=1.0)), end(dict(scale_lag_oom=2.0)))
    assert (end(dict(scale_lag_oom=0.1)) > end(dict(scale_lag_oom=1.0)) + 1e-6).any()


def test_autopilot_drops_every_human_hour_from_rsi():
    """On autopilot, no stage needs people from a draw's RSI on: the charted
    hours reach zero once every draw has reached RSI, and research runs at
    least as fast as with each stage still shedding hours at its own pace,
    read a year past the last RSI: by year 8 both press on the software
    ceiling, where the slower run catches up."""
    onset = np.full(100, 0.5)
    on = tk.simulate(dict(years=8), n=100, onset_years=onset)
    off = tk.simulate(dict(years=8, rsi_autopilot=0.0), n=100, onset_years=onset)
    np.testing.assert_array_equal(on["events"]["RSI"], off["events"]["RSI"])
    assert np.isfinite(on["events"]["RSI"]).all()
    past = on["workflow_progress"]["years"] >= on["events"]["RSI"].max()
    assert (on["workflow_progress"]["human_quantiles"][past] == 0).all()
    assert (off["workflow_progress"]["human_quantiles"][past][:, 1, 2] > 0).all()
    later = np.searchsorted(on["workflow_progress"]["years"], on["events"]["RSI"].max() + 1)
    cap_on = on["workflow_progress"]["capability_log"][:, later]
    cap_off = off["workflow_progress"]["capability_log"][:, later]
    assert np.median(cap_on) > np.median(cap_off)


def test_more_copies_speed_only_the_work_ai_does():
    """Better algorithms run more AI researchers on the same compute: with
    people doing all the work that changes nothing; once AI does it, more
    copies mean more research, and none (0) leaves the copy count fixed."""
    onset = np.full(50, 0.5)
    human = dict(years=4, human_direction=100.0, human_experiments=100.0,
                 human_verification=100.0, human_floor=100.0, full_human=100.0,
                 rsi_autopilot=0.0)
    np.testing.assert_allclose(
        tk.simulate(dict(human, ai_copies=1.0), n=50, onset_years=onset)["software_log"],
        tk.simulate(dict(human, ai_copies=0.0), n=50, onset_years=onset)["software_log"])
    on = tk.simulate(dict(years=6), n=50, onset_years=onset)
    off = tk.simulate(dict(years=6, ai_copies=0.0), n=50, onset_years=onset)
    assert np.median(on["software_log"]) > np.median(off["software_log"])


def test_human_hours_can_follow_a_given_curve():
    """A curve that is itself the exponential reproduces the exponential path
    exactly; a plateau-then-drop curve holds people near the plateau, then lets
    them go, and each stage moves along it at its halving time's pace."""
    cap = np.array([0.0, 1.0, 2.0, 4.0])
    starts = np.array([[.6, .5, .8]] * 4)
    halves = np.array([[6.0, 9.0, 12.0]] * 4)
    ref = float(np.array([6.0, 9.0, 12.0]) @ tk.WORKFLOW_WEIGHTS)
    years = np.linspace(0, 40, 4001)
    exp_curve = (years, 2 ** (-years * 12 / ref))
    np.testing.assert_allclose(
        tk.workflow_state(cap, 1.0, starts, halves, 0.0, exp_curve, ref),
        tk.workflow_state(cap, 1.0, starts, halves, 0.0), rtol=1e-4)
    plateau = (years, np.where(years < 2, 0.6, 0.006))
    h = tk.workflow_state(cap, 1.0, starts, halves, 0.0, plateau, ref)
    np.testing.assert_allclose(h[1], starts[1])           # still on the plateau
    assert (h[3] < 0.05 * starts[3]).all()                 # all past the drop
    onset = np.full(20, 0.5)
    r = tk.simulate(dict(years=4), n=20, onset_years=onset, human_curve=plateau)
    assert np.isfinite(r["events"]["RSI"]).any()
    # One curve per draw: identical rows match the shared curve; a later drop
    # keeps that draw's people in longer.
    rows = np.vstack([plateau[1]] * 4)
    np.testing.assert_allclose(tk.workflow_state(cap, 1.0, starts, halves, 0.0,
                                                 (years, rows), ref), h)
    later = rows.copy()
    later[3] = np.where(years < 20, 0.6, 0.006)
    h2 = tk.workflow_state(cap, 1.0, starts, halves, 0.0, (years, later), ref)
    assert (h2[3] > h[3]).all()
    # Further elements give the stages, in order, their own curves; a stage
    # without one keeps the shared curve.
    own = tk.workflow_state(cap, 1.0, starts, halves, 0.0,
                            (years, rows, rows, later), ref)
    np.testing.assert_allclose(own[:, [0, 2]], h[:, [0, 2]])
    np.testing.assert_allclose(own[:, 1], h2[:, 1])


@pytest.mark.parametrize("slow_years", [2.0, 6.0])
def test_the_pairing_run_stops_where_the_pairing_reads(slow_years):
    """The app's pairing run ends a month past the year it reads capability at;
    that is exact only while nothing in a draw's past depends on the horizon."""
    rng = np.random.default_rng(3)
    n = 200
    years = np.linspace(0, 20, 241)
    curve = (years, np.vstack([np.exp(-years / rng.uniform(1, 5)) for _ in range(n)]))
    kw = dict(n=n, onset_years=rng.uniform(0, 4, n), human_curve=curve,
              compute_rates=rng.uniform(0.5, 1.5, n), historical_compute_rate=1.0,
              coding_capability=6.0)
    full = tk.simulate(dict(years=10, compute_slow_years=slow_years), **kw)
    short = tk.simulate(dict(years=4 + 1 / 12, compute_slow_years=slow_years), **kw)
    k = len(short["workflow_progress"]["years"])
    np.testing.assert_array_equal(full["workflow_progress"]["years"][:k],
                                  short["workflow_progress"]["years"])
    np.testing.assert_array_equal(full["workflow_progress"]["capability_log"][:, :k],
                                  short["workflow_progress"]["capability_log"])


def test_a_judgment_cap_only_ever_slows_research():
    """Capping AI research judgment at a multiple of today's never speeds
    research, binds once judgment would pass it, and 0 is no cap."""
    onset = np.full(50, 0.5)
    base = dict(years=6, serial_speedup=0)
    free = tk.simulate(base, n=50, onset_years=onset)
    capped = tk.simulate(dict(base, judgment_cap=2.0), n=50, onset_years=onset)
    a = free["workflow_progress"]["capability_log"][:, -1]
    b = capped["workflow_progress"]["capability_log"][:, -1]
    assert (b <= a + 1e-9).all() and (b < a - 1e-3).any()
    np.testing.assert_allclose(
        tk.simulate(dict(base, judgment_cap=0.0), n=50, onset_years=onset)["software_log"],
        free["software_log"])


def test_elasticity_and_scale_dependence_share_one_factor():
    """At the default correlation, draws where labor stands in for compute
    have fewer scale-dependent gains; at 0 the two are independent, and the
    share's own spread is unchanged either way."""
    d = tk.simulate(dict(years=0.1), n=4000)["draws"]
    elasticity = 1 / (1 - d["substitution"])
    logit = np.log(d["scale_dependent"] / (1 - d["scale_dependent"]))
    assert np.corrcoef(np.log(elasticity), logit)[0, 1] < -0.3
    free = tk.simulate(dict(years=0.1, compute_bound_corr=0.0), n=4000)["draws"]
    logit0 = np.log(free["scale_dependent"] / (1 - free["scale_dependent"]))
    assert abs(np.corrcoef(np.log(1 / (1 - free["substitution"])), logit0)[0, 1]) < 0.1
    assert np.std(logit) == pytest.approx(np.std(logit0), rel=0.05)


def test_headcount_and_experiment_compute_hold_history_steady():
    """With AI frozen and compute at its historical rate, staff growth plus
    experiment compute's fitted share keep today's pace steady, as history
    had it; experiment compute slows with the frontier after the slowdown
    rather than stopping; and more hiring speeds research before RSI."""
    rate = np.full(200, np.log(3.1))
    frozen = dict(transfer=0, years=3, ceiling_high_oom=0.0, **tk.POINT_ESTIMATE)
    r = tk.simulate(frozen, n=200, compute_rates=rate, historical_compute_rate=np.log(3.1),
                    onset_years=np.full(200, np.inf))
    pace = r["workflow_progress"]["pace"] / r["workflow_progress"]["pace"][:, :1]
    np.testing.assert_allclose(pace[:, 1:13], 1.0, rtol=0.02)
    late = tk.simulate(dict(frozen, years=8), n=5, compute_rates=rate[:5],
                       historical_compute_rate=np.log(3.1), onset_years=np.full(5, np.inf))
    f = late["workflow_progress"]["pace_factors"]["compute"]
    years = late["workflow_progress"]["years"]
    after = (years > 5) & (years < 8)
    assert np.all(np.diff(f[0, after]) > 0)           # still growing after 2030
    # Staff add research before RSI and nothing once autopilot leaves people
    # no work.
    onset = np.full(50, 0.3)
    run = tk.simulate(dict(years=6), n=50, onset_years=onset)
    staff = run["workflow_progress"]["pace_factors"]["labor"]
    years = run["workflow_progress"]["years"]
    rsi = run["events"]["RSI"]
    assert np.isfinite(rsi).all()
    before = years[None, :] < rsi[:, None] - 0.1
    after = years[None, :] > rsi[:, None] + 0.1
    assert (staff[before & (years[None, :] > 0.5)] > 0).mean() > 0.9
    np.testing.assert_allclose(staff[after], 0.0, atol=1e-9)


def test_reallocation_follows_what_ai_changes():
    """Without AI transfer the split never moves, so the run matches a fixed
    split exactly; with AI labor abundant, compute shifts toward experiments
    when they complement labor and toward AI researchers when they substitute."""
    onset = np.full(50, 0.5)
    frozen = dict(years=4, transfer=0, **tk.POINT_ESTIMATE)
    a = tk.simulate(dict(frozen, reallocate_compute=1.0), n=50, onset_years=onset)
    b = tk.simulate(frozen, n=50, onset_years=onset)
    np.testing.assert_allclose(a["software_log"], b["software_log"])
    share0 = 1 - (tk.DEFAULTS["training_share"] + tk.DEFAULTS["experiment_share"]) / 100
    np.testing.assert_allclose(a["workflow_progress"]["agent_share"], share0)
    base = dict(years=4, reallocate_compute=1.0, **tk.POINT_ESTIMATE)
    comp = tk.simulate(dict(base, substitution=-0.5), n=50, onset_years=onset)
    subs = tk.simulate(dict(base, substitution=0.5), n=50, onset_years=onset)
    assert np.median(comp["workflow_progress"]["agent_share"][:, -1]) < share0
    assert np.median(subs["workflow_progress"]["agent_share"][:, -1]) > share0


def test_a_nearer_ceiling_comes_with_lower_returns():
    """At the default correlation, draws with higher r have farther ceilings;
    at 0 they are independent; the ceiling stays uniform over its range."""
    d = tk.simulate(dict(years=0.1), n=4000)["draws"]
    r = 0.5 / d["difficulty"]
    assert np.corrcoef(np.log(r), d["ceiling_oom"])[0, 1] > 0.3
    assert 6 <= d["ceiling_oom"].min() and d["ceiling_oom"].max() <= 16
    assert abs(np.median(d["ceiling_oom"]) - 11) < 0.5
    free = tk.simulate(dict(years=0.1, ceiling_returns_corr=0.0), n=4000)["draws"]
    assert abs(np.corrcoef(np.log(0.5 / free["difficulty"]), free["ceiling_oom"])[0, 1]) < 0.1


def test_workflow_halving_time_has_a_measurable_interpretation():
    """One halving time of capability progress halves human work above the floor."""
    starts = np.array([[.4, .3, .5]])
    human = tk.workflow_state(np.array([1.0]), np.array([1.0]), starts,
                              np.full((1, 3), 12.0), .02)
    np.testing.assert_allclose(human, .02 + (starts - .02) / 2)


def test_fast_feedback_precedes_successors_and_is_not_double_counted():
    p = dict(**tk.POINT_ESTIMATE, transfer=0, compute_growth=1, baseline_inputs=0, fast_share=25,
             fast_months=1, training_months=3, validation_months=1, years=.25)
    r = tk.simulate(p, n=1, onset_years=np.array([10.]))
    earlier = tk.simulate(dict(p, years=2/12), n=1, onset_years=np.array([10.]))
    assert r["deployed_software_log"][0] == 0
    # The first fast ship takes the fast share of what today's model does not
    # already carry: the backlog less its `_fast_shipped` share.
    full = dict(tk.DEFAULTS, **p)
    backlog = np.log(2) * 12 / full["software_months"] * full["pipeline_months"] / 12
    assert r["fast_software_log"][0] == pytest.approx(
        .25 * (earlier["software_log"][0] - tk._fast_shipped(full) * backlog), rel=1e-3)
    for share in [0, 25, 100]:
        r = tk.simulate(dict(p, fast_share=share, years=2), n=5)
        assert np.all(r["fast_software_log"] + r["deployed_software_log"] <= r["software_log"] + 1e-10)
        # At identical resources, splitting delivery paths cannot create an
        # apparent AI advantage when feedback is off.
        h = r["workflow_progress"]
        np.testing.assert_allclose(h["validated_log"], h["reference_log"], atol=1e-10)


def test_acceleration_can_arrive_without_autonomous_research():
    """Research can reach 2x its pace in draws that never reach RSI."""
    r = tk.simulate(dict(years=5, **tk.POINT_ESTIMATE, human_floor=6), n=1,
                    onset_years=np.array([20.]))
    assert np.isfinite(r["acceleration_events"]["2× research progress"][0])
    assert np.isinf(r["events"]["RSI"][0])


def test_rates_need_a_full_window_and_cumulative_progress_never_falls():
    r = tk.simulate(dict(years=2, **tk.POINT_ESTIMATE), n=3)
    h = r["workflow_progress"]
    early = h["years"] < .25 - 1e-12
    assert np.isnan(h["rate"][:, early]).all()
    assert np.isnan(h["rate_quantiles"][early]).all()
    assert np.isfinite(h["rate"][:, ~early]).all()
    assert np.all(np.diff(h["cumulative_quantiles"], axis=0) >= -1e-12)
    np.testing.assert_array_equal(h["cumulative_quantiles"][0], 0)


def test_ongoing_research_pace_does_not_wait_for_successor_deliveries():
    r = tk.simulate(dict(years=.5, **tk.POINT_ESTIMATE, baseline_inputs=0, fast_share=0,
                         training_months=12, validation_months=3, transfer=0,
                         compute_growth=1), n=2)
    h = r["workflow_progress"]
    np.testing.assert_array_equal(h["pace"][:, 0], 1)
    np.testing.assert_array_equal(h["reference_pace"][:, 0], 1)
    assert np.all(h["pace"] > 0)
    assert np.all(h["validated_baseline_months"] == 0)
    np.testing.assert_allclose(h["pace"], h["reference_pace"], rtol=1e-10)


def test_inherited_activity_informs_effort_without_a_second_compute_multiplier():
    p = dict(years=1, **tk.POINT_ESTIMATE, rsi_trend_weight=100)
    slow = tk.simulate(p, n=1, experiment_slopes=np.array([0.0]))
    fast = tk.simulate(p, n=1, experiment_slopes=np.array([np.log(16)]))
    assert fast["software_log"][0] > slow["software_log"][0]
    disabled = dict(p, rsi_trend_weight=0)
    a = tk.simulate(disabled, n=1)
    b = tk.simulate(disabled, n=1, experiment_slopes=np.array([np.log(16)]))
    np.testing.assert_array_equal(a["software_log"], b["software_log"])
    # Disabling additional AI feedback also disables proxy-driven feedback.
    a = tk.simulate(dict(p, transfer=0), n=1)
    b = tk.simulate(dict(p, transfer=0), n=1, experiment_slopes=np.array([np.log(16)]))
    np.testing.assert_array_equal(a["software_log"], b["software_log"])
    with pytest.raises(ValueError):
        tk.simulate(n=2, experiment_slopes=np.array([np.nan, 1.0]))


def test_calibration_removes_compute_and_uses_validated_evidence_when_supplied():
    pure_compute = tk.calibrate_feedback(2, 4, 2)
    assert pure_compute["resource_adjusted_growth"] == pytest.approx(1)
    assert pure_compute["quality_slope"] == 0
    a = tk.calibrate_feedback(2.2, 2, 2)
    worse_yield = tk.calibrate_feedback(2.2, 2, 2, yield_change=.5)
    assert worse_yield["quality_slope"] < a["quality_slope"]
    measured = tk.calibrate_feedback(100, 2, 2, validated_growth=2.2)
    assert measured["quality_slope"] == pytest.approx(a["quality_slope"])
    assert measured["basis"] == "validated progress"


def test_calibration_reads_coding_through_the_uplift_draws():
    """Given the window's Amdahl parts, the labor term is `coding_labor`'s
    averaged over the uplift draws: at uplift 1 the same as the
    automation-growth form; at a lower uplift less labor, so more is left to
    credit to judgment."""
    amdahl = (.8, .6, 30.0, 70.0)
    auto = (.8 + .2 / 30) / (.6 + .4 / 70)
    args = (2.2, 2, 4.5)
    kw = dict(coding_slope=1.0, substitution=-0.2)
    flat = tk.calibrate_feedback(*args, automation_growth=auto, **kw)
    one = tk.calibrate_feedback(*args, uplift=1.0, amdahl=amdahl, **kw)
    assert one["coding_factor"] == pytest.approx(flat["coding_factor"], rel=1e-12)
    draws = tk.uplift_draws(.5, tk.DEFAULTS["human_uplift_spread"])
    assert len(draws) == tk.UPLIFT_GRID and np.median(draws) == pytest.approx(.5)
    half = tk.calibrate_feedback(*args, uplift=draws, amdahl=amdahl, **kw)
    assert half["coding_factor"] < one["coding_factor"]
    assert half["quality_slope"] > one["quality_slope"]
    np.testing.assert_array_equal(tk.uplift_draws(1.0, 1.0), [1.0])


def test_matched_stage_fit_uses_hours_not_intervention_incidence():
    fit = tk.calibrate_workflow(10, 5, 2.55, 2, np.log(2), 1)
    assert fit["human_now"] == pytest.approx(25.5)
    assert fit["half_months"] == pytest.approx(12)
    with pytest.raises(ValueError):
        tk.calibrate_workflow(0, 0, 0, 2, 1, 1)
    with pytest.raises(ValueError):
        tk.calibrate_workflow(10, 2, 5, 2, 1, 1)


def test_resource_growth_alone_creates_no_compute_matched_advantage():
    """Faster progress from compute alone is matched by the same-compute
    reference. The post-RSI boost is AI's doing, which the reference never
    gets, so it is off here."""
    r = tk.simulate(dict(transfer=0, difficulty=0.0, compute_growth=5.0,
                         **tk.POINT_ESTIMATE, years=5, baseline_inputs=0,
                         rsi_compute_boost=1.0), n=1)
    assert r["progress_multiple"][0] > 1
    assert r["compute_matched_advantage"][0] == pytest.approx(1, rel=1e-4)


def test_rsi_outcomes_meet_the_human_hours_bar():
    """Every draw reaching RSI has research direction at or under its own bar there."""
    r = tk.simulate(n=100)
    observed = r["outcomes"]["RSI"]
    reached = np.isfinite(r["events"]["RSI"])
    assert reached.any()
    assert np.all(observed["human_direction"][reached]
                  <= r["draws"]["full_human"][reached] / 100)
    assert np.isnan(observed["human_direction"][~reached]).all()


def test_capability_paths_span_the_grid_and_rsi_waits_for_coding():
    """Each draw's capability path starts at zero, stays finite and never falls
    across the full grid, and RSI never precedes its coding date."""
    r = tk.simulate(dict(years=4), n=200)
    progress = r["workflow_progress"]
    capability = progress["capability_log"]
    assert capability.shape == (200, len(progress["years"]))
    assert progress["years"][-1] == 4
    np.testing.assert_array_equal(capability[:, 0], 0)
    assert np.isfinite(capability).all()
    assert np.all(np.diff(capability, axis=1) >= -1e-12)
    assert np.all(capability[:, -1] > 0)
    held = r["software_log"] < 1e6       # a runaway reaches RSI regardless
    assert held.mean() > 0.5
    assert np.all(r["events"]["RSI"][held] >= np.maximum(r["onset"], 0)[held])


def test_research_direction_waits_for_coding():
    """AI cannot direct research before it can code: until a draw's coding
    date its direction hours hold at the RSI bar, then fall past it."""
    bar = tk.DEFAULTS["full_human"] / 100
    fixed = dict(years=6, full_human_spread=1)
    early = tk.simulate(fixed, n=200, onset_years=np.zeros(200))
    late = tk.simulate(fixed, n=200, onset_years=np.full(200, 3.0))
    years = early["workflow_progress"]["years"]
    before = years < 3 - 1e-9
    low_early = early["workflow_progress"]["human_quantiles"][:, 0, 0]
    low_late = late["workflow_progress"]["human_quantiles"][:, 0, 0]
    assert (low_early[before] < bar - 1e-9).any()
    assert np.all(low_late[before] >= bar - 1e-12)
    assert (low_late[~before] < bar - 1e-9).any()


def test_cdf_and_quantile_keep_censored_draws():
    """Non-arrivals (+inf) stay in the denominator and can be the quantile."""
    assert tk.cdf([1, 2, np.inf, np.inf], [0, 1, 2, 20]).tolist() == [0, .25, .5, .5]
    assert tk.quantile([1, 2, np.inf, np.inf], .9) == np.inf
    assert tk.quantile([1, 2, 3], .5, horizon=1) == np.inf


def test_weekly_steps_converge_to_half_week_steps():
    """Milestones land on run, deployment and observation events, so the step
    cannot move them; the integrated software stock converges well inside the
    error a monthly step leaves (~2e-4)."""
    # Fixed cycles; the serial speed-up's own convergence is tested apart.
    p = dict(years=8, serial_speedup=0)
    weekly = tk.simulate(p, n=200)
    half_week = tk.simulate(p, n=200, step=1/104)
    # A runaway's date is the step its stock crosses the numerical ceiling,
    # so only draws that stay in range must agree exactly.
    held = (weekly["software_log"] < 1e6) & (half_week["software_log"] < 1e6)
    assert held.mean() > 0.5
    for name in tk.MILESTONES:
        np.testing.assert_array_equal(weekly["events"][name][held],
                                      half_week["events"][name][held])
    # Near a blow-up the stock is stiff; compare the ones well short of it.
    calm = held & (weekly["software_log"] < 1e3)
    np.testing.assert_allclose(weekly["software_log"][calm], half_week["software_log"][calm],
                               rtol=3e-5)


def test_serial_speedup_shortens_cycles_after_rsi_and_converges():
    """With the serial speed-up, runs and validation shorten once research
    outpaces today and autopilot takes verification, so capability gets ahead
    of fixed cycles; today's first run is unchanged; and the result settles as
    the step shrinks."""
    onset = np.full(100, 0.5)
    on = tk.simulate(dict(years=6), n=100, onset_years=onset)
    off = tk.simulate(dict(years=6, serial_speedup=0), n=100, onset_years=onset)
    first = lambda r: r["workflow_progress"]["capability_log"][:, 3]   # month 3
    np.testing.assert_allclose(first(on), first(off))
    # By year 4, before the software ceiling binds, most draws are ahead.
    j = int(np.searchsorted(on["workflow_progress"]["years"], 4.0))
    ahead = (on["workflow_progress"]["capability_log"][:, j]
             > off["workflow_progress"]["capability_log"][:, j])
    assert ahead.mean() > 0.6
    half = tk.simulate(dict(years=6), n=100, onset_years=onset, step=1/104)
    calm = on["software_log"] < 1e3
    np.testing.assert_allclose(on["software_log"][calm], half["software_log"][calm], rtol=2e-2)


def test_longer_validation_delays_milestones():
    # An early coding date, so RSI waits on research direction, not on coding.
    early = np.array([0.1])
    a = tk.simulate(dict(**tk.POINT_ESTIMATE, validation_months=0.5), n=1, onset_years=early)
    b = tk.simulate(dict(**tk.POINT_ESTIMATE, validation_months=3.0), n=1, onset_years=early)
    for name in tk.MILESTONES:
        assert b["events"][name][0] > a["events"][name][0]


@pytest.mark.parametrize("params", [
    {"training_share": 60, "experiment_share": 40},
    {"onset_low": 50, "onset_high": 10}, {"transfer": 101},
    {"software_months": 0}, {"compute_growth": float("nan")},
    {"seed": -1}, {"difficulty": -1}, {"parallelization": 0}, {"taste_slope": -1},
    {"human_direction": -1}, {"human_floor": 50}, {"half_direction": 0},
    {"full_human": 101}, {"fast_share": 101}, {"fast_months": 0},
    {"coding_today": 95}, {"rsi_trend_weight": 101},
])
def test_invalid_assumptions_rejected(params):
    with pytest.raises(ValueError):
        tk.simulate(params, n=1)


@pytest.mark.parametrize("params, names", [
    ({"ceiling_low_oom": 30, "ceiling_high_oom": 16}, "ceiling"),
    ({"substitution": 1.5}, "Substitution"),
    ({"ai_speed": 0.5}, "AI speed"),
    ({"judgment_drift": 400}, "Judgment drift"),
    ({"compute_bound_corr": 2}, "Correlations"),
    ({"scale_lag_oom": 0}, "Scale-dependent"),
])
def test_each_invalid_setting_names_itself(params, names):
    with pytest.raises(ValueError, match=names) as exc:
        tk.validate(params)
    others = {"ceiling", "Substitution", "AI speed", "Judgment drift", "Correlations",
              "Scale-dependent"} - {names}
    assert not any(o in str(exc.value) for o in others)


def test_pace_factors_multiply_back_to_the_pace():
    """Resources x judgment / difficulty is the recorded pace, month by month."""
    r = tk.simulate(n=200, onset_years=np.full(200, 1.0))
    p = r["workflow_progress"]
    f = p["pace_factors"]
    log_rebuilt = f["resources"] + f["judgment"] - f["difficulty"]
    # The pace itself is capped at exp(700); a runaway's factors overflow.
    ok = np.isfinite(log_rebuilt) & (log_rebuilt < 699)
    assert ok.mean() > 0.6
    np.testing.assert_allclose(np.exp(log_rebuilt[ok]), p["pace"][ok], rtol=1e-6)
    # Labor and compute split exactly into compute, human labor and AI help.
    np.testing.assert_allclose(f["compute"] + f["labor"] + f["ai"], f["resources"], atol=1e-9)
    # With no AI transfer, AI help never moves.
    r0 = tk.simulate(dict(transfer=0, years=4), n=50, onset_years=np.full(50, 1.0))
    ai = r0["workflow_progress"]["pace_factors"]["ai"]
    np.testing.assert_allclose(ai, ai[:, :1].repeat(ai.shape[1], axis=1), atol=1e-9)


def test_ai_judgment_only_counts_where_ai_directs_research():
    """With people directing all research, AI judgment changes nothing; with a
    zero transfer, neither does any judgment elasticity."""
    base = dict(**tk.POINT_ESTIMATE, years=3, transfer=100)
    human_led = dict(base, human_direction=100.0, human_floor=100.0,
                     human_experiments=100.0, human_verification=100.0)
    a = tk.simulate(dict(human_led, taste_slope=0.2), n=1)
    b = tk.simulate(dict(human_led, taste_slope=2.0), n=1)
    np.testing.assert_allclose(a["software_log"], b["software_log"])
    e = tk.simulate(dict(base, taste_slope=2.0), n=1)
    f = tk.simulate(dict(base, taste_slope=0.2), n=1)
    assert e["software_log"][0] > f["software_log"][0]


def test_delegation_follows_judgment():
    """Direction is handed over J^k times as fast, J being AI judgment over
    today's AI's: RSI comes sooner the more delegation tracks judgment, and
    with no judgment gain (or no transfer) the link moves nothing."""
    base = dict(**tk.POINT_ESTIMATE, years=6, taste_slope=0.6)
    onset = np.full(1, 0.0)
    rsi = lambda **kw: tk.simulate(dict(base, **kw), n=1, onset_years=onset)["events"]["RSI"][0]
    off, half, full = rsi(direction_adoption=0.0), rsi(), rsi(direction_adoption=1.0)
    assert np.isfinite(off) and full < half < off
    for flat in (dict(taste_slope=0.0), dict(transfer=0)):
        a = tk.simulate(dict(base, direction_adoption=0.0, **flat), n=1, onset_years=onset)
        b = tk.simulate(dict(base, direction_adoption=1.0, **flat), n=1, onset_years=onset)
        np.testing.assert_allclose(a["software_log"], b["software_log"])
        assert a["events"]["RSI"][0] == b["events"]["RSI"][0]


def test_judgment_today_only_changes_what_handing_direction_over_buys():
    """Quality is normalized to 1 today, so AI judgment's level against people's
    moves nothing while the human share of direction holds; once direction is
    handed over, a higher level buys more research and a lower one less."""
    base = dict(**tk.POINT_ESTIMATE, years=3, taste_slope=0.0, transfer=100)
    held = dict(base, human_floor=100.0, human_direction=100.0,
                human_experiments=100.0, human_verification=100.0)
    a = tk.simulate(dict(held, judgment_today=0.5), n=1)
    b = tk.simulate(dict(held, judgment_today=2.0), n=1)
    np.testing.assert_allclose(a["software_log"], b["software_log"])
    level = lambda v: tk.simulate(dict(base, judgment_today=v), n=1)["software_log"][0]
    assert level(0.5) < level(1.0) < level(2.0)


def test_judgment_drift_bends_the_judgment_rate_per_10x():
    """Zero drift is a constant elasticity; drift d multiplies the elasticity by
    (1 + d) per 10x of capability, so the gain's slope at 10x is slope * (1 + d)."""
    e = np.linspace(0, 6, 7)
    np.testing.assert_allclose(tk.judgment_gain_log(e, 0.3, 0.0), 0.3 * e)
    up, down = tk.judgment_gain_log(e, 0.3, 0.5), tk.judgment_gain_log(e, 0.3, -0.5)
    assert np.all(up[1:] > 0.3 * e[1:]) and np.all(down[1:] < 0.3 * e[1:])
    h = 1e-6
    slope_at_10x = (tk.judgment_gain_log(np.log(10) + h, 0.3, 0.5)
                    - tk.judgment_gain_log(np.log(10), 0.3, 0.5)) / h
    assert slope_at_10x == pytest.approx(0.45, rel=1e-4)



def test_point_estimate_draws_the_settings_themselves():
    """With every spread at zero each draw uses the settings; by default r,
    judgment, its drift and rho each vary per draw."""
    p = dict(years=0.1, taste_slope=0.3, judgment_drift=10.0, substitution=-0.5)
    point = tk.simulate(dict(p, **tk.POINT_ESTIMATE), n=50)["draws"]
    np.testing.assert_allclose(point["taste_slope"], 0.3)
    np.testing.assert_allclose(point["difficulty"], tk.DEFAULTS["difficulty"])
    np.testing.assert_allclose(point["judgment_drift"], 0.1)
    np.testing.assert_allclose(point["substitution"], -0.5)
    on = dict(speed_slope=0.44, exp_software=0.5, general_speedup=0.3)
    point = tk.simulate(dict(p, **on, **tk.POINT_ESTIMATE), n=50)["draws"]
    np.testing.assert_allclose(point["general_speedup"], 0.3)
    np.testing.assert_allclose(point["speed_slope"], 0.44)
    np.testing.assert_allclose(point["exp_software"], 0.5)
    spread = tk.simulate(dict(p, scale_dependent=50.0, frozen_pace_low=0.46, **on), n=50)["draws"]
    assert all(np.ptp(v) > 0 for v in spread.values())
    # rho stays inside the range `validate` accepts.
    assert (spread["substitution"] >= -5).all() and (spread["substitution"] <= 0.9).all()


def test_the_spreads_leave_a_runaway_possible_not_certain():
    """At the app's measured judgment elasticity (~0.28), some draws run away
    and most do not; at point estimates none does."""
    p = dict(taste_slope=0.28, years=5, ceiling_high_oom=0.0)
    runaway = lambda r: np.mean(r["software_log"] >= 1e6 - 1)
    assert 0.02 < runaway(tk.simulate(p, n=400)) < 0.6
    assert runaway(tk.simulate(dict(p, **tk.POINT_ESTIMATE), n=400)) == 0


def test_the_software_ceiling_holds_every_draw_below_its_limit():
    """Returns to research fall linearly to 0 at each draw's ceiling: no draw
    runs away, each stays under its own limit, and the closed form is the
    integral of dS/dt = A (1 - S/C)^k. Without one, the same draws run away."""
    p = dict(taste_slope=0.28, years=10)
    r = tk.simulate(p, n=400)
    limit = r["draws"]["ceiling_oom"] * np.log(10)
    assert not np.isfinite(r["stopped_at"]).any()              # nothing diverges
    # The stock also holds today's backlog, about a year's progress at most.
    assert np.all(r["software_log"] < limit + 1.5)
    assert 6 <= r["draws"]["ceiling_oom"].min() and r["draws"]["ceiling_oom"].max() <= 16
    off = tk.simulate(dict(p, ceiling_high_oom=0.0), n=400)
    assert np.mean(off["software_log"] >= 1e6 - 1) > 0.02
    # Closed form against a fine Euler integration of the same equation.
    a, k, c = 3.0, 4.0, 10.0
    s, dt = 0.0, 1e-5
    for _ in range(100000):
        s += a * (1 - s / c) ** k * dt
    exact = -c * np.expm1(tk.ceiling_step(np.array(0.0), np.log(a * 1.0), k, c))
    assert float(exact) == pytest.approx(s, rel=1e-4)


def test_compute_slows_to_its_late_rate_from_the_slowdown_date():
    """`grown` integrates the two-rate path exactly, and keeping 100% of the
    growth reproduces the single rate."""
    r, late, at = np.array([1.1]), np.array([0.55]), 2.0
    s = np.linspace(0, 5, 200001)
    level = np.exp(tk.log_level(s, r[0], late[0], at))
    assert tk.grown(5.0, r, late, at)[0] == pytest.approx(np.trapezoid(level, s), rel=1e-6)
    assert tk.grown(5.0, r, r, at)[0] == pytest.approx(np.expm1(5.5) / 1.1)
    base = dict(**tk.POINT_ESTIMATE, years=6, compute_slow_years=2.0)
    kept = tk.simulate(dict(base, compute_slowdown=100), n=1)
    never = tk.simulate(dict(base, compute_slow_years=50.0), n=1)
    slowed = tk.simulate(dict(base, compute_slowdown=50), n=1)
    np.testing.assert_allclose(kept["budget"], never["budget"])
    np.testing.assert_allclose(kept["software_log"], never["software_log"])
    assert slowed["budget"][0] < kept["budget"][0]
    assert slowed["software_log"][0] < kept["software_log"][0]


def test_a_model_at_the_coding_capability_has_automated_coding():
    """RSI waits for coding, but coding counts as automated once a deployed
    model reaches `coding_capability`, even with no inherited date."""
    p = dict(**tk.POINT_ESTIMATE, years=8)
    never = tk.simulate(p, n=1, onset_years=np.array([np.inf]))
    assert np.isinf(never["events"]["RSI"][0]) and np.isinf(never["coding_at"][0])
    early = tk.simulate(p, n=1, onset_years=np.array([np.inf]), coding_capability=1.0)
    assert np.isfinite(early["coding_at"][0])
    assert early["events"]["RSI"][0] >= early["coding_at"][0]
    assert np.isinf(early["onset"][0])           # the inherited date is kept as given


# ── Followers: a country behind the frontier (`simulate(follower=...)`) ──

def _leader_and_follower(n=40, years=6, gap=14.0, **follower):
    """A leader run and the follower dict a country `gap` ECI behind it
    needs, at the app's ECI weights (2.7 / 13.5 per unit log compute /
    software, ~22 ECI a year today)."""
    params = dict(years=years, seed=5)
    lead = tk.simulate(params, n=n)
    wp = lead["workflow_progress"]
    grid = wp["years"]
    wc, ws, now = 2.7, 13.5, 176.0
    eci = now + wc * (wp["capability_log"] - wp["software_realized_log"]) \
        + ws * wp["software_realized_log"]
    soft = ws * wp["software_realized_log"]
    fol = dict(years=grid, eci=np.maximum.accumulate(eci, axis=1),
               capability=wp["capability_log"], rate=lead["capability_rate"], ppy=22.0,
               teacher=eci, software_eci=soft, software_ppy=19.0,
               eci_now=np.full(n, now - gap), weights=(4.8, ws),
               distill=0.6, leak=0.2, theft=0.0, absorb=1.0)
    fol.update(follower)
    return params, lead, eci, fol


def _follow(params, lead, eci, fol, n=40, **kw):
    coder = np.where(np.isfinite(lead["coding_at"]),
                     np.array([np.interp(c, fol["years"], row) if np.isfinite(c) else 250.0
                               for c, row in zip(lead["coding_at"], eci)]), 250.0)
    args = dict(onset_years=np.full(n, np.inf), software_scale=np.full(n, 0.15),
                coding_capability=np.maximum(coder - fol["eci_now"], 0.1),
                coding_weights=fol["weights"], follower=fol)
    args.update(kw)
    return tk.simulate(params, n=n, **args)


def test_defaults_are_unchanged_by_the_follower_inputs():
    """Experiment compute growing with the frontier on its own history, and a
    software scale of 1, reproduce the plain run."""
    params = dict(years=4, seed=2)
    plain = tk.simulate(params, n=30)
    rate = plain["compute"]["rate"]
    same = tk.simulate(params, n=30, compute_rates=rate, experiment_rates=rate,
                       software_scale=np.ones(30))
    again = tk.simulate(params, n=30, compute_rates=rate)
    np.testing.assert_allclose(same["workflow_progress"]["capability_log"],
                               again["workflow_progress"]["capability_log"], rtol=1e-9)
    assert plain["workflow_progress"]["follow_eci"] == {}


def test_workflow_hours_run_back_up_below_todays_capability():
    """Behind today's capability, hours rise at each stage's halving time, to
    at most all of them; at or past it they are the forward curve's."""
    starts = np.array([[0.6, 0.4, 0.2]])
    halves = np.array([[12.0, 6.0, 3.0]])
    back = tk.workflow_state(np.array([-0.25]), 1.0, starts, halves, 0.0, backward=True)
    np.testing.assert_allclose(back, [[0.6 * 2 ** 0.25, 0.4 * 2 ** 0.5, 0.4]])
    far = tk.workflow_state(np.array([-1.0]), 1.0, starts, halves, 0.0, backward=True)
    np.testing.assert_allclose(far, [[1.0, 1.0, 1.0]])
    for cap in (0.0, 0.7):
        np.testing.assert_allclose(
            tk.workflow_state(np.array([cap]), 1.0, starts, halves, 0.0, backward=True),
            tk.workflow_state(np.array([cap]), 1.0, starts, halves, 0.0))


def test_a_follower_at_the_leaders_level_starts_with_its_hours():
    """Hours are read by ECI: a follower level with the leader today starts
    with the leader's hours; one behind starts with more."""
    params, lead, eci, fol = _leader_and_follower(gap=0.0)
    level = _follow(params, lead, eci, fol)
    np.testing.assert_allclose(level["outcomes"]["Today"]["human_direction"],
                               lead["outcomes"]["Today"]["human_direction"], rtol=1e-6)
    params, lead, eci, fol = _leader_and_follower(gap=14.0)
    behind = _follow(params, lead, eci, fol)
    assert np.all(behind["outcomes"]["Today"]["human_experiments"]
                  > lead["outcomes"]["Today"]["human_experiments"])


def test_follower_inflow_tracks_its_channels_and_never_passes_the_leader():
    """Each channel's cumulative ECI is kept; with no channels there is none;
    copying never closes more than the gap to the leader's frontier (its own
    compute and research still can carry it past)."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    none = _follow(params, lead, eci, fol)
    assert all(np.all(v == 0) for v in none["workflow_progress"]["follow_eci"].values())
    params, lead, eci, fol = _leader_and_follower(distill=50.0, leak=1.0, theft=1.0)
    fast = _follow(params, lead, eci, fol, software_scale=np.full(40, 1e-3))
    wp = fast["workflow_progress"]
    flows = wp["follow_eci"]
    assert set(flows) == set(tk.FOLLOW_CHANNELS)
    assert all(np.all(np.diff(v, axis=1) >= -1e-9) for v in flows.values())
    copied = sum(flows.values())
    assert np.all(copied <= eci - fol["eci_now"][:, None] + 1e-6)
    assert np.all(copied[:, -1] > 0.5 * (eci[:, 0] - fol["eci_now"]))


def test_more_copying_brings_a_follower_sooner():
    """Distillation and leaked software only ever speed a follower."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    alone = _follow(params, lead, eci, fol)
    params, lead, eci, fol = _leader_and_follower(distill=0.6, leak=0.2)
    helped = _follow(params, lead, eci, fol)
    a, h = alone["events"]["RSI"], helped["events"]["RSI"]
    assert np.all(np.where(np.isfinite(h), h, 1e9) <= np.where(np.isfinite(a), a, 1e9) + 1e-9)
    assert np.median(np.where(np.isfinite(h), h, 99)) < np.median(np.where(np.isfinite(a), a, 99))


def test_distill_and_leak_may_differ_by_draw():
    """A share per draw runs each draw at its own: draws given the scalar
    shares match the scalar run, and doubled ones copy more."""
    params, lead, eci, fol = _leader_and_follower()
    flat = _follow(params, lead, eci, fol)["workflow_progress"]["follow_eci"]
    twice = np.where(np.arange(40) < 20, 1.0, 2.0)
    params, lead, eci, fol = _leader_and_follower(distill=0.6 * twice, leak=0.2 * twice)
    each = _follow(params, lead, eci, fol)["workflow_progress"]["follow_eci"]
    for ch in ("distillation", "leak"):
        np.testing.assert_allclose(each[ch][:20], flat[ch][:20], rtol=1e-9)
    # A year in: later, a draw that copied faster has less gap left to copy.
    for ch in ("distillation", "leak"):
        assert np.median(each[ch][20:, 12]) > np.median(flat[ch][20:, 12])


def test_a_cut_to_experiment_compute_slows_a_follower_whose_share_is_zero():
    """An experiment path equal to the constant rates changes nothing; one cut
    below them slows every scenario, a slow follower's zero fitted share included."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    params, n = dict(params, compute_slowdown=100), len(eci)   # no slowdown in the path
    rates, grid = np.full(n, 0.8), np.linspace(0, params["years"], 73)
    level = rates[:, None] * grid[None, :]

    def gained(cut=None):
        path = None if cut is None else (grid, level + cut * np.minimum(grid, 2.0) / 2)
        r = tk.simulate(params, n=n, onset_years=np.full(n, np.inf),
                        software_scale=np.full(n, 0.05), coding_capability=np.full(n, 230.0),
                        coding_weights=fol["weights"], follower=fol, experiment_rates=rates,
                        historical_experiment_rate=1.2, experiment_path=path)
        return r["workflow_progress"]["software_realized_log"][:, -1]
    free = gained()
    assert np.allclose(gained(0.0), free, rtol=1e-6)
    cut, climbing = gained(-1.5), free < 20           # the rest end at the ceiling
    assert np.all(cut <= free + 1e-3) and climbing.mean() > 0.5
    assert np.all(cut[climbing] < free[climbing] - 1e-6)


def test_a_follower_needs_its_inputs():
    params, lead, eci, fol = _leader_and_follower()
    with pytest.raises(ValueError, match="needs"):
        _follow(params, lead, eci, {k: v for k, v in fol.items() if k != "teacher"})
    with pytest.raises(ValueError, match="coding is automated"):
        _follow(params, lead, eci, fol, coding_capability=None)


def test_a_compute_path_reproduces_constant_growth():
    """A log-compute path rising at each draw's constant rate runs as those
    rates do (with no slowdown, which a path carries itself)."""
    params = dict(years=4, seed=3, compute_slowdown=100.0)
    rates = np.full(20, np.log(2.5))
    grid = np.linspace(0, 4, 49)
    plain = tk.simulate(params, n=20, compute_rates=rates)
    path = tk.simulate(params, n=20, compute_rates=rates,
                       compute_path=(grid, rates[:, None] * grid[None, :]))
    # The path integrates the training budget at each step's midpoint, the
    # rates exactly; runaways amplify that, so compare the median scenario.
    np.testing.assert_allclose(np.median(path["workflow_progress"]["capability_log"], axis=0),
                               np.median(plain["workflow_progress"]["capability_log"], axis=0),
                               rtol=0.01, atol=0.05)


def test_a_flat_compute_path_stays_flat_under_the_rsi_boost():
    """The post-RSI boost scales the path's own growth, so a frozen
    `compute_path` stays frozen after RSI however large the boost."""
    params = dict(tk.POINT_ESTIMATE, years=6, rsi_compute_boost=3.0,
                  rsi_compute_delay=0.0, rsi_compute_ramp=0.0)
    grid = np.linspace(0, 6, 73)
    run = tk.simulate(params, n=3, onset_years=np.array([0.5, 1.0, 2.0]),
                      compute_path=(grid, np.zeros((3, len(grid)))))
    assert np.isfinite(run["events"]["RSI"]).all()
    np.testing.assert_allclose(run["workflow_progress"]["compute_log"], 0.0, atol=1e-12)


def test_a_compute_cut_run_stopped_early_is_the_longer_run_so_far():
    """Under a cut compute falls, and the record `pays_off` searches as sorted
    keeps the highest compute so far: a run stopped at 3 years is then the
    6-year run's first 3, as an uncut one is."""
    n, grid = 40, np.linspace(0, 6, 577)
    kw = dict(n=n, onset_years=np.linspace(0.5, 8, n), compute_rates=np.full(n, np.log(2.5)),
              experiment_slopes=np.full(n, 1.0),
              compute_cut=(grid, np.log(6.0) * np.clip((grid - 0.5) * 12, 0, 1)))
    long, short = (tk.simulate(dict(tk.POINT_ESTIMATE, years=y), **kw)["workflow_progress"]
                   for y in (6, 3))
    k = len(short["years"])
    np.testing.assert_array_equal(long["years"][:k], short["years"])
    for key in ("capability_log", "software_realized_log", "pace"):
        np.testing.assert_array_equal(long[key][:, :k], short[key])


def test_a_compute_cut_by_use_moves_only_that_use():
    """`compute_cut` by use: three equal paths are the single cut exactly; a
    training-only cut lowers the reported (training) compute and leaves the
    research pace alone until a smaller model ships, an experiments-only cut
    the reverse; and compute moved from training to experiments (a negative
    entry) lifts the pace above the training cut alone."""
    params = dict(tk.POINT_ESTIMATE, years=4)
    n, grid = 6, np.linspace(0, 4, 385)
    kw = dict(n=n, onset_years=np.full(n, 3.0), compute_rates=np.full(n, np.log(2.5)))
    step = np.log(4.0) * np.clip((grid - 1.0) * 12, 0, 1)

    def run(training=0.0, experiments=0.0, agents=0.0):
        logs = {"training": training * step, "experiments": experiments * step,
                "agents": agents * step}
        return tk.simulate(params, compute_cut=(grid, logs), **kw)["workflow_progress"]
    plain = tk.simulate(params, **kw)["workflow_progress"]
    whole = tk.simulate(params, compute_cut=(grid, step), **kw)["workflow_progress"]
    same = run(1, 1, 1)
    for key in ("capability_log", "compute_log", "pace"):
        np.testing.assert_array_equal(same[key], whole[key])
    k = int(np.searchsorted(plain["years"], 1.2))
    train, exps, moved = run(training=1), run(experiments=1), run(1, -0.5)
    np.testing.assert_allclose((plain["compute_log"] - train["compute_log"])[:, k], np.log(4.0))
    # Before the next model ships, smaller training runs have not reached research.
    early = int(np.searchsorted(plain["years"], 1.05))
    np.testing.assert_allclose(train["pace"][:, early], plain["pace"][:, early], rtol=1e-6)
    np.testing.assert_allclose(exps["compute_log"][:, k], plain["compute_log"][:, k])
    assert np.all(whole["pace"][:, k] < exps["pace"][:, k])
    assert np.all(exps["pace"][:, k] < plain["pace"][:, k])
    assert np.all(moved["pace"][:, early] > plain["pace"][:, early])
    assert np.all(moved["pace"][:, k] > train["pace"][:, k])
    assert np.all(train["capability_log"][:, -1] < plain["capability_log"][:, -1])
    with pytest.raises(ValueError, match="by use"):
        tk.simulate(params, compute_cut=(grid, {"training": step}), **kw)


def test_a_research_pause_holds_the_software_stock_while_compute_grows():
    """`research_pause` = (start[, end]): the software stock holds from `start`
    while compute keeps growing, so capability still rises (on training
    compute) but less than without it, and research resumes at the end."""
    # No RSI compute boost: a pause can move RSI, and the boost with it.
    params = dict(tk.POINT_ESTIMATE, years=5, rsi_compute_boost=1.0)
    n = 6
    kw = dict(n=n, onset_years=np.full(n, 1.5), compute_rates=np.full(n, np.log(2.5)),
              experiment_slopes=np.full(n, 1.0))
    plain = tk.simulate(params, **kw)
    first_year = tk.simulate(dict(params, years=1), **kw)["software_log"]
    for_good = tk.simulate(params, research_pause=(1.0,), **kw)
    np.testing.assert_allclose(for_good["software_log"], first_year, rtol=1e-6)
    # An idea from abroad due inside the pause waits for it to end.
    abroad = (np.full((n, 1), 1.5), np.full((n, 1), 1.0))
    held = tk.simulate(params, research_pause=(1.0,), inbound=abroad, **kw)
    np.testing.assert_allclose(held["software_log"], first_year, rtol=1e-6)
    ended = tk.simulate(params, research_pause=(1.0, 2.0), **kw)
    assert np.all(ended["software_log"] > first_year)
    assert np.all(ended["software_log"] < plain["software_log"])
    wp, wq = for_good["workflow_progress"], plain["workflow_progress"]
    np.testing.assert_allclose(wp["compute_log"], wq["compute_log"], atol=1e-3)
    assert np.all(wp["capability_log"][:, -1] < wq["capability_log"][:, -1])
    assert np.all(wp["capability_log"][:, -1] > wp["capability_log"][:, 24])
    with pytest.raises(ValueError):
        tk.simulate(params, research_pause=(2.0, 1.0), **kw)


def test_training_runs_keep_full_length_through_a_research_pause():
    """A research pause finds no algorithms, so runs are not cut short to catch
    them: the compute part of capability (capability less realized software)
    grows with at least half of log compute over the pause."""
    np.random.seed(0)
    r = tk.simulate(n=100, research_pause=(0.67, 2.67))
    wp = r["workflow_progress"]
    a, b = (np.argmin(abs(wp["years"] - x)) for x in (1.0, 2.5))
    part = wp["capability_log"] - wp["software_realized_log"]
    assert np.median(part[:, b] - part[:, a]) > 0.5 * np.median(
        wp["compute_log"][:, b] - wp["compute_log"][:, a])


def test_a_compute_freeze_holds_every_use_and_never_catches_up():
    """`compute_freeze` = (start[, end]): compute holds at its level at
    `start`, then grows from there at its own rate, a year behind for a
    year's freeze; with a `train_hold` inside it training is not cut twice."""
    params = dict(tk.POINT_ESTIMATE, years=5, rsi_compute_boost=1.0, compute_slowdown=100)
    n, rate = 6, np.log(2.5)
    kw = dict(n=n, onset_years=np.full(n, 1.5), compute_rates=np.full(n, rate),
              experiment_slopes=np.full(n, 1.0))
    plain = tk.simulate(params, **kw)["workflow_progress"]
    froze = tk.simulate(params, compute_freeze=(1.0, 2.0), **kw)["workflow_progress"]
    yr = froze["years"]
    inside = (yr >= 1.0 + 1 / 48) & (yr < 2.0)
    late = yr >= 2.0 + 1 / 48
    np.testing.assert_allclose(froze["compute_log"][:, inside], rate * 1.0, atol=0.02)
    np.testing.assert_allclose(froze["compute_log"][:, late], np.broadcast_to(rate * (yr[late] - 1.0), (n, late.sum())),
                               atol=0.02)
    assert np.all(froze["capability_log"][:, -1] < plain["capability_log"][:, -1])
    both = tk.simulate(params, compute_freeze=(1.0, 2.0), train_hold=(1.5, 2.5),
                       **kw)["workflow_progress"]
    mid = (yr >= 1.5 + 1 / 48) & (yr < 2.0)
    np.testing.assert_allclose(both["compute_log"][:, mid], rate * 1.0, atol=0.02)
    with pytest.raises(ValueError):
        tk.simulate(params, compute_freeze=(2.0, 1.0), **kw)


def test_a_training_hold_freezes_training_compute_alone():
    """`train_hold` = (start[, end]): training compute stays at its level at
    `start` (the reported compute is flat from there) while agents and
    experiments keep theirs, so it is the by-use cut of the frontier's rise
    since `start`; it lowers capability, hands the level back when it ends, adds to a
    `compute_cut`, and a run stopped early is the longer run so far."""
    # No compute slowdown, so the frontier's rise is the rate's.
    params = dict(tk.POINT_ESTIMATE, years=5, rsi_compute_boost=1.0, compute_slowdown=100)
    n, rate = 6, np.log(2.5)
    kw = dict(n=n, onset_years=np.full(n, 1.5), compute_rates=np.full(n, rate),
              experiment_slopes=np.full(n, 1.0))
    plain = tk.simulate(params, **kw)
    held = tk.simulate(params, train_hold=(1.0,), **kw)
    wp, yr = held["workflow_progress"], held["workflow_progress"]["years"]
    after = yr >= 1.0 + 1 / 48
    np.testing.assert_allclose(wp["compute_log"][:, after], rate * 1.0, atol=0.02)
    np.testing.assert_allclose(wp["compute_log"][:, yr < 1.0],
                               plain["workflow_progress"]["compute_log"][:, yr < 1.0])
    assert np.all(wp["capability_log"][:, -1] < plain["workflow_progress"]["capability_log"][:, -1])
    grid = np.arange(int(np.ceil(5 * 96)) + 2) / 96
    rise = np.where(grid >= 1.0, rate * (grid - 1.0), 0.0)
    by_use = tk.simulate(params, compute_cut=(grid, {
        "training": rise, "agents": 0 * grid, "experiments": 0 * grid}), **kw)
    np.testing.assert_allclose(wp["capability_log"],
                               by_use["workflow_progress"]["capability_log"])
    ended = tk.simulate(params, train_hold=(1.0, 2.0), **kw)["workflow_progress"]
    late = yr >= 2.0 + 1 / 48
    np.testing.assert_allclose(ended["compute_log"][:, late],
                               plain["workflow_progress"]["compute_log"][:, late])
    both = tk.simulate(params, train_hold=(1.0,), compute_cut=(grid, np.log(2.0) * (grid >= 0.5)),
                       **kw)["workflow_progress"]
    np.testing.assert_allclose(both["compute_log"][:, after], rate - np.log(2.0), atol=0.02)
    short = tk.simulate(dict(params, years=3), train_hold=(1.0,), **kw)["workflow_progress"]
    m = len(short["years"])
    np.testing.assert_allclose(short["capability_log"], wp["capability_log"][:, :m])
    with pytest.raises(ValueError):
        tk.simulate(params, train_hold=(2.0, 1.0), **kw)


def test_a_compute_cut_reaches_every_research_input_and_ends_without_a_boost():
    """`compute_cut` takes its log off training, agent and experiment compute
    (the reported compute falls by it, the research pace by the cut to the
    parallelization power, trend proxy included), a zero
    cut changes nothing, and a cut that ends hands back the uncut level, no
    higher, after RSI as before it."""
    # Full human uplift, so the ended cut's RSI lands on the uncut date below.
    params = dict(tk.POINT_ESTIMATE, years=5, rsi_compute_boost=3.0, human_uplift=1.0)
    n, grid = 6, np.linspace(0, 5, 481)
    kw = dict(n=n, onset_years=np.full(n, 1.5), compute_rates=np.full(n, np.log(2.5)),
              experiment_slopes=np.full(n, 1.0))
    step = np.log(6.0) * np.clip((grid - 1.0) * 12, 0, 1)
    plain = tk.simulate(params, **kw)
    zero = tk.simulate(params, compute_cut=(grid, 0 * grid), **kw)
    cut = tk.simulate(params, compute_cut=(grid, step), **kw)
    ended = tk.simulate(params, compute_cut=(grid, step * (1 - np.clip((grid - 2.0) * 12, 0, 1))),
                        **kw)
    wp = [r["workflow_progress"] for r in (plain, zero, cut, ended)]
    for key in ("capability_log", "compute_log", "pace"):
        np.testing.assert_array_equal(wp[1][key], wp[0][key])
    years = wp[0]["years"]
    k = int(np.searchsorted(years, 1.25))
    np.testing.assert_allclose((wp[0]["compute_log"] - wp[2]["compute_log"])[:, k], np.log(6.0))
    # Labor and experiments both lose 6^parallelization, so their CES does.
    drop = np.log(wp[2]["pace"][:, k] / wp[0]["pace"][:, k])
    np.testing.assert_allclose(drop, -plain["params"]["parallelization"] * np.log(6.0),
                               atol=0.05)
    assert np.all(wp[2]["capability_log"][:, -1] < wp[0]["capability_log"][:, -1])
    with pytest.raises(ValueError, match="log reduction"):
        tk.simulate(params, compute_cut=(grid, -step), **kw)
    # Ended: RSI on the same date here, so the same boost over the same
    # compute growth, and the uncut level again (to the steps' timing).
    late = years > 2.2
    np.testing.assert_array_equal(ended["events"]["RSI"], plain["events"]["RSI"])
    assert np.isfinite(ended["events"]["RSI"]).all()
    np.testing.assert_allclose(wp[3]["compute_log"][:, late], wp[0]["compute_log"][:, late],
                               atol=1e-3)
    final = [np.median(w["capability_log"][:, -1]) for w in wp]
    assert final[2] < final[3] - 2 and abs(final[3] - final[0]) < 1


def test_a_leak_cut_fades_over_the_absorption_window():
    """Cutting the leak today stops ideas leaving the leader from today: those
    already on their way keep arriving, spread over the absorption years, so
    the leak fades rather than stops; with no cut it keeps flowing."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.3, absorb=1.0)
    grid = fol["years"]
    flows = {}
    for label, keep in (("cut", 0.0), ("open", 1.0)):
        run = _follow(params, lead, eci, dict(fol, leak_scale=np.full(len(grid), keep),
                                              trained=eci))
        flows[label] = np.median(run["workflow_progress"]["follow_eci"]["leak"], axis=0)
    at = lambda v, t: np.interp(t, grid, v)
    cut, open_ = flows["cut"], flows["open"]
    assert at(cut, 0.25) > 0                                   # still arriving
    assert at(cut, 0.5) - at(cut, 0.25) < at(cut, 0.25)        # but fading
    assert at(cut, 3.0) - at(cut, 1.5) < 1e-6                  # gone after the window
    assert at(open_, 3.0) - at(open_, 1.5) > 0.5


def test_weight_theft_lifts_a_follower_to_the_trained_leader():
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    run = _follow(params, lead, eci, dict(fol, trained=eci, weight_theft=(0.5, False)))
    wp = run["workflow_progress"]
    stolen = wp["follow_eci"]["weights"]
    k = np.searchsorted(fol["years"], 0.6)
    assert np.all(stolen[:, :np.searchsorted(fol["years"], 0.4)] == 0)
    level = fol["eci_now"][:, None] + fol["weights"][0] * (
        wp["capability_log"] - wp["software_realized_log"]) + fol["weights"][1] * wp["software_realized_log"]
    before = np.searchsorted(fol["years"], 0.4)
    # Just after, within the US's month of climb since; before, the full gap.
    assert np.median(eci[:, k] - level[:, k]) < 2.5
    assert np.median(eci[:, before] - level[:, before]) > 5.0


def test_weight_theft_lands_in_every_draw_on_its_date():
    """Draws step on their own clocks (post-RSI ones in small steps), so a
    late theft still lands in each draw within a month of its date, and
    software theft's one-off jump with it."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    grid = fol["years"]
    when, k = 3.0, np.searchsorted(fol["years"], 3.0 + 1 / 12)
    for kw, key in ((dict(weight_theft=(when, False)), "weights"),
                    (dict(theft_jump=(when, 0.0, 0.0, 5.0)), "theft")):
        wp = _follow(params, lead, eci, dict(fol, trained=eci, **kw))["workflow_progress"]
        assert np.all(wp["follow_eci"][key][:, k] > 0), key
        assert np.all(wp["follow_eci"][key][:, np.searchsorted(grid, when - 1 / 12)] == 0)


def test_automation_moves_a_follower_to_its_automated_research_rate():
    """`automated_scale` is the follower's own-research multiple once AI does
    today's human work: equal to `software_scale` it changes nothing; above it,
    the follower runs as before until AI takes work over, then faster."""
    params, lead, eci, fol = _leader_and_follower(distill=0.0, leak=0.0)
    runs = {k: _follow(params, lead, eci, fol, automated_scale=np.full(40, v))
            ["workflow_progress"] for k, v in (("same", 0.15), ("more", 0.45))}
    plain = _follow(params, lead, eci, fol)["workflow_progress"]
    np.testing.assert_allclose(runs["same"]["capability_log"], plain["capability_log"])
    years = fol["years"]
    early = np.searchsorted(years, 0.1)
    np.testing.assert_allclose(runs["more"]["capability_log"][:, :early],
                               plain["capability_log"][:, :early], atol=0.05)
    assert np.median(runs["more"]["capability_log"][:, -1]) \
        > np.median(plain["capability_log"][:, -1]) + 1
    with pytest.raises(ValueError, match="automated"):
        _follow(params, lead, eci, fol, automated_scale=np.zeros(40))


def test_the_fast_channel_ships_todays_backlog_once():
    """Today's model already carries the fast share of all but the last
    `fast_months` of the `pipeline_months` backlog (`_fast_shipped`), so with
    every gain fast the first six weeks ship about six weeks of progress, not
    the whole backlog again (the old deploy shipped over three times as much)."""
    np.random.seed(1)
    r = tk.simulate(dict(tk.POINT_ESTIMATE, years=1, fast_share=100.0, fast_share_spread=0), n=8)
    wp = r["workflow_progress"]
    y, s = np.asarray(wp["years"]), np.asarray(wp["software_realized_log"])
    six_weeks = np.median(s[:, np.searchsorted(y, 1.5 / 12)] - s[:, 0])
    rate = np.log(2) * 12 / tk.DEFAULTS["software_months"]
    assert six_weeks < 2 * rate * 1.5 / 12
    assert tk._fast_shipped(dict(pipeline_months=4.0, fast_months=1.0)) == pytest.approx(0.75)
    assert tk._fast_shipped(dict(pipeline_months=0.0, fast_months=1.0)) == 0


def test_fast_share_is_drawn_per_scenario_around_its_setting():
    """Logit-normal around the setting; no spread, 0 and 100 give the setting itself."""
    base = dict(years=.25, transfer=0)
    drawn = tk.simulate(dict(base, fast_share=25.0, fast_share_spread=100.0), n=4000)["draws"]["fast_share"]
    assert np.median(drawn) == pytest.approx(25.0, abs=1.5)
    assert np.percentile(drawn, 10) == pytest.approx(8.5, abs=1.5)
    assert np.percentile(drawn, 90) == pytest.approx(54.6, abs=3.0)
    for share, spread in ((25.0, 0.0), (0.0, 100.0), (100.0, 100.0)):
        d = tk.simulate(dict(base, fast_share=share, fast_share_spread=spread), n=50)["draws"]["fast_share"]
        assert np.allclose(d, share)


def test_human_uplift_one_is_the_old_labor_equation_and_zero_slows_milestones():
    """A `human_uplift` centre of 1 puts every draw at 1, the labor equation as it
    was, whatever the spread; 0 confines the coding gain to AI's share of the hours
    (inside Amdahl), so milestones come no sooner."""
    onset = np.random.default_rng(5).uniform(0, 3, 200)
    base = dict(years=8, full_human_spread=1)
    one = tk.simulate(dict(base, human_uplift=1.0), n=200, onset_years=onset)
    fixed = tk.simulate(dict(base, human_uplift=1.0, human_uplift_spread=0), n=200,
                        onset_years=onset)
    np.testing.assert_array_equal(one["draws"]["human_uplift"], 1.0)
    for key in ("software_log", "coding_at"):
        np.testing.assert_array_equal(one[key], fixed[key])
    np.testing.assert_array_equal(one["events"]["RSI"], fixed["events"]["RSI"])
    zero = tk.simulate(dict(base, human_uplift=0.0), n=200, onset_years=onset)
    np.testing.assert_array_equal(zero["draws"]["human_uplift"], 0.0)
    rsi1, rsi0 = one["events"]["RSI"], zero["events"]["RSI"]
    assert tk.quantile(rsi0, 0.5) >= tk.quantile(rsi1, 0.5)
    assert np.mean(np.isfinite(rsi0)) <= np.mean(np.isfinite(rsi1))
    # Draw by draw: by year 8 most draws near their ceiling, so medians nearly tie.
    behind = np.mean(zero["software_log"] < one["software_log"] - 1e-6)
    assert behind > 2 * np.mean(zero["software_log"] > one["software_log"] + 1e-6)
    with pytest.raises(ValueError, match="Human uplift"):
        tk.validate(dict(human_uplift=1.5))
    with pytest.raises(ValueError, match="Human uplift"):
        tk.validate(dict(human_uplift_spread=-1))


def test_each_scenario_draws_its_own_human_uplift():
    """Logit-normal around `human_uplift`, 90% within 0.35-0.94 at the default
    0.75, from a row of its own so every other draw is unchanged; spread 0
    holds the centre."""
    kw = dict(n=400, onset_years=np.full(400, 0.5))
    drawn = tk.simulate(dict(years=4), **kw)
    fixed = tk.simulate(dict(years=4, human_uplift_spread=0), **kw)
    theta = drawn["draws"]["human_uplift"]
    assert tk.DEFAULTS["human_uplift"] == 0.75
    assert np.median(theta) == pytest.approx(0.75, abs=0.04)
    assert np.mean((theta > 0.35) & (theta < 0.94)) == pytest.approx(0.9, abs=0.04)
    assert theta.min() > 0 and theta.max() < 1 and len(np.unique(theta)) == 400
    np.testing.assert_array_equal(fixed["draws"]["human_uplift"], 0.75)
    for k in ("taste_slope", "difficulty", "fast_share", "scale_lag_oom", "full_human"):
        np.testing.assert_array_equal(drawn["draws"][k], fixed["draws"][k])
    # A draw's own theta moves its path: above the centre, more software by year 4.
    gain = drawn["software_log"] - fixed["software_log"]
    assert np.median(gain[theta > 0.85]) > 0 > np.median(gain[theta < 0.6])
    assert tk.POINT_ESTIMATE["human_uplift_spread"] == 0


def test_each_scenario_draws_its_own_rsi_bar():
    """Lognormal around `full_human`, 90% within / and x `full_human_spread`,
    inside 1-25%, from a row of its own so every other draw is unchanged; each
    draw's RSI meets its own bar, a lower bar never comes sooner and the hold
    before coding sits at it."""
    kw = dict(n=400, onset_years=np.full(400, 0.5))
    fixed = tk.simulate(dict(years=6, full_human_spread=1), **kw)
    drawn = tk.simulate(dict(years=6), **kw)
    bar = drawn["draws"]["full_human"]
    assert np.median(bar) == pytest.approx(5.0, rel=0.08)
    assert np.mean((bar > 2.5) & (bar < 10)) == pytest.approx(0.9, abs=0.04)
    assert bar.min() >= 1 and bar.max() <= 25 and len(np.unique(bar)) == 400
    np.testing.assert_array_equal(fixed["draws"]["full_human"], 5.0)
    for k in ("taste_slope", "difficulty", "fast_share", "scale_lag_oom"):
        np.testing.assert_array_equal(drawn["draws"][k], fixed["draws"][k])
    rsi, rsi5 = drawn["events"]["RSI"], fixed["events"]["RSI"]
    reached = np.isfinite(rsi) & np.isfinite(rsi5)
    assert reached.mean() > 0.9
    at = drawn["outcomes"]["RSI"]["human_direction"]
    assert np.all(at[reached] <= bar[reached] / 100)
    # A lower bar is met later, a higher one sooner; the bar's hold before coding
    # feeds back into the path, so only to within two weekly steps per draw.
    low, high = reached & (bar < 5), reached & (bar > 5)
    assert np.all(rsi[low] >= rsi5[low] - 2 / 52) and np.all(rsi[high] <= rsi5[high] + 2 / 52)
    # About half the draws tie, RSI held at the coding date, so count signs.
    up, down = rsi - rsi5 > 1e-9, rsi - rsi5 < -1e-9
    assert np.mean(up[low]) > 5 * np.mean(down[low])
    assert np.mean(down[high]) > 5 * np.mean(up[high])
    # Before coding, direction holds at the draw's own bar.
    # Each draw at or over its own bar puts the hours' 10th percentile at or over
    # the bars'; under the fixed 5% median, so the gate does not use the median.
    late = tk.simulate(dict(years=6), n=400, onset_years=np.full(400, 3.0))
    years = late["workflow_progress"]["years"]
    low = late["workflow_progress"]["human_quantiles"][(years > 2) & (years < 3 - 1e-9), 0, 0]
    floor10 = np.quantile(late["draws"]["full_human"] / 100, .1)
    assert np.all(low >= floor10 - 1e-12) and np.all(low < 0.05)
    with pytest.raises(ValueError, match="RSI bar"):
        tk.validate({"full_human_spread": 0.5})


def test_a_review_rule_ends_autopilot_and_holds_each_gain_for_review():
    """`review` = (start, months): from `start` no autopilot (people keep
    hours past RSI) and every model and fast batch waits `months` before
    research builds on it, so capability trails the free run, more for
    longer reviews; a rule past the horizon changes nothing, and a start
    before today is refused."""
    kw = dict(n=60, onset_years=np.full(60, 0.5))
    free = tk.simulate(dict(years=5), **kw)
    late = tk.simulate(dict(years=5), review=(9.0, 3.0), **kw)
    np.testing.assert_array_equal(late["workflow_progress"]["capability_log"],
                                  free["workflow_progress"]["capability_log"])
    banned = {mo: tk.simulate(dict(years=5), review=(0.0, mo), **kw) for mo in (0.0, 1.0, 3.0)}
    past = free["workflow_progress"]["years"] >= free["events"]["RSI"].max()
    assert (free["workflow_progress"]["human_quantiles"][past] == 0).all()
    assert (banned[0.0]["workflow_progress"]["human_quantiles"][past][:, 1, 2] > 0).all()
    cap = {mo: np.median(r["workflow_progress"]["capability_log"][:, -1])
           for mo, r in banned.items()}
    assert np.median(free["workflow_progress"]["capability_log"][:, -1]) > cap[1.0] > cap[3.0]
    with pytest.raises(ValueError, match="review rule"):
        tk.simulate(dict(years=5), review=(-1.0, 1.0), **kw)


def test_a_review_rule_with_an_end_lifts_at_the_end():
    """`review` = (start, months, end): the months before `end` match the
    rule for good, autopilot returns after it, and capability ends between
    the free run's and the lasting ban's; an end at or before the start is
    refused."""
    kw = dict(n=60, onset_years=np.full(60, 0.5))
    free = tk.simulate(dict(years=5), **kw)
    ban = tk.simulate(dict(years=5), review=(0.0, 3.0), **kw)
    ends = tk.simulate(dict(years=5), review=(0.0, 3.0, 2.0), **kw)
    years = free["workflow_progress"]["years"]
    cap = {k: r["workflow_progress"]["capability_log"] for k, r in
           (("free", free), ("ban", ban), ("ends", ends))}
    np.testing.assert_array_equal(cap["ends"][:, years < 2.0], cap["ban"][:, years < 2.0])
    final = {k: np.median(c[:, -1]) for k, c in cap.items()}
    assert final["free"] > final["ends"] > final["ban"]
    with pytest.raises(ValueError, match="review rule"):
        tk.simulate(dict(years=5), review=(1.0, 1.0, 1.0), **kw)


def test_a_deployment_lag_delays_help_not_training():
    """`deploy_lag` = (start, months[, end]): research gets the help of the
    model `months` old, so capability trails the free run, more for a longer
    lag, but far less than a review rule of the same months, which also holds
    back the next run; a lag past the horizon changes nothing, an end lifts
    it, and a lag of 0 months or a start before today is refused."""
    kw = dict(n=60, onset_years=np.full(60, 0.5))
    free = tk.simulate(dict(years=5), **kw)
    late = tk.simulate(dict(years=5), deploy_lag=(9.0, 6.0), **kw)
    np.testing.assert_array_equal(late["workflow_progress"]["capability_log"],
                                  free["workflow_progress"]["capability_log"])
    lagged = {mo: tk.simulate(dict(years=5), deploy_lag=(0.0, mo), **kw) for mo in (3.0, 12.0)}
    review = tk.simulate(dict(years=5), review=(0.0, 12.0), **kw)
    years = free["workflow_progress"]["years"]
    cap = {k: r["workflow_progress"]["capability_log"] for k, r in
           (("free", free), (3.0, lagged[3.0]), (12.0, lagged[12.0]), ("review", review))}
    final = {k: np.median(c[:, -1]) for k, c in cap.items()}
    assert final["free"] > final[3.0] > final[12.0] > final["review"]
    ends = tk.simulate(dict(years=5), deploy_lag=(0.0, 12.0, 2.0), **kw)
    np.testing.assert_array_equal(ends["workflow_progress"]["capability_log"][:, years < 2.0],
                                  cap[12.0][:, years < 2.0])
    assert final[12.0] < np.median(ends["workflow_progress"]["capability_log"][:, -1])
    for bad in ((-1.0, 6.0), (0.0, 0.0), (1.0, 6.0, 1.0)):
        with pytest.raises(ValueError, match="deployment lag"):
            tk.simulate(dict(years=5), deploy_lag=bad, **kw)


def test_a_deployment_lag_holds_the_trend_proxys_ai_residual():
    """The trend proxy's residual (experiment growth beyond compute) is AI's
    doing, so under a lag it reads the model in use's date: with a lag from
    today for good, the proxy's slope no longer moves research at all, while
    without one it does; a finite lag shifts it rather than holding it."""
    kw = dict(n=40, onset_years=np.full(40, 0.5))
    p = dict(years=4)
    cap = lambda r: r["workflow_progress"]["capability_log"]
    run = lambda slope, **lag: tk.simulate(p, experiment_slopes=np.full(40, slope), **kw, **lag)
    held = (0.0, 600.0)
    gap = lambda **lag: np.median(cap(run(2.0, **lag))[:, -1] - cap(run(0.5, **lag))[:, -1])
    assert gap() > 0.1
    assert abs(gap(deploy_lag=held)) < 0.05 * gap()   # only the half step at the lag's start
    shifted = lambda slope: cap(run(slope, deploy_lag=(0.0, 6.0)))
    assert np.median(shifted(2.0)[:, -1]) > np.median(shifted(0.5)[:, -1])


def test_an_ai_limit_keeps_ai_above_a_level_out_of_research():
    """`ai_limit` = (start, level[, end]): research gets the help of a model
    at `level`, so a level no model reaches changes nothing, lower levels
    slow capability more, and no AI at all (None) most, with every hour
    people's and the pace under today's; RSI stays a capability test, reached
    later but still reached; an end lifts it; a follower's run refuses it."""
    kw = dict(n=60, onset_years=np.full(60, 0.5))
    free = tk.simulate(dict(years=5), **kw)
    cap = lambda r: np.median(r["workflow_progress"]["capability_log"][:, -1])
    high = tk.simulate(dict(years=5), ai_limit=(0.0, 1e6), **kw)
    np.testing.assert_array_equal(high["workflow_progress"]["capability_log"],
                                  free["workflow_progress"]["capability_log"])
    runs = {lv: tk.simulate(dict(years=5), ai_limit=(0.0, lv), **kw)
            for lv in (2.0, 0.0, -1.0, None)}
    assert cap(free) > cap(runs[2.0]) > cap(runs[0.0]) > cap(runs[-1.0]) > cap(runs[None])
    wp = runs[None]["workflow_progress"]
    assert (np.median(wp["pace"][:, 1:13], axis=0) < 1).all()
    assert np.isfinite(runs[0.0]["events"]["RSI"]).any()
    assert np.median(runs[0.0]["events"]["RSI"]) > np.median(free["events"]["RSI"])
    ends = tk.simulate(dict(years=5), ai_limit=(0.0, None, 2.0), **kw)
    years = wp["years"]
    np.testing.assert_array_equal(ends["workflow_progress"]["capability_log"][:, years < 2.0],
                                  wp["capability_log"][:, years < 2.0])
    assert cap(free) > cap(ends) > cap(runs[None])
    with pytest.raises(ValueError, match="AI limit"):
        tk.simulate(dict(years=5), ai_limit=(-1.0, None), **kw)


def test_a_ban_on_ai_takes_todays_coding_help_too():
    """No AI leaves coding to people alone: the transferable share's help is
    gone, so a lab under the ban researches slower the more coding help it
    had to lose; with no transfer there was none to lose, and the ban's
    labor floor (going without AI) reads the same lost help."""
    kw = dict(n=60, onset_years=np.full(60, 0.5))
    pace = lambda r: np.median(r["workflow_progress"]["pace"][:, 1:7])
    banned = {tr: tk.simulate(dict(years=3, transfer=tr), ai_limit=(0.0, None), **kw)
              for tr in (30.0, 60.0, 90.0)}
    free = {tr: tk.simulate(dict(years=3, transfer=tr), **kw) for tr in (30.0, 60.0, 90.0)}
    drop = {tr: pace(banned[tr]) / pace(free[tr]) for tr in banned}
    assert drop[90.0] < drop[60.0] < drop[30.0] < 1


# ── The compiled step loop (`_k_draw`) against the numpy loop ──

def _loops_agree(monkeypatch, params, n, **kw):
    """Both loops on the same call: per-draw arrays agree to float reordering
    in all but 2% of draws (a near-tie can flip one draw's step); summaries
    across draws agree to 1e-3."""
    pytest.importorskip("numba")
    monkeypatch.setattr(tk, "COMPILED", False)
    ref = tk.simulate(params, n=n, **kw)
    monkeypatch.setattr(tk, "COMPILED", True)
    new = tk.simulate(params, n=n, **kw)
    budget = max(1, n // 50)

    def walk(a, b, path):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                walk(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, np.ndarray) and a.dtype.kind in "fb":
            assert a.shape == b.shape, path
            close = np.isclose(a, b, rtol=1e-7, atol=1e-9, equal_nan=True) if a.dtype.kind == "f" \
                else a == b
            if a.ndim and a.shape[0] == n:
                bad = (~close).reshape(n, -1).any(axis=1).sum()
                assert bad <= budget, f"{path}: {bad} of {n} draws differ"
            else:
                np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-6, err_msg=path)
    walk({k: v for k, v in ref.items() if k not in ("params", "version")},
         {k: v for k, v in new.items() if k not in ("params", "version")}, "")
    return new


def _per_draw_curves(n, rng):
    years = np.linspace(0, 20, 241)
    rows = lambda: np.vstack([np.exp(-years / rng.uniform(0.5, 4)) for _ in range(n)])
    return years, rows(), rows(), rows(), rows()


@pytest.mark.parametrize("case", [
    "defaults", "app", "shared_curve", "switches_off", "no_difficulty", "runaway",
    "cut_and_review", "paths", "follower", "follower_scales", "bar_spread",
    "human_uplift", "no_ai", "train_hold", "ai_frozen", "ai_frozen_behind",
    "speed_copies_experiments", "speed_copies_experiments_no_ai", "cadence_internal",
    "fast_at_scale", "breakthroughs", "breakthroughs_uncapped", "follower_breakthroughs",
    "inbound", "follower_theft_once", "follower_theft_ongoing", "research_pause",
    "deploy_lag", "deploy_lag_ai_frozen", "general_speedup", "giveback"])
def test_the_compiled_loop_matches_the_numpy_loop(monkeypatch, case):
    rng = np.random.default_rng(11)
    n = 120
    onset = rng.uniform(0, 3, n)
    onset[:10] = np.inf
    app = dict(onset_years=onset, human_curve=_per_draw_curves(n, rng),
               compute_rates=rng.uniform(0.6, 1.4, n), historical_compute_rate=1.1,
               coding_capability=rng.uniform(4, 8, n), coding_weights=(3.2, 13.7),
               experiment_slopes=rng.uniform(0.5, 1.5, n))
    grid = np.linspace(0, 6, 73)
    if case == "defaults":
        _loops_agree(monkeypatch, dict(years=6), n)
    elif case == "app":
        _loops_agree(monkeypatch, dict(years=6, frozen_pace_low=0.46), n, **app)
    elif case == "general_speedup":
        _loops_agree(monkeypatch, dict(years=6, general_speedup=0.5), n, **app)
    elif case == "shared_curve":
        years = np.linspace(0, 20, 241)
        _loops_agree(monkeypatch, dict(years=6), n, onset_years=onset,
                     human_curve=(years, np.exp(-years / 2)))
    elif case == "switches_off":
        _loops_agree(monkeypatch, dict(years=6, ceiling_high_oom=0, substitution=0,
                                       substitution_spread=0, serial_speedup=0,
                                       rsi_autopilot=0, reallocate_compute=0,
                                       direction_adoption=0, rsi_compute_ramp=0), n, **app)
    elif case == "no_difficulty":
        _loops_agree(monkeypatch, dict(years=4, difficulty=0, transfer=0), n,
                     onset_years=onset)
    elif case == "bar_spread":
        r = _loops_agree(monkeypatch, dict(years=6, full_human_spread=4.0, human_floor=3.0),
                         n, **app)
        assert (r["draws"]["full_human"] < 3.0).any()
    elif case == "fast_at_scale":
        _loops_agree(monkeypatch, dict(years=6, fast_share=60.0, internal_validation=0.0,
                                       fast_at_scale=1.0), n, **app)
    elif case == "cadence_internal":
        _loops_agree(monkeypatch, dict(years=6, fast_share=60.0, internal_validation=0.0),
                     n, **app)
    elif case == "speed_copies_experiments":
        _loops_agree(monkeypatch, dict(years=6, speed_slope=0.44, copies_compute=1.0,
                                       exp_software=0.5), n, **app)
    elif case == "speed_copies_experiments_no_ai":
        _loops_agree(monkeypatch, dict(years=6, speed_slope=0.44, copies_compute=1.0,
                                       exp_software=0.5), n, ai_limit=(1.0, None, 4.0), **app)
    elif case == "research_pause":
        _loops_agree(monkeypatch, dict(years=6, jump_share=50), n,
                     research_pause=(1.0, 3.0), **app)
    elif case == "breakthroughs":
        r = _loops_agree(monkeypatch, dict(years=6, jump_share=50, jump_taste=0.5,
                                           reset_chance=40), n, **app)
        assert np.isfinite(r["jump_times"]).any()
    elif case == "inbound":
        times = np.where(rng.random((n, 3)) < 0.5, rng.uniform(0, 5, (n, 3)), np.inf)
        _loops_agree(monkeypatch, dict(years=6, jump_share=50), n,
                     inbound=(times, rng.uniform(0, 3, (n, 3))), **app)
    elif case == "breakthroughs_uncapped":
        _loops_agree(monkeypatch, dict(years=4, jump_share=60, reset_chance=100,
                                       ceiling_high_oom=0), n, onset_years=onset)
    elif case == "human_uplift":
        r = _loops_agree(monkeypatch, dict(years=6, human_uplift=0.3), n, **app)
        assert len(np.unique(r["draws"]["human_uplift"])) == n
    elif case == "runaway":
        r = _loops_agree(monkeypatch, dict(years=6, ceiling_high_oom=0, returns_spread=150,
                                           substitution=0.5), n, onset_years=onset)
        assert np.isfinite(r["stopped_at"]).any()
    elif case == "cut_and_review":
        ramp = np.clip((grid - 1) * 4, 0, 1)
        cut = {"training": np.log(3) * ramp, "experiments": np.log(2) * ramp,
               "agents": -0.3 * ramp}
        _loops_agree(monkeypatch, dict(years=6), n, compute_cut=(grid, cut),
                     review=(1.0, 2.0, 4.0), **app)
    elif case == "no_ai":
        _loops_agree(monkeypatch, dict(years=6), n, ai_limit=(1.0, None, 4.0), **app)
    elif case == "train_hold":
        _loops_agree(monkeypatch, dict(years=6), n, train_hold=(1.0, 4.0),
                     ai_limit=(1.0, None), **app)
    elif case == "ai_frozen":
        _loops_agree(monkeypatch, dict(years=6), n, ai_limit=(0.5, 6.0), **app)
    elif case == "deploy_lag":
        _loops_agree(monkeypatch, dict(years=6), n, deploy_lag=(0.5, 6.0, 4.0), **app)
    elif case == "giveback":
        monkeypatch.setattr(tk, "COMPILED", False)
        wp = tk.simulate(dict(years=6), n=n, **app)["workflow_progress"]
        _loops_agree(monkeypatch, dict(years=6, giveback_kept=0.3, giveback_kept_b=0.0), n,
                     deploy_lag=(0.5, 6.0, 4.0),
                     giveback_ref=(0.5, wp["years"], wp["difficulty_stock"]), **app)
    elif case == "deploy_lag_ai_frozen":
        _loops_agree(monkeypatch, dict(years=6), n, deploy_lag=(0.0, 9.0),
                     ai_limit=(1.0, 6.0), **app)
    elif case == "ai_frozen_behind":
        _loops_agree(monkeypatch, dict(years=6), n, ai_limit=(1.0, -8.0),
                     compute_cut=(grid, np.log(2) * (grid > 2)), **app)
    elif case == "paths":
        cp = np.cumsum(rng.uniform(0, 0.2, (n, len(grid))), axis=1)
        _loops_agree(monkeypatch, dict(years=6), n, compute_path=(grid, cp),
                     experiment_path=(grid, 0.6 * cp), compute_cut=(grid, 0.2 * (grid > 2)),
                     **app)
    else:
        params, lead, eci, fol = _leader_and_follower(n=n, theft=0.05)
        fol["trained"] = eci + 3.0
        if case == "follower_breakthroughs":
            params = dict(params, jump_share=50, reset_chance=40, jump_taste=0.5,
                          copied_difficulty=1.0)
        if case.startswith("follower_theft"):
            fol.update(theft_jump=(1.5, 0.5, 2.0, 1.0),
                       weight_theft=(3.0, case == "follower_theft_ongoing"))
            params = dict(params, jump_share=50)
        if case == "follower_scales":
            m = len(fol["years"])
            fol.update(distill_scale=np.linspace(1, 0.2, m), leak_scale=np.full(m, 0.5),
                       theft_scale=np.linspace(0, 1, m))
        coder = np.full(n, 230.0)
        extra = ({"automated_scale": rng.uniform(0.2, 0.6, n)}
                 if case == "follower_scales" else {})
        _loops_agree(monkeypatch, params, n, onset_years=np.full(n, np.inf),
                     software_scale=np.full(n, 0.15), coding_capability=coder - fol["eci_now"],
                     coding_weights=fol["weights"], follower=fol,
                     experiment_rates=np.full(n, 0.8), historical_experiment_rate=0.9,
                     **extra)


def _one_kept(kept):
    """Every draw keeping `kept` of its give-back."""
    return dict(giveback_kept=kept, giveback_weight_b=0.0, giveback_weight_c=0.0)


def _giveback_runs(kept, n=60, years=4):
    """A no-policy run, and a 3-month deployment lag from year 0.5 with the
    give-back reference taken from it at `kept` in every draw."""
    kw = dict(n=n, onset_years=np.linspace(0.3, 1.5, n))
    p = dict(tk.POINT_ESTIMATE, years=years)
    base = tk.simulate(p, **kw)
    wp = base["workflow_progress"]
    ref = (0.5, wp["years"], wp["difficulty_stock"])
    lagged = tk.simulate(dict(p, **_one_kept(kept)), deploy_lag=(0.5, 3.0), giveback_ref=ref, **kw)
    return base, lagged, ref, kw, p


def _crossing(run, level):
    wp = run["workflow_progress"]
    out = []
    for row in np.asarray(wp["capability_log"]):
        k = np.flatnonzero(row >= level)
        out.append(wp["years"][k[0]] if len(k) else np.inf)
    return np.array(out)


def test_a_lab_that_falls_behind_keeps_only_giveback_kept_of_the_easier_ideas():
    """`giveback_ref` (a no-policy run's `difficulty_stock`) with `giveback_kept`
    below 1: from its start, difficulty is that share of the run's own stock's
    and the rest the reference's, so a deployment lag costs more; at 1 the run
    is the plain lagged run, bit for bit; a no-policy run given its own monthly
    stock crosses within a month of itself (linear between months)."""
    base, full, ref, kw, p = _giveback_runs(1.0)
    plain = tk.simulate(p, deploy_lag=(0.5, 3.0), **kw)
    np.testing.assert_array_equal(full["workflow_progress"]["capability_log"],
                                  plain["workflow_progress"]["capability_log"])
    level = np.median(np.asarray(base["workflow_progress"]["capability_log"])[:, 24])
    delay = {}
    for kept in (1.0, 0.4, 0.0):
        lagged = full if kept == 1 else _giveback_runs(kept)[1]
        d = 12 * (_crossing(lagged, level) - _crossing(base, level))
        delay[kept] = np.median(d[np.isfinite(d)])
    assert delay[1.0] < delay[0.4] < delay[0.0]
    own = tk.simulate(dict(p, **_one_kept(0.0)), giveback_ref=(0.0, *ref[1:]), **kw)
    moved = _crossing(own, level) - _crossing(base, level)
    assert np.all(np.abs(moved) <= 1 / 12 + 1e-9) and np.mean(moved != 0) < 0.15
    with pytest.raises(ValueError):
        tk.simulate(dict(p, **_one_kept(0.5)), giveback_ref=(0.5, ref[1], ref[2][:5]), **kw)
    for bad in (dict(giveback_kept=1.5), dict(giveback_kept_c=-0.1),
                dict(giveback_weight_b=0.7, giveback_weight_c=0.4)):
        with pytest.raises(ValueError):
            tk.simulate(dict(p, **bad), **kw)


def test_each_scenario_draws_its_give_back_kept_from_its_own_stream():
    """`giveback_draws`: 1 / 0.4 / 0.2 in 50 / 30 / 20% of draws by default,
    from their own stream, so the weights move no other draw and the
    no-policy run is the same bit for bit at any of them."""
    kw = dict(n=2000, onset_years=np.full(2000, 0.5))
    run = tk.simulate(dict(years=1), **kw)
    kept = run["draws"]["giveback_kept"]
    for level, share in ((1.0, .5), (0.4, .3), (0.2, .2)):
        assert abs(np.mean(kept == level) - share) < 0.03
    one = tk.simulate(dict(years=1, **_one_kept(1.0)), **kw)
    np.testing.assert_array_equal(one["draws"]["giveback_kept"], 1.0)
    for key in ("capability_log", "difficulty_stock"):
        np.testing.assert_array_equal(run["workflow_progress"][key], one["workflow_progress"][key])
    assert tk.giveback_active({}) and not tk.giveback_active(_one_kept(1.0))
    assert not tk.giveback_active(dict(giveback_kept_b=1.0, giveback_kept_c=1.0))


def test_a_lab_ahead_of_the_no_policy_run_keeps_its_own_difficulty():
    """Sharing is one-sided: a run handed a reference stock below its own (here
    the no-policy run's, shifted down) reads its own difficulty, bit for bit,
    while one handed a reference above its own is slowed."""
    base, _, ref, kw, p = _giveback_runs(1.0)
    low = (0.5, ref[1], ref[2] - 1.0)
    high = (0.5, ref[1], ref[2] + 1.0)
    ahead = tk.simulate(dict(p, **_one_kept(0.0)), giveback_ref=low, **kw)
    behind = tk.simulate(dict(p, **_one_kept(0.0)), giveback_ref=high, **kw)
    np.testing.assert_array_equal(ahead["workflow_progress"]["capability_log"],
                                  base["workflow_progress"]["capability_log"])
    assert np.all(behind["workflow_progress"]["capability_log"][:, -1]
                  < base["workflow_progress"]["capability_log"][:, -1])


def test_each_scenario_draws_its_own_agent_share():
    """The agents' share of the non-training compute is logit-normal per draw
    (row 24, so every other draw is unchanged), around the setting's 6.3%;
    spread 0 holds it there. Inputs are normalized at each draw's own split, so
    today's research pace is 1 at any split and the split moves the run only
    through re-splitting: without it, 2% and 20% run identically."""
    kw = dict(n=400, onset_years=np.full(400, 0.5))
    drawn = tk.simulate(dict(years=2), **kw)
    fixed = tk.simulate(dict(years=2, agent_share_spread=0), **kw)
    share = drawn["draws"]["agent_share"]
    assert abs(np.median(share) - 6.3) < 0.6
    lo, hi = np.quantile(share, [.1, .9])
    assert 1.2 < lo < 2.5 and 15 < hi < 24
    np.testing.assert_allclose(fixed["draws"]["agent_share"], 6.3)
    for key in ("taste_slope", "difficulty", "fast_share", "human_uplift"):
        np.testing.assert_array_equal(drawn["draws"][key], fixed["draws"][key])
    still = dict(years=2, reallocate_compute=0.0, agent_share_spread=0)
    two = tk.simulate(dict(still, experiment_share=58.0), **kw)
    twenty = tk.simulate(dict(still, experiment_share=40.0), **kw)
    np.testing.assert_allclose(two["software_log"], twenty["software_log"])
    with pytest.raises(ValueError, match="agent share"):
        tk.validate(dict(agent_share_spread=-1))


def test_speed_copies_and_experiment_settings_at_zero_are_todays_model():
    """AI speed rising with capability, copies from inference compute and
    software-cheapened experiments: each at 0 (their spreads still on) runs
    today's model exactly; each on moves research."""
    base = tk.simulate(dict(years=4), n=200)
    zero = tk.simulate(dict(years=4, speed_slope=0, speed_slope_spread=1.5, copies_compute=0,
                         exp_software=0, exp_software_spread=2.0), n=200)
    for key in ("software_log", "deployed_log"):
        np.testing.assert_array_equal(base[key], zero[key])
    np.testing.assert_array_equal(base["events"]["RSI"], zero["events"]["RSI"])
    assert (zero["draws"]["speed_slope"] == 0).all()
    assert (zero["draws"]["exp_software"] == 0).all()
    for on in (dict(speed_slope=0.44), dict(copies_compute=1.0), dict(exp_software=0.5)):
        moved = tk.simulate(dict(years=4, **on), n=200)
        assert np.nanmedian(moved["software_log"]) > np.nanmedian(
            base["software_log"]), on


def test_fast_at_scale_holds_fast_gains_to_the_compute_they_ship_on():
    """At 0 fast gains count at once (the model before the setting); at 1 the
    scale-dependent share of them waits for compute as trained gains do, so
    capability is never higher, and with no scale-dependent gains it is the
    same."""
    p = dict(years=4, fast_share=60.0)
    base = tk.simulate(p, n=200)
    same = tk.simulate(dict(p, fast_at_scale=0.0), n=200)
    np.testing.assert_array_equal(base["software_log"], same["software_log"])
    held = tk.simulate(dict(p, fast_at_scale=1.0), n=200)
    cap0 = base["workflow_progress"]["capability_log"]
    cap1 = held["workflow_progress"]["capability_log"]
    assert (cap1[:, -1] < cap0[:, -1] - 1e-6).mean() > 0.1
    free = dict(p, scale_dependent=0.0, scale_dependent_spread=0.0)
    np.testing.assert_allclose(
        tk.simulate(dict(free, fast_at_scale=1.0), n=50)["workflow_progress"]["capability_log"],
        tk.simulate(free, n=50)["workflow_progress"]["capability_log"])
    with pytest.raises(ValueError):
        tk.simulate(dict(p, fast_at_scale=1.5), n=5)


def test_internal_validation_sets_when_a_finished_run_goes_into_use():
    """A finished run goes into internal use after `internal_validation` of
    validation: at 1 (the default, the model before the setting) training plus
    validation, at 0 when training ends."""
    p = dict(tk.POINT_ESTIMATE, years=1.0, fast_share=0.0, training_months=3.0,
             validation_months=2.0)

    def first_deploy(share):
        r = tk.simulate(dict(p, internal_validation=share), n=5)
        wp = r["workflow_progress"]
        cap = wp["capability_log"][0]
        return wp["years"][np.flatnonzero(np.diff(cap) > 1e-9)[0] + 1] * 12
    assert first_deploy(1.0) == pytest.approx(5.0, abs=0.01)
    assert first_deploy(0.0) == pytest.approx(3.0, abs=0.01)
    base = tk.simulate(dict(years=3), n=100)
    same = tk.simulate(dict(years=3, internal_validation=1.0), n=100)
    np.testing.assert_array_equal(base["software_log"], same["software_log"])


# ── Breakthroughs (`jump_share`) ──

def test_breakthroughs_at_zero_share_are_todays_model():
    """At 0 share the other breakthrough settings do nothing, and turning jumps
    on leaves every other per-draw value as it was (their own RNG stream)."""
    kw = dict(n=80, onset_years=np.full(80, 1.0))
    base = tk.simulate(dict(years=3), **kw)
    off = tk.simulate(dict(years=3, jump_taste=1.0, reset_chance=100), **kw)
    np.testing.assert_array_equal(base["workflow_progress"]["capability_log"],
                                  off["workflow_progress"]["capability_log"])
    assert not np.isfinite(off["jump_times"]).any()
    on = tk.simulate(dict(years=3, jump_share=50), **kw)
    for k, v in base["draws"].items():
        np.testing.assert_array_equal(v, on["draws"][k], err_msg=k)


def test_breakthroughs_keep_expected_progress():
    """Jumps take their share out of the smooth progress, so over half a year,
    before the extra progress feeds back, mean software progress holds within 10%;
    the median falls, since most futures see no jump yet."""
    kw = dict(n=2000, onset_years=np.full(2000, np.inf))
    smooth = tk.simulate(dict(years=0.5), **kw)["software_log"]
    lumpy = tk.simulate(dict(years=0.5, jump_share=50), **kw)
    assert abs(lumpy["software_log"].mean() / smooth.mean() - 1) < 0.1
    assert np.median(lumpy["software_log"]) < np.median(smooth)
    assert 0 < np.isfinite(lumpy["jump_times"][:, 0]).mean() < 0.5


def test_breakthrough_sizes_are_capped_pareto_above_10x():
    p = tk.validate(dict(jump_tail=1.2, jump_cap_oom=3.0, reset_chance=40))
    at, size, reset, mean = tk.jump_draws(p, 4000, slice(None))
    assert (np.diff(at, axis=1) > 0).all()
    assert size.min() >= np.log(10) and size.max() <= 3 * np.log(10)
    assert abs(size.mean() / mean - 1) < 0.01
    # P(at least 100x | at least 10x) = 10^-1.2, renormalized under the cap.
    share = (10 ** -1.2 - 10 ** -2.4) / (1 - 10 ** -2.4)
    assert abs((size >= 2 * np.log(10)).mean() - share) < 0.01
    assert abs((reset > 0).mean() - 0.4) < 0.01
    assert reset[reset > 0].min() >= np.log(10) and reset.max() <= 3 * np.log(10)
    # The smallest jump and the reset range are settings.
    p = tk.validate(dict(jump_min_oom=0.5, jump_cap_oom=3.0, reset_chance=100,
                         reset_min_oom=2.0, reset_max_oom=2.5))
    at, size, reset, mean = tk.jump_draws(p, 4000, slice(None))
    assert size.min() >= 0.5 * np.log(10) and abs(size.mean() / mean - 1) < 0.01
    assert reset.min() >= 2 * np.log(10) and reset.max() <= 2.5 * np.log(10)


def test_resets_and_judgment_speed_breakthrough_futures():
    """Resets forgive difficulty and AI judgment raises the jump rate, so each
    moves capability up from jumps alone."""
    kw = dict(n=300, onset_years=np.full(300, 1.0))
    cap = lambda **x: np.median(tk.simulate(dict(years=3, jump_share=50, **x), **kw)[
        "workflow_progress"]["capability_log"][:, -1])
    assert cap(reset_chance=100) > cap()
    assert cap(jump_taste=1.0) > cap()


def test_a_followers_breakthroughs_track_its_leaders_at_the_correlation():
    """At 1 a follower's draws are its paired leader rows' (same ideas, same
    order); at 0 its own; between, the gaps correlate."""
    rows = np.arange(0, 400, 2)
    p = lambda c: tk.validate(dict(jump_corr=c, reset_chance=40))
    lead = tk.jump_draws(p(0.3), 400, rows)
    same = tk.jump_draws(p(1.0), 400, rows, follower=True)
    for a, b in zip(lead[:3], same[:3]):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
    gaps = lambda d: np.diff(d[0], axis=1, prepend=0).ravel()
    corr = lambda c: np.corrcoef(gaps(lead), gaps(tk.jump_draws(p(c), 400, rows,
                                                                follower=True)))[0, 1]
    assert abs(corr(0.0)) < 0.05 < corr(0.3) < corr(0.7) < 0.99


def test_a_follower_gets_breakthroughs_of_its_own():
    params, lead, eci, fol = _leader_and_follower(n=60)
    on = dict(params, jump_share=50)
    smooth = _follow(params, lead, eci, fol, n=60)
    lumpy = _follow(on, lead, eci, fol, n=60)
    assert not np.isfinite(smooth["jump_times"]).any()
    assert np.isfinite(lumpy["jump_times"]).any()


def test_inbound_ideas_add_when_they_arrive():
    """An inbound idea of size 0, or one arriving past the horizon, changes
    nothing; one arriving at a year adds from then on, and only then."""
    n = 50
    kw = dict(n=n, onset_years=np.full(n, np.inf))
    base = tk.simulate(dict(years=2), **kw)
    cap = lambda r: r["workflow_progress"]["capability_log"]
    t = np.ones((n, 1))
    for inbound in ((t, np.zeros((n, 1))), (t * 5, np.full((n, 1), 2.3))):
        np.testing.assert_array_equal(cap(tk.simulate(dict(years=2), inbound=inbound, **kw)),
                                      cap(base))
    hit = tk.simulate(dict(years=2), inbound=(t, np.full((n, 1), 2.3)), **kw)
    years = base["workflow_progress"]["years"]
    np.testing.assert_array_equal(cap(hit)[:, years < 1], cap(base)[:, years < 1])
    gain = hit["software_log"] - base["software_log"]
    # Near zero for a draw at its ceiling, where feedback can leave it a hair lower.
    assert (gain > -0.01).all() and np.median(gain) > 1


def test_resets_raise_the_ceiling_at_most_the_cap():
    kw = dict(n=200, onset_years=np.full(200, 0.5))
    run = lambda cap: tk.simulate(dict(years=6, jump_share=60, reset_chance=100,
                                       reset_cap_oom=cap), **kw)["ceiling_raised_oom"]
    wide, tight = run(20.0), run(2.0)
    assert wide.max() > 2.0 and tight.max() <= 2.0 + 1e-9
    assert (run(0.0) == 0).all()


def test_copied_ideas_count_toward_a_followers_difficulty():
    """With `copied_difficulty` on, what a follower copies uses up its own easy
    ideas: its own research gains less, and its total no more than without."""
    params, lead, eci, fol = _leader_and_follower(n=60)
    own = lambda c: _follow(dict(params, copied_difficulty=c), lead, eci, fol, n=60)
    free, counted = own(0.0), own(1.0)
    assert np.median(counted["software_log"]) < np.median(free["software_log"])
    cap = lambda r: r["workflow_progress"]["capability_log"][:, -1]
    assert np.median(cap(counted)) <= np.median(cap(free))


def test_the_frozen_ai_pace_settles_at_its_drawn_share():
    """`frozen_pace_low`/`_high`: non-AI inputs grow at the drawn share of the
    growth that holds today's pace, so the frozen-AI reference's pace falls
    toward it, and the draw at 1 and 1 holds today's pace."""
    def ref_pace(lo, hi, at):
        np.random.seed(3)
        r = tk.simulate(dict(tk.POINT_ESTIMATE, years=8, frozen_pace_low=lo,
                             frozen_pace_high=hi), n=40)
        wp = r["workflow_progress"]
        i = np.searchsorted(np.asarray(wp["years"]), at)
        return np.asarray(wp["reference_pace"])[:, i]
    assert np.median(ref_pace(1, 1, 2)) == pytest.approx(1, abs=0.05)
    half = ref_pace(0.5, 0.5, 2)
    assert 0.5 < np.median(half) < 0.85
    assert np.median(ref_pace(0.5, 0.5, 8)) < np.median(half)
    spread = ref_pace(0.46, 1, 2)
    assert spread.min() < np.median(half) and spread.max() > 0.95
    with pytest.raises(ValueError, match="frozen-AI pace"):
        tk.simulate(dict(years=1, frozen_pace_low=0.9, frozen_pace_high=0.5), n=4)


def test_the_frozen_ai_pace_from_history_falls_as_returns_rise():
    """`frozen_from_history`: each draw's share is `frozen_then_share` +
    `frozen_then_accel` / (difficulty x software rate), clipped to 0.05-2, so
    with a slowing 2024-25 it is lower where r is high; the frozen-AI reference
    falls toward it, and a share of 1 with no acceleration holds today's pace."""
    def run(**kw):
        np.random.seed(3)
        r = tk.simulate(dict(tk.POINT_ESTIMATE, years=8, frozen_from_history=1.0, **kw), n=40)
        wp = r["workflow_progress"]
        at2 = np.asarray(wp["reference_pace"])[:, np.searchsorted(np.asarray(wp["years"]), 2)]
        return np.asarray(r["draws"]["frozen_pace"]), np.median(at2)
    share, pace = run(frozen_then_share=1.0, frozen_then_accel=0.0)
    assert np.allclose(share, 1) and pace == pytest.approx(1, abs=0.05)
    hard, hard_pace = run(frozen_then_share=0.62, frozen_then_accel=-0.2, difficulty=1.0)
    easy, _ = run(frozen_then_share=0.62, frozen_then_accel=-0.2, difficulty=0.25)
    assert 0.05 <= np.median(easy) < np.median(hard) < 0.62
    assert hard_pace < 0.85
    with pytest.raises(ValueError, match="2024-25 frozen-AI pace"):
        tk.simulate(dict(years=1, frozen_from_history=1.0, frozen_then_share=0), n=4)


def test_the_general_speedup_speeds_every_hour_as_capability_grows():
    """`general_speedup`: research labor gains that power of capability over
    today's on every hour, so research runs faster than at 0, and not at all
    with AI banned (`ai_limit` to none)."""
    def ai_factor(g, **kw):
        np.random.seed(4)
        r = tk.simulate(dict(tk.POINT_ESTIMATE, years=1.5, general_speedup=g), n=30, **kw)
        return np.median(np.asarray(r["workflow_progress"]["pace_factors"]["ai"])[:, -1])
    assert ai_factor(1.0) > ai_factor(0.0) + 0.1
    assert ai_factor(1.0, ai_limit=(0.0, None, None)) == pytest.approx(
        ai_factor(0.0, ai_limit=(0.0, None, None)))

