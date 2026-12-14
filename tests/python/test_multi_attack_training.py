"""
test_multi_attack_training.py
=============================

Unit tests for ``multi_attack_training``.

Two layers of coverage:

1. **Structural tests**
   Pure math/validation of the separated ratio and power ("factorial")
   primitives — clamping, safe division, safe powering, logistic
   signatures, recap scoring, and the per-factor pressure helpers.

2. **Domain tests**
   Cross-check that the ratio/power primitives preserve the semantics
   expected by the downstream ``synthetic_dataset`` tensor pipeline,
   whose numeric columns are::

       travel_time_s, queue_veh, waiting_time_s, throughput_vph,
       mean_aoi_ms, delivery_ratio,
       K_ctrl, K_comm, K_nat, K_dem,
       severity, true_value

   Each ``K_*`` column is a bounded ``[0, 1]`` penalty multiplier
   (0 = ideal, 1 = worst).  The mapping is::

       K_ctrl        ↔ load_pressure        (controller saturation q/c)
       K_comm        ↔ snr_pressure + ber_pressure +
                       packet_error_pressure + latency_pressure
       K_nat         ↔ profile_severity     (weather / accident harshness)
       K_dem         ↔ |demand_multiplier - 1| / 0.5
       severity      ↔ profile_severity     (identical concept)
       delivery_ratio↔ 1 - validity_pressure
       mean_aoi_ms   ↔ latency_pressure     (both = staleness pressure)
       travel_time_s ↔ 1 / speed_from_saturation(x)

   These tests pin the *domain contract*: every per-factor pressure must
   behave monotonically and stay in ``[0, 1]`` like the ``K_*`` columns, so
   that the multi-attack encoded pressure is comparable to the synthetic
   dataset's severity scoring.
"""

import importlib.util
import math
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "cityflow_features"
    / "inspect"
    / "multi_attack_training.py"
)
SPEC = importlib.util.spec_from_file_location("multi_attack_training", SCRIPT)
assert SPEC and SPEC.loader
MAT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MAT
SPEC.loader.exec_module(MAT)


# ============================================================
# STRUCTURAL TESTS — logistic threshold, scenario signature, recap
# ============================================================

def test_logistic_threshold_uses_custom_steepness():
    midpoint = 0.5
    assert MAT.logistic_threshold_score(midpoint, midpoint, 12.0) == 0.5

    soft = MAT.logistic_threshold_score(0.6, midpoint, 2.0)
    sharp = MAT.logistic_threshold_score(0.6, midpoint, 20.0)
    assert sharp > soft


@pytest.mark.parametrize("steepness", [0.0, -1.0, float("nan"), float("inf")])
def test_logistic_threshold_rejects_invalid_steepness(steepness):
    with pytest.raises(ValueError):
        MAT.logistic_threshold_score(0.5, 0.5, steepness)


def test_scenario_signature_uses_configured_shape_and_selection():
    bilinear = MAT._select_scenario_signature(0.5, 0.5)
    nearest = MAT._select_scenario_signature(
        0.5, 0.5, selection="nearest",
    )
    floor = MAT._select_scenario_signature(
        0.5, 0.5, selection="floor",
    )
    configured = MAT._select_scenario_signature(
        0.5,
        0.5,
        k_min=2.0,
        k_max=4.0,
        x0_min=0.1,
        x0_max=0.2,
        smoothstep_stress=False,
    )

    assert len({bilinear.k, nearest.k, floor.k}) > 1
    assert 2.0 <= configured.k <= 4.0
    assert 0.1 <= configured.x0 <= 0.2
    assert configured.k != bilinear.k


def test_attack_encoding_uses_scenario_overrides():
    factors = (8.0, False, 0.01, 0.6, 4.0, 0.5, 10.0)
    baseline = MAT.encode_attack_factors(*factors, profile_severity=0.8)
    customized = MAT.encode_attack_factors(
        *factors,
        profile_severity=0.8,
        scenario_k_min=2.0,
        scenario_k_max=4.0,
        scenario_x0_min=0.1,
        scenario_x0_max=0.2,
        scenario_selection="floor",
        smoothstep_stress=False,
    )
    assert 0.0 <= customized <= 1.0
    assert customized != baseline


def test_recap_formula_honors_custom_signatures_and_weights():
    baseline = MAT.recap_formula(0.5, 25.0, 0.25)
    customized = MAT.recap_formula(
        0.5,
        25.0,
        0.25,
        reward_scale=100.0,
        component_k=12.0,
        component_x0=0.25,
        reward_k=4.0,
        reward_x0=0.25,
        weight_reduction=0.8,
        weight_reward=0.1,
        weight_congestion=0.1,
    )
    assert customized["recap"] != baseline["recap"]
    assert customized["recap"] == pytest.approx(
        0.8 * customized["reduction"]
        + 0.1 * customized["reward_norm"]
        + 0.1 * customized["congestion"]
    )
    assert 0.0 <= customized["recap"] <= 1.0


@pytest.mark.parametrize(
    "weights",
    [
        (0.8, 0.3, 0.0),
        (-0.1, 0.6, 0.5),
        (float("nan"), 0.5, 0.5),
    ],
)
def test_recap_formula_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        MAT.recap_formula(
            0.5,
            25.0,
            0.25,
            weight_reduction=weights[0],
            weight_reward=weights[1],
            weight_congestion=weights[2],
        )


@pytest.mark.parametrize("value", ["nan,0.5,0.5", "inf,0,1", "-0.1,0.6,0.5"])
def test_cli_recap_weights_reject_non_finite_or_negative_values(value):
    with pytest.raises(MAT.argparse.ArgumentTypeError):
        MAT._weights_triplet(value)


def test_bounded_float_rejects_nan():
    with pytest.raises(MAT.argparse.ArgumentTypeError):
        MAT._bounded_float(0.0, 1.0)("nan")


# ============================================================
# STRUCTURAL TESTS — RATIO PRIMITIVES
# ============================================================

@pytest.mark.parametrize("value,expected", [
    (-1.0, 0.0),
    (0.0, 0.0),
    (0.5, 0.5),
    (1.0, 1.0),
    (2.0, 1.0),
])
def test_clamp_unit_bounds(value, expected):
    assert MAT.clamp_unit(value) == expected


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_clamp_unit_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        MAT.clamp_unit(bad)


def test_safe_ratio_basic():
    assert MAT.safe_ratio(10.0, 2.0) == 5.0
    assert MAT.safe_ratio(0.0, 5.0) == 0.0


def test_safe_ratio_guards_tiny_denominator():
    assert MAT.safe_ratio(5.0, 0.0) == 0.0
    assert MAT.safe_ratio(5.0, 1e-15) == 0.0
    assert MAT.safe_ratio(5.0, 1e-15, default=7.0) == 7.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_safe_ratio_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        MAT.safe_ratio(bad, 1.0)
    with pytest.raises(ValueError):
        MAT.safe_ratio(1.0, bad)


def test_clamped_ratio_bounds():
    assert MAT.clamped_ratio(5.0, 10.0) == 0.5
    assert MAT.clamped_ratio(-5.0, 10.0) == 0.0
    assert MAT.clamped_ratio(25.0, 10.0) == 1.0
    assert MAT.clamped_ratio(1.0, 0.0) == 0.0


def test_inverted_ratio_direction():
    assert MAT.inverted_ratio(10.0, 20.0) == 0.5
    assert MAT.inverted_ratio(20.0, 20.0) == 0.0
    assert MAT.inverted_ratio(0.0, 20.0) == 1.0
    assert MAT.inverted_ratio(30.0, 20.0) == 0.0


@pytest.mark.parametrize("reference", [0.0, -1.0, -20.0])
def test_inverted_ratio_rejects_non_positive_reference(reference):
    with pytest.raises(ValueError):
        MAT.inverted_ratio(1.0, reference)


# ============================================================
# STRUCTURAL TESTS — POWER ("FACTORIAL") PRIMITIVES
# ============================================================

def test_safe_power_basic():
    assert MAT.safe_power(2.0, 3.0) == 8.0
    assert MAT.safe_power(0.5, 2.0) == 0.25
    assert MAT.safe_power(9.0, 0.5) == pytest.approx(3.0)
    assert MAT.safe_power(0.0, 4.0) == 0.0


def test_safe_power_allows_negative_base_with_integer_exponent():
    assert MAT.safe_power(-2.0, 2.0) == 4.0
    assert MAT.safe_power(-2.0, 3.0) == -8.0


@pytest.mark.parametrize("exponent", [0.5, 1.5, 2.5])
def test_safe_power_rejects_negative_base_fractional_exponent(exponent):
    with pytest.raises(ValueError):
        MAT.safe_power(-2.0, exponent)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_safe_power_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        MAT.safe_power(bad, 2.0)
    with pytest.raises(ValueError):
        MAT.safe_power(2.0, bad)


# ============================================================
# STRUCTURAL TESTS — PER-FACTOR PRESSURE HELPERS
# ============================================================

def test_latency_pressure_maps_budget_to_one():
    assert MAT.latency_pressure(0.0, 5.0) == 0.0
    assert MAT.latency_pressure(2.5, 5.0) == 0.5
    assert MAT.latency_pressure(5.0, 5.0) == 1.0
    assert MAT.latency_pressure(10.0, 5.0) == 1.0


def test_latency_pressure_guards_zero_budget():
    assert MAT.latency_pressure(1.0, 0.0) == 1.0


def test_validity_pressure():
    assert MAT.validity_pressure(True) == 0.0
    assert MAT.validity_pressure(False) == 1.0


def test_ber_pressure_log_scale():
    assert MAT.ber_pressure(1e-6) == 0.0
    assert MAT.ber_pressure(1e-1) == pytest.approx(1.0)
    # 1e-3.5 is the midpoint in log space
    assert MAT.ber_pressure(10 ** -3.5) == pytest.approx(0.5)
    # Outside the [1e-6, 1e-1] band the value saturates
    assert MAT.ber_pressure(1e-12) == 0.0
    assert MAT.ber_pressure(1.0) == 1.0


def test_packet_error_pressure():
    assert MAT.packet_error_pressure(0.0) == 0.0
    assert MAT.packet_error_pressure(0.5) == 0.5
    assert MAT.packet_error_pressure(1.5) == 1.0


def test_snr_pressure_inverted_scale():
    assert MAT.snr_pressure(20.0) == 0.0
    assert MAT.snr_pressure(10.0) == 0.5
    assert MAT.snr_pressure(0.0) == 1.0
    assert MAT.snr_pressure(30.0) == 0.0   # above 20 dB saturates
    assert MAT.snr_pressure(-10.0) == 1.0  # below 0 dB saturates


def test_load_pressure():
    assert MAT.load_pressure(50.0, 100.0) == 0.5
    assert MAT.load_pressure(0.0, 100.0) == 0.0
    assert MAT.load_pressure(150.0, 100.0) == 1.0


# ============================================================
# STRUCTURAL TESTS — FORMULA COMPOSITION
# ============================================================

def test_degree_of_saturation_uses_safe_ratio_and_preserves_oversaturation():
    # X may exceed 1 for oversaturated conditions
    assert MAT.degree_of_saturation(150.0, 100.0) == pytest.approx(1.5)
    assert MAT.degree_of_saturation(50.0, 100.0) == pytest.approx(0.5)
    assert MAT.degree_of_saturation(-5.0, 100.0) == 0.0
    # Zero capacity must not raise
    assert MAT.degree_of_saturation(1.0, 0.0) == pytest.approx(1.0)


def test_green_fraction_returns_clamped_ratio():
    assert MAT.green_fraction([0, 2, 1, 3]) == 0.5
    assert MAT.green_fraction([0, 2, 4, 6]) == 1.0
    assert MAT.green_fraction([1, 3, 5, 7]) == 0.0
    assert MAT.green_fraction([]) == 0.0


def test_safe_braking_gap_uses_safe_power():
    # v=10, tau=1, a=5 -> 10 + 100/10 = 20
    assert MAT.safe_braking_gap(10.0, 1.0, 5.0) == pytest.approx(20.0)
    assert MAT.safe_braking_gap(0.0, 1.0, 5.0) == 0.0
    assert MAT.safe_braking_gap(-3.0, 1.0, 5.0) == 0.0


@pytest.mark.parametrize("decel", [0.0, -1.0, -4.5])
def test_safe_braking_gap_rejects_non_positive_decel(decel):
    with pytest.raises(ValueError):
        MAT.safe_braking_gap(10.0, 1.0, decel)


def test_bpr_volume_delay_uses_safe_power():
    # X=1 -> 1 + 0.15*1^4 = 1.15
    assert MAT.bpr_volume_delay(1.0) == pytest.approx(1.15)
    # X=2 -> 1 + 0.15*16 = 3.4
    assert MAT.bpr_volume_delay(2.0) == pytest.approx(3.4)
    # X=0 -> free-flow
    assert MAT.bpr_volume_delay(0.0) == pytest.approx(1.0)
    # Negative X clamps to 0
    assert MAT.bpr_volume_delay(-1.0) == pytest.approx(1.0)


def test_webster_uniform_delay_uses_ratio_and_power():
    # 0.5*60*(1-0.5)^2 / (1 - 0.5*0.5) = 0.5*60*0.25 / 0.75 = 10.0
    assert MAT.webster_uniform_delay(0.5, 0.5) == pytest.approx(10.0)
    # g=1, X=0 -> numerator is 0 -> 0.0
    assert MAT.webster_uniform_delay(0.0, 1.0) == pytest.approx(0.0)
    # Saturated g=1, X=1 -> denominator ~0 -> inf
    assert MAT.webster_uniform_delay(1.0, 1.0) == float("inf")
    # Out-of-range g/X are clamped to [0, 1] before evaluation
    assert MAT.webster_uniform_delay(2.0, 1.5) == float("inf")


def test_encode_attack_factors_matches_separated_primitives():
    """encode_attack_factors must match the composed primitive values."""
    args = dict(
        latency_ms=2.5,
        valid=True,
        residual_ber=1e-4,
        packet_error_prob=0.2,
        snr_db=15.0,
        load_ratio=0.4,
        latency_budget_ms=5.0,
        profile_severity=0.5,
    )
    encoded = MAT.encode_attack_factors(**args)

    lat_p = MAT.latency_pressure(args["latency_ms"], args["latency_budget_ms"])
    val_p = MAT.validity_pressure(args["valid"])
    ber_p = MAT.ber_pressure(args["residual_ber"])
    pe_p = MAT.packet_error_pressure(args["packet_error_prob"])
    snr_p = MAT.snr_pressure(args["snr_db"])
    load_p = MAT.clamp_unit(args["load_ratio"])
    sev_p = MAT.clamp_unit(args["profile_severity"])

    weighted = (
        0.25 * lat_p + 0.20 * val_p + 0.10 * ber_p + 0.10 * pe_p
        + 0.10 * snr_p + 0.05 * load_p + 0.20 * sev_p
    )
    signature = MAT._select_scenario_signature(lat_p, pe_p)
    expected = MAT._normalized_logistic(weighted, signature)
    assert encoded == pytest.approx(expected)


def test_profile_severity_uses_inverted_snr_and_demand_deviation():
    low = MAT.AttackProfile("x", "N-clear", 1.0, 20.0, 5.0)   # benign
    high = MAT.AttackProfile("x", "N-snow", 0.5, 0.0, 5.0)    # harsh
    assert MAT.profile_severity(low) == pytest.approx(0.0)
    assert MAT.profile_severity(high) == pytest.approx(1.0)
    # Halfway on SNR (10 dB) and half demand deviation (0.75x):
    mid = MAT.AttackProfile("x", "N-rain", 0.75, 10.0, 5.0)
    assert MAT.profile_severity(mid) == pytest.approx(0.6 * 0.5 + 0.4 * 0.5)


def test_speed_from_saturation_matches_inline_reducer():
    """speed = free_flow * max(0.1, 1 - 0.5 * min(1, x))."""
    ff = 15.0
    # x = 0 → full speed
    assert MAT.speed_from_saturation(0.0, ff) == pytest.approx(ff)
    # x = 1 → half speed
    assert MAT.speed_from_saturation(1.0, ff) == pytest.approx(ff * 0.5)
    # x > 1 → clamped to half speed (not further reduced)
    assert MAT.speed_from_saturation(3.0, ff) == pytest.approx(ff * 0.5)
    # x < 0 → clamped to full speed
    assert MAT.speed_from_saturation(-1.0, ff) == pytest.approx(ff)


# ============================================================
# DOMAIN TESTS — semantics borrowed from synthetic_dataset.py
# ============================================================
# The synthetic tensor pipeline exposes the following columns:
#     travel_time_s, queue_veh, waiting_time_s, throughput_vph,
#     mean_aoi_ms, delivery_ratio,
#     K_ctrl, K_comm, K_nat, K_dem,
#     severity, true_value
# Each K_* is a bounded [0, 1] penalty multiplier (0 = ideal, 1 = worst).
# The tests below pin the same domain contract on the multi-attack
# per-factor pressures.

def test_load_pressure_matches_K_ctrl_semantics():
    """K_ctrl is the controller-side saturation penalty q/c in [0, 1].

    The synthetic dataset treats K_ctrl as a bounded penalty multiplier;
    ``load_pressure`` must behave the same way: monotonic, bounded at 1.
    """
    pressures = [MAT.load_pressure(q, 100.0)
                 for q in (0, 25, 50, 75, 100, 150)]
    # Monotonic non-decreasing
    assert pressures == sorted(pressures)
    # Bounded in [0, 1] like every K_* column
    assert all(0.0 <= p <= 1.0 for p in pressures)
    # Saturation boundary: q == c → 1.0, matching the K_ctrl column max
    assert pressures[4] == pytest.approx(1.0)


def test_snr_pressure_matches_K_comm_semantics():
    """K_comm is the comm-quality penalty; snr_pressure must be its inverse.

    Low SNR → high penalty, high SNR → low penalty.  K_comm in the synthetic
    dataset is 0 in ideal conditions and 1 at the worst channel.
    """
    ideal = MAT.snr_pressure(20.0)     # reference; K_comm should be 0
    degraded = MAT.snr_pressure(10.0)
    worst = MAT.snr_pressure(0.0)
    assert ideal == 0.0
    assert degraded == pytest.approx(0.5)
    assert worst == 1.0
    # Monotonically increasing as SNR drops
    values = [MAT.snr_pressure(snr) for snr in (30, 20, 10, 0, -10)]
    assert values == sorted(values)


def test_ber_and_packet_error_pressures_are_monotonic_comm_penalties():
    """Both BER and packet-error pressures contribute to K_comm-like pressure.

    Higher BER / higher packet error ⇒ higher penalty.  They must also stay
    in [0, 1] to remain comparable to the synthetic dataset's K_comm column.
    """
    ber_values = [MAT.ber_pressure(b) for b in (1e-6, 1e-5, 1e-4, 1e-3, 1e-1)]
    assert ber_values == sorted(ber_values)
    assert all(0.0 <= v <= 1.0 for v in ber_values)

    pe_values = [MAT.packet_error_pressure(p) for p in (0.0, 0.1, 0.5, 1.0)]
    assert pe_values == sorted(pe_values)
    assert pe_values[0] == 0.0
    assert pe_values[-1] == 1.0


def test_validity_pressure_is_complement_of_delivery_ratio():
    """delivery_ratio ∈ [0, 1] in the synthetic dataset.

    ``validity_pressure`` returns 0 for a valid datagram, 1 for an invalid
    one — the exact complement of ``delivery_ratio`` (which is 1 for a
    delivered datagram, 0 for a lost one).  So ``validity_pressure(True)``
    must equal ``1 - delivery_ratio(True) == 0``.
    """
    assert MAT.validity_pressure(True) == pytest.approx(1.0 - 1.0)
    assert MAT.validity_pressure(False) == pytest.approx(1.0 - 0.0)
    # Combining the two must always equal 1.0 (delivery + loss)
    for valid in (True, False):
        delivery = 1.0 if valid else 0.0
        assert MAT.validity_pressure(valid) + delivery == pytest.approx(1.0)


def test_latency_pressure_mirrors_mean_aoi_staleness():
    """mean_aoi_ms is Age-of-Information; latency_pressure is its normalized form.

    Both measure staleness.  A packet at the latency budget has 100%
    staleness pressure (pressure == 1), matching an AoI equal to the
    budget.  A freshly delivered packet (AoI == 0) has zero pressure.
    """
    budget = 5.0
    # No latency → no staleness
    assert MAT.latency_pressure(0.0, budget) == 0.0
    # AoI == budget → AoI pressure == 1
    assert MAT.latency_pressure(budget, budget) == 1.0
    # Strict monotonicity across the range
    samples = [MAT.latency_pressure(t, budget) for t in (0, 1, 2, 3, 4, 5)]
    assert samples == sorted(samples)


def test_profile_severity_equates_to_synthetic_severity_column():
    """The synthetic dataset exposes a ``severity`` column in [0, 1].

    ``profile_severity`` must produce the same range for the same reason:
    zero for a benign profile, one for a maximally harsh profile, and
    strictly monotonic as SNR drops or demand deviates.
    """
    benign = MAT.AttackProfile("x", "N-clear", 1.0, 20.0, 5.0)
    harsh = MAT.AttackProfile("x", "N-snow", 0.5, 0.0, 5.0)
    assert MAT.profile_severity(benign) == pytest.approx(0.0)
    assert MAT.profile_severity(harsh) == pytest.approx(1.0)

    # Monotone in SNR at fixed demand
    snrs = [20.0, 15.0, 10.0, 5.0, 0.0]
    severities = [
        MAT.profile_severity(
            MAT.AttackProfile("x", "N-rain", 1.0, snr, 5.0)
        )
        for snr in snrs
    ]
    assert severities == sorted(severities)
    assert all(0.0 <= s <= 1.0 for s in severities)

    # Monotone in demand deviation at fixed SNR
    demand = [1.0, 0.9, 0.8, 0.7, 0.5]
    dsevs = [
        MAT.profile_severity(
            MAT.AttackProfile("x", "N-rain", d, 10.0, 5.0)
        )
        for d in demand
    ]
    # As demand gets more abnormal (1.0 → 0.5), severity must rise
    assert dsevs == sorted(dsevs)


def test_encoded_attack_factors_combine_K_style():
    """Multi-attack encoding is a K-weighted blend, like combining K_* factors.

    The synthetic pipeline uses independent K_ctrl/K_comm/K_nat/K_dem factors
    that combine into the output columns.  The encoder must likewise produce
    a bounded combined pressure that is monotone in each input.
    """
    base = dict(
        latency_ms=2.5, valid=True, residual_ber=1e-4,
        packet_error_prob=0.2, snr_db=15.0, load_ratio=0.4,
        latency_budget_ms=5.0, profile_severity=0.5,
    )
    baseline = MAT.encode_attack_factors(**base)
    assert 0.0 <= baseline <= 1.0

    # Worse SNR ⇒ higher pressure (K_comm side)
    worse_snr = MAT.encode_attack_factors(**{**base, "snr_db": 5.0})
    assert worse_snr > baseline

    # Higher latency ⇒ higher pressure (K_dem side)
    worse_lat = MAT.encode_attack_factors(**{**base, "latency_ms": 4.5})
    assert worse_lat > baseline

    # Worse BER ⇒ higher pressure (K_comm side)
    worse_ber = MAT.encode_attack_factors(**{**base, "residual_ber": 1e-2})
    assert worse_ber > baseline

    # Worse packet error ⇒ higher pressure (K_comm side)
    worse_pe = MAT.encode_attack_factors(**{**base, "packet_error_prob": 0.6})
    assert worse_pe > baseline

    # Higher severity ⇒ higher pressure (K_nat side)
    worse_sev = MAT.encode_attack_factors(**{**base, "profile_severity": 0.9})
    assert worse_sev > baseline


def test_bpr_delay_grows_faster_than_webster_with_saturation():
    """The synthetic pipeline exposes both delay metrics; both must grow with X.

    Unlike Webster (which clamps X to 1), BPR continues to grow for X > 1,
    matching the synthetic dataset's ability to score very congested rows
    with travel_time_s >> free-flow travel time.
    """
    for x in (0.5, 1.0, 2.0, 3.0):
        assert MAT.bpr_volume_delay(x) > MAT.bpr_volume_delay(0.0)
    # Webster clamps at 1 so X=2 and X=1 return the same value
    assert MAT.webster_uniform_delay(1.0, 0.5) == MAT.webster_uniform_delay(2.0, 0.5)


def test_speed_from_saturation_mirrors_travel_time_inflation():
    """``travel_time_s`` grows as speed drops — the reducer must do the same.

    ``speed_from_saturation`` returns ``free_flow * (1 - 0.5 * min(1, x))``.
    Both endpoints match the synthetic dataset's convention: X=0 → full
    speed (free-flow travel time), X>=1 → heavily reduced (long travel
    time).
    """
    ff = 15.0
    assert MAT.speed_from_saturation(0.0, ff) == pytest.approx(ff)
    assert MAT.speed_from_saturation(1.0, ff) == pytest.approx(ff * 0.5)
    # Saturation beyond 1 clamps, so speed stays at the 50%-reduced value
    assert MAT.speed_from_saturation(3.0, ff) == pytest.approx(ff * 0.5)
    # Monotonically non-increasing in saturation
    speeds = [MAT.speed_from_saturation(x, ff) for x in (0, 0.25, 0.5, 0.75, 1.0)]
    assert speeds == sorted(speeds, reverse=True)


def test_ratio_power_primitives_are_self_consistent():
    """Cross-check the composition identity used throughout the domain.

    For every positive base ``b`` and exponent ``e``, ``safe_power(b, e)``
    must equal the direct ``b ** e``.  This pins the numerics so domain
    formulas like ``v^2 / (2*a)`` and ``X^beta`` remain identical to the
    synthetic pipeline's expectations.
    """
    for b in (0.25, 0.5, 1.0, 2.0, 4.0):
        for e in (0.5, 1.0, 2.0, 4.0):
            assert MAT.safe_power(b, e) == pytest.approx(b ** e, rel=1e-12)


def test_clamped_ratio_matches_division_in_safe_range():
    """Where the denominator is comfortably non-zero, ``clamped_ratio`` is exact.

    The synthetic dataset normalizes many ratios into ``K_*`` columns using
    ``min(1, a/b)``; ``clamped_ratio`` must give the identical value inside
    the safe range so the two pipelines agree on scores.
    """
    for num, den in ((0.0, 100.0), (25.0, 100.0), (50.0, 100.0), (75.0, 100.0)):
        assert MAT.clamped_ratio(num, den) == pytest.approx(num / den)
        # and identical to min(1, num/den)
        assert MAT.clamped_ratio(num, den) == pytest.approx(min(1.0, num / den))
