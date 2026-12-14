import importlib.util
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
# EXISTING TESTS — logistic threshold, scenario signature, recap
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
    nearest = MAT._select_scenario_signature(0.5, 0.5, selection="nearest")
    floor = MAT._select_scenario_signature(0.5, 0.5, selection="floor")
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
# NEW: RATIO PRIMITIVES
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
# NEW: POWER ("FACTORIAL") PRIMITIVES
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
# NEW: PER-FACTOR PRESSURE HELPERS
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
# NEW: FORMULA TESTS USING THE SEPARATED PRIMITIVES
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
   
