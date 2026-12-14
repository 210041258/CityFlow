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
