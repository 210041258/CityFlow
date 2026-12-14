import importlib.util
import sys
from pathlib import Path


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


def test_recap_formula_rejects_invalid_weights():
    try:
        MAT.recap_formula(0.5, 25.0, 0.25, weight_reduction=0.8,
                          weight_reward=0.3, weight_congestion=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("recap_formula accepted weights that sum above 1")
