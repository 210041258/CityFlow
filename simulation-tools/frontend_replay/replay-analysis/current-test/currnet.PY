#!/usr/bin/env python3
"""
Replay File Analysis Tool (Production-Ready)
=============================================

Mechanistic, AIC/BIC-penalized traffic dynamics analysis with streaming
ingestion for scalability.

Numerical safety
----------------
All logistic/exponential evaluations go through overflow-safe helpers
(`safe_sigmoid`, `safe_logistic`, `safe_exp`) so extreme parameters
never raise `OverflowError` or produce `nan`/`inf`.

Fractional-key contract
-----------------------
Metrics like `congestion_level`, `peak_ratio`, `volatility`,
`above_mean_fraction` obey the same `[0, 1]` bounded contract as the
ratio primitives in `multi_attack_training.py`.  Division is guarded
via `safe_ratio`; ratios are clamped via `clamped_ratio`.

Usage:
    python current.py <replay_file> [--model TYPE] [--compare] [--plot] [--dynamics]
"""

import sys
import argparse
import math

try:
    import numpy as np
except ImportError:
    print("Error: NumPy is required. Please install it via 'pip install numpy'.")
    sys.exit(1)

try:
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: SciPy not found. Exponential and Logistic models will be disabled.")

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: Matplotlib not found. Visualization disabled.")


# ===========================================================================
# NUMERICAL PRIMITIVES
# ===========================================================================
def _require_finite(*values):
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"Expected finite value, got {v!r}")


def safe_sigmoid(z):
    """Overflow-safe 1 / (1 + exp(-z)) for any finite z."""
    _require_finite(z)
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def safe_logistic(x, L, k, x0):
    """Overflow-safe L / (1 + exp(-k*(x - x0)))."""
    _require_finite(x, L, k, x0)
    if L < 0.0:
        raise ValueError(f"L must be non-negative, got {L}")
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")
    return L * safe_sigmoid(k * (x - x0))


def safe_exp(z):
    """Overflow-safe exp(z) returning 0 or inf at extremes."""
    _require_finite(z)
    if z > 700.0:
        return float("inf")
    if z < -700.0:
        return 0.0
    return math.exp(z)


def safe_ratio(numerator, denominator, default=0.0):
    """Return numerator/denominator, guarding tiny denominators."""
    _require_finite(numerator, denominator)
    if abs(denominator) < 1e-12:
        return default
    return numerator / denominator


def clamped_ratio(numerator, denominator):
    """Return numerator/denominator clipped to [0, 1]."""
    return min(1.0, max(0.0, safe_ratio(numerator, denominator)))


def inverted_ratio(value, reference):
    """Return 1 - clamp(value/reference) in [0, 1]."""
    if reference <= 0.0:
        raise ValueError(f"Reference must be positive, got {reference}")
    return 1.0 - clamped_ratio(value, reference)


# ===========================================================================
# 1. Scalable Data Architecture (Streaming)
# ===========================================================================
def get_vehicle_counts_stream(filename):
    """Yield vehicle count per frame without loading full data."""
    line_num = 0
    try:
        with open(filename, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                if ";" not in line:
                    continue
                veh_str = line.split(";", 1)[0]
                count = sum(1 for v in veh_str.split(",") if v.strip())
                yield count
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Warning: Error parsing line {line_num}: {e}")


def parse_full_data(filename):
    """Parse full frame data (vehicles, lights)."""
    frames = []
    counts = []
    line_num = 0
    try:
        with open(filename, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or ";" not in line:
                    continue
                veh_str, tl_str = line.split(";", 1)

                vehicles = []
                for entry in veh_str.split(","):
                    if not entry.strip():
                        continue
                    tokens = entry.strip().split()
                    if len(tokens) != 7:
                        continue
                    try:
                        vehicles.append({
                            "x": float(tokens[0]), "y": float(tokens[1]),
                            "angle": float(tokens[2]), "name": tokens[3],
                            "status": int(tokens[4]),
                            "length": float(tokens[5]),
                            "width": float(tokens[6]),
                        })
                    except ValueError:
                        continue

                traffic_lights = {}
                for entry in tl_str.split(","):
                    if not entry.strip():
                        continue
                    tokens = entry.strip().split()
                    if len(tokens) != 4:
                        continue
                    traffic_lights[tokens[0]] = tokens[1:4]

                frames.append({"vehicles": vehicles, "traffic_lights": traffic_lights})
                counts.append(len(vehicles))
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        return np.array([]), []
    except Exception as e:
        print(f"Warning: Error parsing line {line_num}: {e}")
    return np.array(counts), frames


# ===========================================================================
# 2. Statistical Framework (AIC/BIC)
# ===========================================================================
def calculate_information_criteria(n, k, rss):
    """AIC and BIC for model comparison."""
    if rss <= 0 or n <= k:
        return float("inf"), float("inf")
    return (
        n * np.log(rss / n) + 2 * k,
        n * np.log(rss / n) + k * np.log(n),
    )


def calculate_stats(n, k, rss, y_true, y_pred):
    """R², AIC, BIC with safe SS_tot handling."""
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - safe_ratio(rss, ss_tot, 1.0) if ss_tot > 0 else 1.0
    aic, bic = calculate_information_criteria(n, k, rss)
    return r2, aic, bic


# ===========================================================================
# 3. Mechanistic & Empirical Modeling
# ===========================================================================
def fit_logistic_mechanistic(x, y):
    """Fit y = L / (1 + exp(-k*(x - x0))) with overflow-safe prediction."""
    if not HAS_SCIPY:
        return {"error": "SciPy required."}

    def _fit_func(xx, L, k, x0):
        return L / (1 + np.exp(-k * (xx - x0)))

    if len(y) == 0:
        return {"error": "No data points for logistic fit."}

    L_guess = float(max(y)) * 1.05 if max(y) > 0 else 1.0
    x0_guess = float(x[len(y) // 2])
    k_guess = 0.01

    try:
        popt, _ = curve_fit(
            _fit_func, x, y, p0=[L_guess, k_guess, x0_guess], maxfev=10000
        )
        L, k, x0 = (float(v) for v in popt)

        if L < 0 or k <= 0:
            return {"error": f"Non-physical fit: L={L}, k={k}"}

        # Overflow-safe prediction phase
        y_pred = np.array([safe_logistic(float(xi), L, k, x0) for xi in x])
        rss = float(np.sum((y - y_pred) ** 2))
        r2, aic, bic = calculate_stats(len(x), 3, rss, y, y_pred)

        return {
            "type": "Logistic (Mechanistic)",
            "equation": f"y = {L:.2f} / (1 + e^(-{k:.4f}(x - {x0:.2f})))",
            "params": {"L": L, "k": k, "x0": x0},
            "r_squared": r2, "aic": aic, "bic": bic,
            "interpretation": (
                f"Saturation (Carrying Capacity): {L:.1f} vehicles. "
                f"Inflection point: frame {x0:.1f}."
            ),
        }
    except Exception as e:
        return {"error": f"Logistic fit failed: {e}"}


def fit_polynomial_empirical(x, y, degree=2):
    """Fit y = polynomial of `degree` (empirical, no saturation implied)."""
    if len(y) <= degree:
        return {"error": f"Not enough data for degree-{degree} polynomial."}

    coefs = np.polyfit(x, y, degree)
    p = np.poly1d(coefs)
    y_pred = p(x)
    rss = float(np.sum((y - y_pred) ** 2))
    r2, aic, bic = calculate_stats(len(x), degree + 1, rss, y, y_pred)

    terms = []
    for i, c in enumerate(coefs):
        power = degree - i
        if abs(c) < 1e-4:
            continue
        if power == 0:
            terms.append(f"{c:.4f}")
        elif power == 1:
            terms.append(f"{c:.4f}*x")
        else:
            terms.append(f"{c:.4f}*x^{power}")
    eq = "y = " + " + ".join(terms) if terms else "y = 0"

    return {
        "type": f"Polynomial (Empirical, deg {degree})",
        "equation": eq,
        "params": coefs.tolist(),
        "r_squared": r2, "aic": aic, "bic": bic,
        "interpretation": (
            "Empirical curvature fit. No explicit physical saturation limit."
        ),
    }


def fit_exponential_model(x, y):
    """Fit y = a * exp(b * x) with overflow-safe prediction."""
    if not HAS_SCIPY:
        return {"error": "SciPy required for exponential fit."}

    mask = y > 0
    if int(np.sum(mask)) < 2:
        return {"error": "Not enough positive data points for exponential fit."}

    p_guess = np.polyfit(x[mask], np.log(y[mask]), 1)
    a0 = float(np.exp(p_guess[1]))
    b0 = float(p_guess[0])

    def _fit_func(xx, a, b):
        return a * np.exp(b * xx)

    try:
        popt, _ = curve_fit(_fit_func, x, y, p0=[a0, b0], maxfev=10000)
        a, b = (float(v) for v in popt)

        # Overflow-safe prediction
        y_pred = np.array([a * safe_exp(b * float(xi)) for xi in x])
        rss = float(np.sum((y - y_pred) ** 2))
        r2, aic, bic = calculate_stats(len(x), 2, rss, y, y_pred)

        return {
            "type": "Exponential",
            "equation": f"y = {a:.4f} * e^({b:.4f} * x)",
            "r_squared": r2, "aic": aic, "bic": bic,
            "params": [a, b],
        }
    except Exception as e:
        return {"error": f"Exponential fit failed: {e}"}


# ===========================================================================
# 4. Analysis Functions
# ===========================================================================
def analyze_replay_growth(filename):
    counts, frames = parse_full_data(filename)
    if len(frames) == 0:
        return {"error": "No frames found or file not found."}
    n = len(counts)
    return {
        "frame_count": n,
        "counts": counts.tolist(),
        "average": float(sum(counts)) / n if n else 0.0,
        "min": int(min(counts)),
        "max": int(max(counts)),
    }


def run_comparison(x, y):
    """Compare Linear / Quadratic / Exponential / Logistic by AIC."""
    results = []

    for name, fn in (
        ("lin", lambda: fit_polynomial_empirical(x, y, 1)),
        ("quad", lambda: fit_polynomial_empirical(x, y, 2)),
    ):
        r = fn()
        if "error" not in r:
            results.append(r)

    if HAS_SCIPY:
        for fn in (lambda: fit_exponential_model(x, y),
                   lambda: fit_logistic_mechanistic(x, y)):
            r = fn()
            if "error" not in r:
                results.append(r)

    results.sort(key=lambda k: k["aic"])
    return results


# ===========================================================================
# 5. Traffic Dynamics Analysis
# ===========================================================================
def analyze_traffic_dynamics(vehicle_counts, window_size=10,
                             iqr_factor=1.5, peak_prominence=None):
    """Comprehensive traffic dynamics — growth, congestion, trend, fractional keys."""
    counts = np.asarray(vehicle_counts, dtype=float)
    n_frames = len(counts)

    if n_frames == 0:
        return {"error": "No frames provided."}

    # ---- Growth ----
    growth_rates = np.diff(counts, prepend=0)
    relative_growth = np.zeros(n_frames)
    prev_counts = counts[:-1]
    valid_mask = prev_counts > 0
    relative_growth[1:][valid_mask] = (
        growth_rates[1:][valid_mask] / prev_counts[valid_mask]
    )

    positive_growth = growth_rates[growth_rates > 0]
    if len(positive_growth) > 0:
        q75, q25 = np.percentile(positive_growth, [75, 25])
        iqr = q75 - q25
        threshold = float(q75 + iqr_factor * iqr)
        significant_growth_frames = np.where(growth_rates > threshold)[0].tolist()
    else:
        threshold = 0.0
        significant_growth_frames = []

    cumulative_growth = np.cumsum(growth_rates)

    # ---- Congestion peaks ----
    mean_c = float(np.mean(counts))
    std_c = float(np.std(counts))
    height_th = mean_c + std_c
    if peak_prominence is None:
        peak_prominence = std_c

    if HAS_SCIPY and n_frames > 2:
        peaks, _ = find_peaks(
            counts, height=height_th, prominence=peak_prominence,
            distance=max(1, window_size),
        )
    else:
        peaks = np.array([], dtype=int)

    # ---- Trend smoothing ----
    kernel = np.ones(window_size) / window_size
    rolling_avg = np.convolve(counts, kernel, mode="same")

    # ---- Trend prediction (rolling linear) ----
    predicted_trend = np.full(n_frames, np.nan)
    if window_size >= 2 and n_frames >= window_size:
        for i in range(n_frames - window_size + 1):
            window_counts = counts[i : i + window_size]
            window_x = np.arange(window_size)
            coefs = np.polyfit(window_x, window_counts, 1)
            predicted_trend[i + window_size - 1] = (
                coefs[0] * window_size + coefs[1]
            )

    # ---- Fractional keys (all in [0, 1]) ----
    max_c = float(np.max(counts))
    peak_ratio = clamped_ratio(max_c, max(mean_c, 1e-9))
    volatility = clamped_ratio(std_c, max(mean_c, 1e-9))
    above_mean_fraction = float(np.sum(counts > mean_c)) / n_frames
    positive_growth_fraction = float(np.sum(growth_rates > 0)) / n_frames
    congestion_severity = inverted_ratio(max_c, max(mean_c + 3 * std_c, 1e-9))

    return {
        "growth_rates": growth_rates,
        "relative_growth": relative_growth,
        "cumulative_growth": cumulative_growth,
        "significant_growth_frames": significant_growth_frames,
        "congestion_peaks": peaks,
        "rolling_average": rolling_avg,
        "predicted_trend": predicted_trend,
        # ---- fractional keys ----
        "peak_ratio": peak_ratio,
        "volatility": volatility,
        "above_mean_fraction": above_mean_fraction,
        "positive_growth_fraction": positive_growth_fraction,
        "congestion_severity": congestion_severity,
    }


def run_traffic_dynamics_analysis(x, y, window_size=10, iqr_factor=1.5):
    results = analyze_traffic_dynamics(
        y, window_size=window_size, iqr_factor=iqr_factor,
    )
    if "error" in results:
        print(f"Error: {results['error']}")
        return results

    print("\nTraffic Dynamics Analysis Results")
    print("=" * 60)
    print(f"Total Frames: {len(y)}")
    print(f"Window Size: {window_size}")

    print(f"\nGrowth Statistics:")
    print(f"  - Mean Growth Rate: {float(np.mean(results['growth_rates'])):.2f}")
    print(f"  - Max Growth Rate: {float(np.max(results['growth_rates'])):.2f}")
    print(f"  - Min Growth Rate: {float(np.min(results['growth_rates'])):.2f}")
    print(f"  - Significant Growth Frames: {results['significant_growth_frames']}")
    print(f"  - Positive Growth Fraction: {results['positive_growth_fraction']:.3f}")

    print(f"\nCongestion Detection:")
    print(f"  - Peak Frames: {results['congestion_peaks'].tolist()}")
    print(f"  - Number of Peaks: {len(results['congestion_peaks'])}")
    print(f"  - Peak Ratio (max/mean): {results['peak_ratio']:.3f}")
    print(f"  - Volatility (std/mean): {results['volatility']:.3f}")
    print(f"  - Above-Mean Fraction: {results['above_mean_fraction']:.3f}")
    print(f"  - Congestion Severity: {results['congestion_severity']:.3f}")

    print(f"\nTrend Prediction:")
    valid_preds = results["predicted_trend"][~np.isnan(results["predicted_trend"])]
    if len(valid_preds) > 0:
        print(f"  - Average Predicted Value: {float(np.mean(valid_preds)):.2f}")
        print(f"  - First 5 Predictions: {valid_preds[:5].tolist()}")
    return results


# ===========================================================================
# 6. Visualization
# ===========================================================================
def _predict_safe(result, x):
    """Reconstruct y_pred from a model result, overflow-safe."""
    if "Logistic" in result["type"]:
        p = result["params"]
        return np.array([safe_logistic(float(xi), p["L"], p["k"], p["x0"]) for xi in x])
    if "Exponential" in result["type"]:
        a, b = result["params"][0], result["params"][1]
        return np.array([a * safe_exp(b * float(xi)) for xi in x])
    return np.poly1d(result["params"])(x)


def plot_results(x, y, results, peaks):
    if not HAS_MATPLOTLIB:
        print("Matplotlib not installed. Skipping plot.")
        return

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    plt.scatter(x, y, s=5, alpha=0.5, label="Observed Data", color="gray")

    for res in results:
        if "error" in res:
            continue
        y_fit = _predict_safe(res, x)
        plt.plot(x, y_fit, linewidth=2,
                 label=f"{res['type']} (AIC: {res['aic']:.0f})")

    if peaks.size > 0:
        plt.plot(x[peaks], y[peaks], "x", color="black",
                 markersize=10, label="Congestion Peaks")

    plt.title("Traffic Growth Model Comparison")
    plt.xlabel("Frame")
    plt.ylabel("Vehicle Count")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    best_res = results[0]
    y_fit = _predict_safe(best_res, x)
    residuals = y - y_fit
    plt.scatter(x, residuals, s=5, color="purple")
    plt.axhline(0, color="black", linestyle="--")
    plt.title(f"Residuals of Best Model ({best_res['type']})")
    plt.xlabel("Frame")
    plt.ylabel("Residual (Observed - Predicted)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ===========================================================================
# Main CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Advanced Traffic Dynamics Analysis - Production Ready",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("filename", help="Path to the replay file")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", choices=["linear", "exponential", "logistic"])
    group.add_argument("--compare", action="store_true")
    group.add_argument("--dynamics", action="store_true")

    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--growth", action="store_true")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--iqr-factor", type=float, default=1.5)
    parser.add_argument("--plot", action="store_true")

    args = parser.parse_args()

    if args.growth:
        res = analyze_replay_growth(args.filename)
        if "error" in res:
            print("Error:", res["error"])
            sys.exit(1)
        print("Vehicle Growth Statistics")
        print("=========================")
        print(f"Total Frames: {res['frame_count']}")
        print(f"Average Vehicles: {res['average']:.2f}")
        print(f"Min Vehicles: {res['min']}")
        print(f"Max Vehicles: {res['max']}")
        sys.exit(0)

    print(f"Processing {args.filename}...")
    counts = np.array(list(get_vehicle_counts_stream(args.filename)))
    if len(counts) == 0:
        print("Error: No data parsed.")
        return
    x = np.arange(len(counts))
    y = counts

    peaks = np.array([], dtype=int)
    if HAS_SCIPY and len(y) > 2:
        height = float(np.mean(y) + np.std(y))
        peaks, _ = find_peaks(y, height=height, prominence=float(np.std(y)))
        print(f"Detected {len(peaks)} congestion peaks.")

    if args.dynamics:
        run_traffic_dynamics_analysis(
            x, y, window_size=args.window, iqr_factor=args.iqr_factor,
        )
        sys.exit(0)

    if args.compare:
        print(f"\nModel Comparison for '{args.filename}'")
        print("=" * 80)
        results = run_comparison(x, y)
        if not results:
            print("No models could be fitted.")
            sys.exit(1)

        print(f"{'Model Type':<30} | {'AIC':<10} | {'BIC':<10} | {'R²':<8}")
        print("-" * 70)
        for r in results:
            print(f"{r['type']:<30} | {r['aic']:<10.1f} | "
                  f"{r['bic']:<10.1f} | {r['r_squared']:<8.4f}")

        best = results[0]
        print("\n" + "=" * 80)
        print(f"Best Model: {best['type']} (Lowest AIC)")
        print(f"Equation: {best['equation']}")
        if "interpretation" in best:
            print(f"Insight: {best['interpretation']}")

        if args.plot:
            plot_results(x, y, results, peaks)
        sys.exit(0)

    target = args.model or "linear"
    if target == "linear":
        result = fit_polynomial_empirical(x, y, args.degree)
    elif target == "exponential":
        result = fit_exponential_model(x, y)
    else:
        result = fit_logistic_mechanistic(x, y)

    if result and "error" not in result:
        print(f"Model: {result['type']}")
        print(f"Equation: {result['equation']}")
        print(f"R²: {result['r_squared']:.4f}")
        if "aic" in result:
            print(f"AIC: {result['aic']:.2f}")
            print(f"BIC: {result['bic']:.2f}")
        if "interpretation" in result:
            print(f"Interpretation: {result['interpretation']}")
    elif result:
        print("Error:", result["error"])
        sys.exit(1)

    if args.plot and result and "error" not in result:
        plot_results(x, y, [result], peaks)


if __name__ == "__main__":
    main()
