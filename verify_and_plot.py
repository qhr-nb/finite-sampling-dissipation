from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def transition_kl_to_equilibrium(omega: np.ndarray | float, intervals: np.ndarray,
                                gamma: float = 1.0) -> np.ndarray:
    """KL divergence of sampled path law at omega from the omega=0 law."""
    omega = np.asarray(omega, dtype=float)
    intervals = np.asarray(intervals, dtype=float)
    decay = np.exp(-2.0 * gamma * intervals)
    weights = 4.0 * decay / (-np.expm1(-2.0 * gamma * intervals))
    return np.sum(weights * np.sin(0.5 * omega[..., None] * intervals) ** 2, axis=-1)


def sampled_entropy_rate(omega: np.ndarray | float, delta: float,
                         gamma: float = 1.0) -> np.ndarray:
    omega = np.asarray(omega, dtype=float)
    r2 = math.exp(-2.0 * gamma * delta)
    return 4.0 * r2 * np.sin(omega * delta) ** 2 / ((1.0 - r2) * delta)


def make_figure() -> dict[str, float | list[float]]:
    gamma = 1.0
    delta = 0.4
    omega = np.linspace(0.0, 16.0 * math.pi / delta, 5000)
    sigma_continuous = 2.0 * omega**2 / gamma
    sigma_sampled = sampled_entropy_rate(omega, delta, gamma)

    sample_times = np.array([0.0, 0.31, math.sqrt(2.0), 2.05, 2.77])
    intervals = np.diff(sample_times)
    alias_indices = np.arange(1, 1_000_001, dtype=np.int64)
    alias_frequencies = 2.0 * math.pi * alias_indices
    kl_values = transition_kl_to_equilibrium(alias_frequencies, intervals, gamma)
    minima = np.flatnonzero(
        (kl_values[1:-1] < kl_values[:-2])
        & (kl_values[1:-1] <= kl_values[2:])
    ) + 1
    minima = minima[alias_indices[minima] > 100]
    selected_minima: list[int] = []
    for candidate in minima[np.argsort(kl_values[minima])]:
        if all(abs(alias_indices[candidate] - alias_indices[chosen]) > 20_000
               for chosen in selected_minima):
            selected_minima.append(int(candidate))
        if len(selected_minima) == 4:
            break
    minima = np.array(sorted(selected_minima, key=lambda index: alias_indices[index]))

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), constrained_layout=True)
    ax = axes[0]
    ax.plot(omega * delta / math.pi, sigma_continuous,
            color="#1d3557", lw=1.8, label=r"continuous $\sigma=2\omega^2/\gamma$")
    sampled_axis = ax.twinx()
    sampled_axis.plot(omega * delta / math.pi, sigma_sampled,
                      color="#d1495b", lw=1.35, ls="--", label=r"sampled $\sigma_\Delta$")
    ax.set_xlabel(r"rotation per sample, $\omega\Delta/\pi$")
    ax.set_ylabel(r"continuous rate, $\sigma/k_{\rm B}$ (time$^{-1}$)", color="#1d3557")
    sampled_axis.set_ylabel(r"sampled rate, $\sigma_\Delta/k_{\rm B}$ (time$^{-1}$)",
                            color="#d1495b")
    ax.tick_params(axis="y", colors="#1d3557")
    sampled_axis.tick_params(axis="y", colors="#d1495b")
    ax.set_xlim(0.0, 16.0)
    ax.set_ylim(bottom=0.0)
    sampled_axis.set_ylim(bottom=0.0, top=float(np.max(sigma_sampled)) * 1.15)
    lines = ax.get_lines() + sampled_axis.get_lines()
    sampled_axis.legend(lines, [line.get_label() for line in lines], frameon=True,
                        facecolor="white", framealpha=0.95, edgecolor="none",
                        fontsize=7.0, loc="upper left")
    ax.text(0.01, 1.015, "(a)", transform=ax.transAxes, ha="left",
            va="bottom", fontweight="bold", fontsize=8.0)
    ax.text(0.04, 0.06, r"$\gamma\Delta=0.4$", transform=ax.transAxes, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    plot_step = 10
    ax.scatter(alias_frequencies[::plot_step], kl_values[::plot_step],
               s=1.0, alpha=0.35, color="#457b9d", rasterized=True)
    if len(minima):
        ax.scatter(alias_frequencies[minima], kl_values[minima], s=20,
                   marker="^", color="#e76f51", zorder=3,
                   label="near-alias frequencies")
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel(r"rotation frequency, $\omega/\gamma$ ($\gamma=1$)")
    ax.set_ylabel(r"$D_{\rm KL}(P_\omega^{\rm samp}\Vert P_0^{\rm samp})$ (nats)")
    ax.set_xlim(alias_frequencies[0], alias_frequencies[-1])
    ax.set_ylim(1e-10, 100.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
              fontsize=7.0, loc="upper right")
    ax.text(0.01, 1.015, "(b)", transform=ax.transAxes, ha="left",
            va="bottom", fontweight="bold", fontsize=8.0)
    ax.text(0.04, 0.06, "five nonuniform observation times", transform=ax.transAxes,
            fontsize=7.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(FIGURES / "aliasing_figure.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "aliasing_figure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "sample_times": sample_times.tolist(),
        "intervals": intervals.tolist(),
        "near_alias_omegas": alias_frequencies[minima].tolist(),
        "near_alias_kl_nats": kl_values[minima].tolist(),
        "figure": "figures/aliasing_figure.pdf",
    }


def monte_carlo_check(seed: int = 87421, n_pairs: int = 1_000_000) -> dict[str, float | int]:
    gamma, diffusion, delta, omega = 0.8, 1.2, 0.3, 2.3
    variance = diffusion / gamma
    decay = math.exp(-gamma * delta)
    angle = omega * delta
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    drift = decay * rotation
    q = variance * (1.0 - decay**2)

    rng = np.random.default_rng(seed)
    x = rng.normal(scale=math.sqrt(variance), size=(n_pairs, 2))
    noise = rng.normal(scale=math.sqrt(q), size=(n_pairs, 2))
    y = x @ drift.T + noise
    reverse_drift = drift.T
    residual_forward = y - x @ drift.T
    residual_reverse = y - x @ reverse_drift.T
    log_ratio = (np.sum(residual_reverse**2, axis=1)
                 - np.sum(residual_forward**2, axis=1)) / (2.0 * q)
    estimate_per_sample = float(log_ratio.mean())
    standard_error = float(log_ratio.std(ddof=1) / math.sqrt(n_pairs))
    exact_per_sample = 4.0 * decay**2 * math.sin(angle)**2 / (1.0 - decay**2)
    exact_rate = exact_per_sample / delta
    continuous_rate = 2.0 * omega**2 / gamma

    if abs(estimate_per_sample - exact_per_sample) > 6.0 * standard_error:
        raise AssertionError("Monte Carlo entropy estimate disagrees with exact formula")

    return {
        "seed": seed,
        "independent_stationary_pairs": n_pairs,
        "gamma": gamma,
        "diffusion": diffusion,
        "delta": delta,
        "omega": omega,
        "exact_discrete_kl_per_sample_nats": exact_per_sample,
        "monte_carlo_discrete_kl_per_sample_nats": estimate_per_sample,
        "monte_carlo_standard_error": standard_error,
        "exact_sampled_entropy_rate_kB_per_time": exact_rate,
        "continuous_entropy_rate_kB_per_time": continuous_rate,
    }


def main() -> None:
    figure_data = make_figure()
    monte_carlo_data = monte_carlo_check()
    results = {"figure_analysis": figure_data, "monte_carlo_check": monte_carlo_data}
    (ROOT / "verification_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
