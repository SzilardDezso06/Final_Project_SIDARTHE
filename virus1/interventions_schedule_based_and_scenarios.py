import copy
import matplotlib.pyplot as plt
import numpy as np

from model import (
    BASELINE_PARAMETERS,
    STATE_LABELS,
    build_infected_matrices,
    compute_r0,
    derivatives,
)
from simulate import (
    rk4_integrate_piecewise,
    run_validation_checks,
)

# Initial states of the population

S = 0.999
I = 0.001
D = 0.0
A = 0.0
R = 0.0
T = 0.0
H = 0.0
E = 0.0

y0 = np.array([S, I, D, A, R, T, H, E])


def apply_overrides(base_params, overrides):
    updated = copy.deepcopy(base_params)
    for key, value in overrides.items():
        if key not in updated:
            raise KeyError(f"Unknown parameter '{key}'. Valid keys: {list(updated.keys())}")
        updated[key] = value
    return updated


def build_scenarios(base_params):
    stages = [
        # (scenario name, start day, parameters that change)
        ("social_distancing_day4", 4.0, {
            "alpha": 0.422, "beta": 0.0057, "gamma": 0.285, "delta": 0.0057,
        }),
        ("limited_testing_day12", 12.0, {
            "epsilon": 0.143,
        }),
        ("incomplete_lockdown_day22", 22.0, {
            "alpha": 0.360, "beta": 0.005, "gamma": 0.200, "delta": 0.005,
            "zeta": 0.034, "eta": 0.034, "mu": 0.008, "nu": 0.015,
            "llambda": 0.08, "rho": 0.017, "kappa": 0.017,
            "xi": 0.017, "sigma": 0.017,
        }),
        ("lockdown_day28", 28.0, {
            "alpha": 0.210, "gamma": 0.110,
        }),
        ("increased_testing_day38", 38.0, {
            "epsilon": 0.200, "zeta": 0.025, "eta": 0.025,
            "rho": 0.020, "kappa": 0.020, "xi": 0.020, "sigma": 0.010,
        }),
    ]

    params = copy.deepcopy(base_params)
    schedule = [(0.0, params)]
    scenarios = {"baseline": list(schedule)}

    for name, start_day, changes in stages:
        params = apply_overrides(params, changes)
        schedule.append((start_day, params))
        scenarios[name] = list(schedule)  # snapshot of the timeline so far

    return scenarios


def compute_rt_series(t, y, schedule):
    """Compute effective reproduction number Rt = S(t) * R0(phase) over time."""
    rt = np.zeros_like(t)
    phase_idx = 0
    current_r0 = compute_r0(schedule[0][1])

    for i, ti in enumerate(t):
        while (phase_idx + 1 < len(schedule)) and (ti >= schedule[phase_idx + 1][0]):
            phase_idx += 1
            current_r0 = compute_r0(schedule[phase_idx][1])
        rt[i] = y[i, 0] * current_r0  # S(t) * R0
    return rt


def _add_intervention_markers(ax, intervention_days, show_labels=True):
    """Draw vertical dashed lines for all intervention days with staggered labels."""
    ymin, ymax = ax.get_ylim()
    is_log = ax.get_yscale() == "log"
    height_fractions = [0.94, 0.74, 0.94, 0.74, 0.94]

    for idx, (day, label) in enumerate(intervention_days):
        ax.axvline(day, color="dimgray", linestyle=":", linewidth=1.3, alpha=0.8)
        if show_labels:
            frac = height_fractions[idx % len(height_fractions)]
            if is_log:
                y_pos = 10 ** (np.log10(ymin) + (np.log10(ymax) - np.log10(ymin)) * frac)
            else:
                y_pos = ymin + (ymax - ymin) * frac

            ax.text(
                day + 0.8,
                y_pos,
                label,
                rotation=90,
                va="top",
                ha="left",
                fontsize=8,
                fontweight="bold",
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
            )


def plot_baseline_deep_dive(t, y, params):
    """Figure 1: Detailed breakdown of the baseline epidemic dynamics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Panel 1: All 8 SIDARTHE compartments
    ax = axes[0, 0]
    for idx, label in enumerate(STATE_LABELS):
        ax.plot(t, y[:, idx], label=label, linewidth=2)
    ax.set_title("1. Full SIDARTHE Compartment Evolution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Population Fraction")
    ax.set_xlim(0, 350)
    ax.set_ylim(0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9, ncol=2)

    # Panel 2: Undetected (I + A) vs. Diagnosed (D + R + T) Active Infections
    ax = axes[0, 1]
    undetected = y[:, 1] + y[:, 3]           # I + A
    diagnosed = y[:, 2] + y[:, 4] + y[:, 5]  # D + R + T
    total_active = undetected + diagnosed

    ax.plot(t, total_active, label="Total Active (I+D+A+R+T)", color="black", linewidth=2.2)
    ax.plot(t, undetected, label="Undetected (I + A)", linestyle="--", color="tab:red", linewidth=2)
    ax.plot(t, diagnosed, label="Diagnosed (D + R + T)", linestyle="-.", color="tab:blue", linewidth=2)
    ax.fill_between(t, 0, undetected, color="tab:red", alpha=0.12)
    ax.set_title("2. Hidden Transmission: Undetected vs. Diagnosed", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Population Fraction")
    ax.set_xlim(0, 350)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 3: Critical Care Load (T) and Cumulative Mortality (E) (Zoomed Y-axis)
    ax = axes[1, 0]
    ax.plot(t, y[:, 5] * 100, label="T: Threatened / ICU (%)", color="tab:orange", linewidth=2.2)
    ax.plot(t, y[:, 7] * 100, label="E: Extinct / Deceased (%)", color="tab:purple", linewidth=2.2)
    peak_t_idx = int(np.argmax(y[:, 5]))
    ax.scatter([t[peak_t_idx]], [y[peak_t_idx, 5] * 100], color="tab:orange", zorder=5)
    ax.annotate(
        f"Peak ICU: {y[peak_t_idx, 5]*100:.2f}% (Day {t[peak_t_idx]:.0f})",
        xy=(t[peak_t_idx], y[peak_t_idx, 5] * 100),
        xytext=(t[peak_t_idx] + 25, y[peak_t_idx, 5] * 100 * 0.9),
        arrowprops=dict(arrowstyle="->", lw=1),
        fontsize=9,
    )
    ax.set_title("3. Clinical Severity: ICU Load (T) & Mortality (E)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Percentage of Population (%)")
    ax.set_xlim(0, 350)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 4: Effective Reproduction Number Rt = S(t) * R0
    ax = axes[1, 1]
    rt = compute_rt_series(t, y, [(0.0, params)])
    ax.plot(t, rt, color="tab:green", linewidth=2.2, label="Effective Rt = S(t) · R0")
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Epidemic Threshold (Rt = 1)")
    cross_idx = np.where(rt < 1.0)[0]
    if len(cross_idx) > 0:
        d_cross = t[cross_idx[0]]
        ax.axvline(d_cross, color="gray", linestyle=":", linewidth=1.2)
        ax.text(d_cross + 5, 1.15, f"Herd immunity reached\n(Day {d_cross:.1f})", fontsize=9)
    ax.set_title("4. Epidemic Momentum: Effective Reproduction Number (Rt)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Rt")
    ax.set_xlim(0, 350)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    fig.suptitle("SIDARTHE Baseline Epidemiological Analysis", fontsize=15, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_intervention_comparison(y0, scenarios):
    """Figure 2: Compare all 6 cumulative intervention schedules across key metrics."""
    results = {
        name: rk4_integrate_piecewise(derivatives, y0, (0.0, 350.0), 0.01, sched)
        for name, sched in scenarios.items()
    }

    style_map = {
        "baseline": ("Baseline (No Action)", "#d62728", "-"),
        "social_distancing_day4": ("Day 4: Social Distancing", "#ff7f0e", "-"),
        "limited_testing_day12": ("Day 12: +Limited Testing", "#d4a017", "--"),
        "incomplete_lockdown_day22": ("Day 22: +Partial Lockdown", "#17becf", "-"),
        "lockdown_day28": ("Day 28: +Full Lockdown", "#1f77b4", "-"),
        "increased_testing_day38": ("Day 38: +Increased Testing", "#2ca02c", "--"),
    }

    intervention_days = [
        (4, "D4: Dist."),
        (12, "D12: Test"),
        (22, "D22: Part.Lock"),
        (28, "D28: Lockdown"),
        (38, "D38: +Test"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Total Active Infected (I + D + A + R + T) with Zoom Inset for Late Interventions
    ax = axes[0, 0]
    for name, (t, y) in results.items():
        label, col, ls = style_map.get(name, (name, "black", "-"))
        active = y[:, 1:6].sum(axis=1) * 100
        ax.plot(t, active, label=label, color=col, linestyle=ls, linewidth=2.2)

    ax.set_xlim(0, 180)
    ax.set_ylim(0, max(y[:, 1:6].sum(axis=1).max() * 105 for _, y in results.values()))
    _add_intervention_markers(ax, intervention_days, show_labels=True)
    ax.set_title("1. Total Active Cases (I+D+A+R+T) Across All Stages", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Active Cases (% of Population)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 2: Threatened / ICU Demand (T) - Zoomed to [0, 140] days
    ax = axes[0, 1]
    for name, (t, y) in results.items():
        label, col, ls = style_map.get(name, (name, "black", "-"))
        ax.plot(t, y[:, 5] * 100, label=label, color=col, linestyle=ls, linewidth=2.2)

    ax.set_xlim(0, 140)
    _add_intervention_markers(ax, intervention_days, show_labels=True)
    ax.set_title("2. ICU / Threatened Demand (T) Flattening", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Threatened Population (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 3: Stepwise Effective Reproduction Number Rt with Transition Dots
    ax = axes[1, 0]
    for name, (t, y) in results.items():
        label, col, ls = style_map.get(name, (name, "black", "-"))
        sched = scenarios[name]
        rt = compute_rt_series(t, y, sched)
        ax.plot(t, rt, label=label, color=col, linestyle=ls, linewidth=2.2)

        # Highlight the exact jump point where this scenario's newest policy kicks in
        last_start_day = sched[-1][0]
        if last_start_day > 0:
            idx_day = int(round(last_start_day / 0.01))
            ax.scatter([t[idx_day]], [rt[idx_day]], color=col, edgecolor="black", s=50, zorder=6)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.4, label="Rt = 1 Threshold")
    ax.set_xlim(0, 70)  # Focused on Days 0-70 so all 5 policy step-drops are unmistakable
    _add_intervention_markers(ax, intervention_days, show_labels=True)
    ax.set_title("3. Stepwise Drop in Effective Reproduction Number (Rt)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Rt")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 4: Final Cumulative Outcomes at Day 350 (Susceptible, Healed, Extinct)
    ax = axes[1, 1]
    names = list(results.keys())
    short_labels = [
        "Baseline",
        "Day 4\nDist.",
        "Day 12\n+Test",
        "Day 22\nPart.Lock",
        "Day 28\nLockdown",
        "Day 38\n+Test",
    ]
    x = np.arange(len(names))
    width = 0.26

    final_s = [results[n][1][-1, 0] * 100 for n in names]
    final_h = [results[n][1][-1, 6] * 100 for n in names]
    final_e = [results[n][1][-1, 7] * 100 for n in names]

    ax.bar(x - width, final_s, width, label="Uninfected (S)", color="tab:cyan")
    ax.bar(x, final_h, width, label="Healed (H)", color="tab:green")
    bars_e = ax.bar(x + width, final_e, width, label="Extinct (E)", color="tab:purple")

    # Direct percentage annotations above Extinct (E) bars
    for bar in bars_e:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="indigo",
            fontweight="bold",
        )

    ax.set_title("4. Final Population Breakdown at Day 350 (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Percentage of Population (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("SIDARTHE Cumulative Policy Timeline (Days 4, 12, 22, 28, 38)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_all_compartments_sensitivity(param_name, multipliers, y0, base_params, t_span=(0.0, 350.0), dt=0.01):
    """ALL OF the 8 SIDARTHE SENSITIVITY (S, I, D, A, R, T, H, E) COMPARTMENTS."""
    compartments = list(enumerate(STATE_LABELS))

    fig, axes = plt.subplots(4, 2, figsize=(15, 16), sharex=True)
    cmap = plt.get_cmap("viridis")
    colors = cmap(np.linspace(0.1, 0.9, len(multipliers)))

    for mult, col in zip(multipliers, colors):
        params = apply_overrides(base_params, {param_name: base_params[param_name] * mult})
        t, y = rk4_integrate_piecewise(derivatives, y0, t_span, dt, [(0.0, params)])
        label = f"{param_name} x {mult:g} ({params[param_name]:.4g})"

        for ax, (idx, title) in zip(axes.ravel(), compartments):
            ax.plot(t, y[:, idx], label=label, color=col, linewidth=2.0)

    for ax, (_, title) in zip(axes.ravel(), compartments):
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Population Fraction")
        ax.set_xlim(t_span)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    for ax in axes[-1, :]:
        ax.set_xlabel("Time (days)")

    fig.suptitle(
        f"SIDARTHE Sensitivity to {param_name} (All 8 Compartments)",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.show()

def plot_paper_fig4_fig5_sensitivity(
    param_name,
    multipliers,
    y0,
    scenarios,
    branch_day=50.0,
    t_span=(0.0, 350.0),
    dt=0.01,
):
    """ (Extended Data Fig. 4-5) sensitivity: (a)-(h) ."""
    base_schedule = scenarios["increased_testing_day38"]
    t_pre, y_pre = rk4_integrate_piecewise(
        derivatives, y0, (t_span[0], branch_day), dt, base_schedule
    )
    y_branch = y_pre[-1]
    last_params = base_schedule[-1][1]

    panel_titles = [
        "(a) Cumulative Infected (S(0) - S)",
        "(b) Recovered (H) & Deaths (E)",
        "(c) Current Total Infected (I+D+A+R+T)",
        "(d) Non-diagnosed asymptomatic (I)",
        "(e) Non-diagnosed symptomatic (A)",
        "(f) Diagnosed asymptomatic (D)",
        "(g) Diagnosed symptomatic (R)",
        "(h) Diagnosed life-threatening (T)",
    ]

    fig, axes = plt.subplots(4, 2, figsize=(15, 16), sharex=True)
    cmap = plt.get_cmap("plasma")
    colors = cmap(np.linspace(0.15, 0.9, len(multipliers)))

    for mult, col in zip(multipliers, colors):
        branch_params = apply_overrides(
            last_params, {param_name: last_params[param_name] * mult}
        )
        t_post, y_post = rk4_integrate_piecewise(
            derivatives,
            y_branch,
            (branch_day, t_span[1]),
            dt,
            [(branch_day, branch_params)],
        )

        t_full = np.concatenate([t_pre, t_post[1:]])
        y_full = np.vstack([y_pre, y_post[1:]])
        label = f"{param_name} x {mult:g} ({branch_params[param_name]:.4g})"

        s0 = y_pre[0, 0]
        s, i, d, a, r, t, h, e = [y_full[:, k] for k in range(8)]
        series = [
            s[0] - s,
            None,  # (b)-ben H és E együtt
            i + d + a + r + t,
            i,
            a,
            d,
            r,
            t,
        ]

        for idx, ax in enumerate(axes.ravel()):
            if idx == 1:
                ax.plot(t_full, h, color=col, linewidth=2.0, label=f"H | {label}")
                ax.plot(t_full, e, color=col, linestyle="--", linewidth=1.5)
            else:
                ax.plot(t_full, series[idx], color=col, linewidth=2.0, label=label)

    for idx, (ax, title) in enumerate(zip(axes.ravel(), panel_titles)):
        ax.axvline(branch_day, color="dimgray", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Cases (fraction of population)")
        ax.set_xlim(t_span)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", fontsize=7.5, frameon=True)

    for ax in axes[-1, :]:
        ax.set_xlabel("Time (days)")

    fig.suptitle(
        f"Sensitivity with respect to {param_name} (Extended Data Fig. 4-5 style, branch at day {branch_day:g})",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    plt.show()


if __name__ == "__main__":
    t, y = run_validation_checks(y0, BASELINE_PARAMETERS)
    plot_baseline_deep_dive(t, y, BASELINE_PARAMETERS)

    scenarios = build_scenarios(BASELINE_PARAMETERS)
    plot_intervention_comparison(y0, scenarios)

    multipliers = [0.75, 0.5, 0.25, 0.15, 0.1]
    plot_all_compartments_sensitivity("alpha", multipliers, y0, BASELINE_PARAMETERS)
    plot_all_compartments_sensitivity("gamma", multipliers, y0, BASELINE_PARAMETERS)
    up_multipliers = [1.0, 1.25, 1.5, 2.0, 3.0]
    plot_paper_fig4_fig5_sensitivity("alpha", up_multipliers, y0, scenarios, branch_day=50.0)
    plot_paper_fig4_fig5_sensitivity("gamma", up_multipliers, y0, scenarios, branch_day=50.0)
