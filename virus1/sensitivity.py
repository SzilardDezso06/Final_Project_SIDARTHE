import matplotlib.pyplot as plt
import numpy as np
import copy
from model import BASELINE_PARAMETERS, STATE_LABELS, derivatives
from simulate import rk4_integrate_piecewise
from matplotlib.lines import Line2D



def apply_overrides(base_params, overrides):
    updated = dict(base_params)
    for key, value in overrides.items():
        if key not in updated:
            raise KeyError(f"Unknown parameter '{key}'. Valid keys: {list(updated.keys())}")
        updated[key] = value
    return updated

S = 0.999
I = 0.001
D = 0.0
A = 0.0
R = 0.0
T = 0.0
H = 0.0
E = 0.0

y0 = np.array([S, I, D, A, R, T, H, E])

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


def plot_all_compartments_sensitivity(param_name, multipliers, y0, base_params, t_span=(0.0, 350.0), dt=0.01):
    """ALL OF the 8 SIDARTHE SENSITIVITY (S, I, D, A, R, T, H, E) COMPARTMENTS."""
    compartments = list(enumerate(STATE_LABELS))

    fig, axes = plt.subplots(4, 2, figsize=(15, 16), sharex=True)
    cmap = plt.get_cmap("viridis")
    colors = cmap(np.linspace(0.1, 0.9, len(multipliers)))

    for mult, col in zip(multipliers, colors):
        #Scale the target parameter from the baseline dictionary
        params = apply_overrides(base_params, {param_name: base_params[param_name] * mult})
        #Integrate the full timeline from t=0 with constant overriden parameters
        t, y = rk4_integrate_piecewise(derivatives, y0, t_span, dt, [(0.0, params)])
        label = f"{param_name} x {mult:g} ({params[param_name]:.4g})"

        for ax, (idx, title) in zip(axes.ravel(), compartments):
            ax.plot(t, y[:, idx], label=label, color=col, linewidth=2.0)

    for ax, (_, title) in zip(axes.ravel(), compartments):
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Population Fraction")
        ax.set_xlim(t_span)
        ax.grid(True, linestyle="--", alpha=0.5)
        #Per-panel legend matching each multiplier color to its curve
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
    #Every multiplier starts from the same intevention trajectory up to branch_day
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
        #From the the branch day onward, override only the target parameter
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
            s[0] - s,  #Cumulative infections
            None,  #Panel plots H and E separately
            i + d + a + r + t, #Total active infected
            i,
            a,
            d,
            r,
            t,
        ]

        for idx, ax in enumerate(axes.ravel()):
            if idx == 1:
                ax.plot(t_full, h, color=col, linewidth=2.0, label=f"H | {label}")
                ax.plot(t_full, e, color=col, linestyle="--", label =f"E | {label}")
            else:
                ax.plot(t_full, series[idx], color=col, linewidth=2.0, label=label)

    for idx, (ax, title) in enumerate(zip(axes.ravel(), panel_titles)):
        ax.axvline(branch_day, color="dimgray", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Cases (fraction of population)")
        ax.set_xlim(t_span)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", fontsize=7.0, frameon=True)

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
    scenarios = build_scenarios(BASELINE_PARAMETERS)

    multipliers = [0.75, 0.5, 0.25, 0.15, 0.1]
    plot_all_compartments_sensitivity("alpha", multipliers, y0, BASELINE_PARAMETERS)
    plot_all_compartments_sensitivity("beta", multipliers, y0, BASELINE_PARAMETERS)
    # Basically the same testing, but with two other parameters
    

    up_multipliers = [1.0, 1.25, 1.5, 2.0, 3.0]
    plot_paper_fig4_fig5_sensitivity("alpha", up_multipliers, y0, scenarios, branch_day=50.0)
    plot_paper_fig4_fig5_sensitivity("beta", up_multipliers, y0, scenarios, branch_day=50.0)
    