import numpy as np
import copy
import matplotlib.pyplot as plt
from model import (
    BASELINE_PARAMETERS,
    STATE_LABELS,
    derivatives,
    compute_r0,
    build_infected_matrices,
)
# Initial states of the population

S = 0.999   # mostly healthy and susceptible population
I = 0.001   # small infected population
D = 0.0
A = 0.0
R = 0.0
T = 0.0
H = 0.0
E = 0.0

y0 = np.array([S, I, D, A, R, T, H, E])


def rk4_integrate(derivatives, y0, t_span, dt, params):
    # Setup time grid and step size
    t_start, t_end = t_span

    num_steps = round((t_end - t_start)/dt) 

    # Update dt so grid spacing is exact
    dt = (t_end - t_start) / num_steps 

    # Create arrays to store the history
    t = np.linspace(t_start, t_end, num_steps + 1)

    y = np.zeros((num_steps + 1, 8))

    y[0] = y0    # store initial condition


    # RK4 solver
    for i in range(num_steps):
        k1 = derivatives(y[i], params)
    
        k2 = derivatives(y[i] + 0.5*dt*k1, params)
    
        k3 = derivatives(y[i] + 0.5*dt*k2, params)
    
        k4 = derivatives(y[i] + dt*k3, params)
    
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return t, y

def apply_overrides(base_params, overrides):
    updated = copy.deepcopy(base_params)
    for key, value in overrides.items():
        if key not in updated:
            raise KeyError(f"Unknown parameter '{key}'. Valid keys: {list(updated.keys())}")
        updated[key] = value
    return updated


def build_scenarios(base_params):
    # Values taken from the Nature Medicine paper (pp. 3-4)
    return {
        "baseline": copy.deepcopy(base_params),
        "social_distancing_day4": apply_overrides(
            base_params,
            {
                "alpha": 0.422, 
                "beta": 0.0057, 
                "gamma": 0.285, 
                "delta": 0.0057
             },
        ),
        "lockdown_day28": apply_overrides(
            base_params,
            {
                "alpha": 0.210,
                "beta": 0.005,
                "gamma": 0.110,
                "delta": 0.005,
                "zeta": 0.034,
                "eta": 0.034,
                "mu": 0.008,
                "nu": 0.015,
                "llambda": 0.08,
                "rho": 0.017,
                "kappa": 0.017,
                "xi": 0.017,
                "sigma": 0.017,
            },
        ),
        "increased_testing_day38": apply_overrides(
            base_params,
            {
                "alpha": 0.210,
                "beta": 0.005,
                "gamma": 0.110,
                "delta": 0.005,
                "epsilon": 0.200,
                "zeta": 0.025,
                "eta": 0.025,
                "rho": 0.020,
                "kappa": 0.020,
                "xi": 0.020,
                "sigma": 0.010,
            },
        ),
        "strong_testing_fig4b": apply_overrides(
            base_params,
            {"epsilon": 0.400},
        ),
    }

def summarize_results(results):
    print(f"{'Scenario':26s} {'Peak(I+D+A+R)':14s} {'Day':6s} {'Final H':9s} {'Final E':9s}")
    print("-" * 72)
    for name, (t, y) in results.items():
        active = y[:, 1:5].sum(axis=1)
        peak_idx = int(np.argmax(active))
        final_h = y[-1, 6]  # H (Healed)
        final_e = y[-1, 7]  # E (Extinct)
        print(f"{name:26s} {active[peak_idx]:14.4f} {t[peak_idx]:6.1f} {final_h:9.4f} {final_e:9.4f}")

def main():
    scenarios = build_scenarios(BASELINE_PARAMETERS)
    results = {
        name: rk4_integrate(derivatives, y0, (0.0, 350.0), 0.01, params)
        for name, params in scenarios.items()
    }

    summarize_results(results)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: Active infected (I + D + A + R)
    ax = axes[0]
    for name, (t, y) in results.items():
        active_infected = y[:, 1:5].sum(axis=1)
        ax.plot(t, active_infected, label=name, linewidth=2)
    ax.set_title("Active Infected (I + D + A + R)", fontsize=13)
    ax.set_xlabel("Time (days)", fontsize=11)
    ax.set_ylabel("Population Fraction", fontsize=11)
    ax.set_xlim(0.0, 350.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    # Right: Final H (Healed) and E (Extinct) comparison
    names = list(results.keys())
    final_h = [results[n][1][-1, 6] for n in names]
    final_e = [results[n][1][-1, 7] for n in names]
    x = np.arange(len(names))
    width = 0.36

    ax2 = axes[1]
    ax2.bar(x - width / 2, final_h, width, label=STATE_LABELS[6] if len(STATE_LABELS) > 6 else "H (Healed)")
    ax2.bar(x + width / 2, final_e, width, label=STATE_LABELS[7] if len(STATE_LABELS) > 7 else "E (Extinct)")
    ax2.set_title("Final Outcomes: Healed (H) vs. Extinct (E)", fontsize=13)
    ax2.set_ylabel("Population Fraction", fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("SIDARTHE Interventions (RK4, 350 days)", fontsize=15)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()