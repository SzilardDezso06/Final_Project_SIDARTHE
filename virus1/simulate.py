import numpy as np
import matplotlib.pyplot as plt
import copy
from model import (
    BASELINE_PARAMETERS,
    STATE_LABELS,
    derivatives,
    compute_r0,
    build_infected_matrices,
)
from interventions import (
    apply_overrides,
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


def rk4_integrate_piecewise(f, y0, t_span, dt, schedule):
    # Setup time grid and step size
    t_start, t_end = t_span

    num_steps = round((t_end - t_start)/dt) 

    # Update dt so grid spacing is exact
    dt = (t_end - t_start) / num_steps 

    # Create arrays to store the history
    t = np.linspace(t_start, t_end, num_steps + 1)

    y = np.zeros((num_steps + 1, 8))

    y[0] = y0    # store initial condition


    # Schedule: list of (start_day, params_dict) sorted by start_day
    phase_idx = 0
    current_params = schedule[0][1]


    # RK4 solver
    for i in range(num_steps):
        # Advance to the next parameter phase if we reached its start day
        while (phase_idx + 1 < len(schedule)) and (t[i] >= schedule[phase_idx + 1][0]):
            phase_idx += 1
            current_params = schedule[phase_idx][1]

        k1 = f(y[i], current_params)
    
        k2 = f(y[i] + 0.5*dt*k1, current_params)
    
        k3 = f(y[i] + 0.5*dt*k2, current_params)
    
        k4 = f(y[i] + dt*k3, current_params)
    
        y[i + 1] = y[i] + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return t, y



def run_validation_checks(y0, params):
    base_schedule = [(0.0, params)]

    r0_analytical = compute_r0(params)
    print(f"Analytical R0 (Eq. 18):          {r0_analytical:.12f}")

    # Check 0: Initial state and zero-sum derivatives
    assert np.isclose(y0.sum(), 1.0), "Initial state does not sum to 1."
    deriv_sum = derivatives(y0, params).sum()
    assert np.isclose(deriv_sum, 0.0, atol=1e-15), f"Derivatives sum to {deriv_sum}"

    # Check 1: Mass conservation over [0, 350] days (dt = 0.01)
    t, y = rk4_integrate_piecewise(derivatives, y0, (0.0, 350.0), 0.01, base_schedule)
    max_drift = np.max(np.abs(y.sum(axis=1) - 1.0))
    print(f"Max conservation drift:          {max_drift:.3e}")

    # Check 2: RK4 step-halving convergence (expected ratio ~ 2^4 = 16)
    _, y_01 = rk4_integrate_piecewise(derivatives, y0, (0.0, 350.0), 0.1, base_schedule)
    _, y_005 = rk4_integrate_piecewise(derivatives, y0, (0.0, 350.0), 0.05, base_schedule)
    _, y_0025 = rk4_integrate_piecewise(derivatives, y0, (0.0, 350.0), 0.025, base_schedule)

    err_12 = np.max(np.abs(y_01[-1] - y_005[-1]))
    err_23 = np.max(np.abs(y_005[-1] - y_0025[-1]))
    print(f"Step-halving err (0.1 vs 0.05):  {err_12:.3e}")
    print(f"Step-halving err (0.05 vs 0.025):{err_23:.3e}")
    print(f"Convergence ratio (expected ~16):{err_12 / err_23:.2f}")
        
    # Check 3: Next-Generation Matrix spectral radius vs. Eq. 18
    F, B = build_infected_matrices(params)
    ngm = -B @ np.linalg.inv(F)
    r0_ngm = np.max(np.abs(np.linalg.eigvals(ngm)))
    print(f"NGM R0 spectral radius:          {r0_ngm:.12f}")
    print(f"|R0_NGM - R0_Eq18|:              {abs(r0_ngm - r0_analytical):.3e}")

    # Check 4: Early exponential growth rate & final herd-immunity threshold
    jacobian_0 = F + y0[0] * B
    lambda_max = np.max(np.real(np.linalg.eigvals(jacobian_0)))

    # With dt = 0.01, index 100 is t = 1.0 day and index 500 is t = 5.0 days
    emp_growth = (np.log(y[500, 1]) - np.log(y[100, 1])) / 4.0
    print(f"Linearized max eigenvalue (t=0): {lambda_max:.6f} d^-1")
    print(f"Empirical I(t) log-slope [1,5]d: {emp_growth:.6f} d^-1")

    s_final = y[-1, 0]
    print(f"Final S(350) * R0 (< 1 check):   {s_final * r0_analytical:.6f}")

    return t, y




if __name__ == "__main__":
    t, y = run_validation_checks(y0, BASELINE_PARAMETERS)

    plt.figure(figsize=(10, 6))
    for idx, label in enumerate(STATE_LABELS):
        plt.plot(t, y[:, idx], label=label, linewidth=2)

    plt.title("SIDARTHE Model Simulation (RK4)", fontsize=14)
    plt.xlabel("Time (days)", fontsize=12)
    plt.ylabel("Population Fraction", fontsize=12)
    plt.xlim(0.0, 350.0)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.show()