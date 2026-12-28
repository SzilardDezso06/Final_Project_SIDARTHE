# Interactive SIDARTHE sandbox: choose initial conditions and constant parameters.

import matplotlib.pyplot as plt
import numpy as np

from model import BASELINE_PARAMETERS, DEFAULT_Y0, STATE_LABELS, compute_r0, derivatives
from simulate import rk4_integrate_piecewise

DT = 0.01  # days


def ask_value(name, default):
    # must be non-negative number, accepts fractions such as 200/60e6 
    while True:
        text = input(f"  {name} ({default:g}): ").strip()
        if not text:
            return float(default)
        try:
            numerator, _, denominator = text.partition("/")
            value = float(numerator) / float(denominator or 1)
        except (ValueError, ZeroDivisionError):
            print("    Enter a number (e.g. 0.25 or 200/60e6).")
            continue
        if np.isfinite(value) and value >= 0:
            return value
        print("    The value must be finite and non-negative.")


def ask_initial_state():
    # ask for every part except S
    print("\nInitial conditions (population fractions; S = 1 - all others)")
    while True:
        others = [ask_value(label, default)
                  for label, default in zip(STATE_LABELS[1:], DEFAULT_Y0[1:])]
        susceptible = 1.0 - sum(others)
        if susceptible >= 0:
            print(f"  -> S = {susceptible:.8f}")
            return np.array([susceptible, *others])
        print("  These fractions add up to more than 1. Try again.\n")


def ask_parameters():
    print("\nParameters (rates in 1/day)")
    while True:
        params = {key: ask_value(key, value) for key, value in BASELINE_PARAMETERS.items()}
        try:
            compute_r0(params)
            return params
        except ZeroDivisionError:
            print("  R0 is undefined: an infected compartment has no outflow. Try again.\n")


def simulate(y0, params, t_end):
    return rk4_integrate_piecewise(derivatives, y0, (0.0, t_end), DT, [(0.0, params)])


def summarize(name, t, y, params):
    active = y[:, 1:6].sum(axis=1)  # I + D + A + R + T
    peak = int(np.argmax(active))
    print(f"\n{name}")
    print(f"  R0:                   {compute_r0(params):.3f}")
    print(f"  Peak active infected: {active[peak]:.4%} on day {t[peak]:.1f}")
    print(f"  Peak threatened (T):  {y[:, 5].max():.4%}")
    print(f"  Ever infected:        {1 - y[-1, 0]:.4%}")
    print(f"  Deaths (E):           {y[-1, 7]:.4%}")


def plot(sandbox, original):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    t, y = sandbox
    for index, label in enumerate(STATE_LABELS):
        ax.plot(t, 100 * y[:, index], label=label)
    ax.set_title("Your run: all compartments")
    ax.legend(fontsize=8, ncol=2)

    panels = [
        (axes[0, 1], "Active infected (I+D+A+R+T)", lambda y: y[:, 1:6].sum(axis=1)),
        (axes[1, 0], "Threatened (T)", lambda y: y[:, 5]),
        (axes[1, 1], "Deaths (E)", lambda y: y[:, 7]),
    ]
    for ax, title, extract in panels:
        for (t, y), label, style in [(sandbox, "Your run", "-"), (original, "Original", "--")]:
            ax.plot(t, 100 * extract(y), style, label=label)
        ax.set_title(title)
        ax.legend()

    for ax in axes.ravel():
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Population (%)")
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    plt.show()



print("SIDARTHE sandbox. Press Enter to keep the value in parentheses.")
y0 = ask_initial_state()
params = ask_parameters()

print("\nSimulation")
t_end = 0.0
while t_end < 1:
    t_end = ask_value("duration in days, at least 1", 350)

sandbox = simulate(y0, params, t_end)
original = simulate(DEFAULT_Y0, BASELINE_PARAMETERS, t_end)

summarize("Your run", *sandbox, params)
summarize("Original", *original, BASELINE_PARAMETERS)
plot(sandbox, original)


