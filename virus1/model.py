'''
S - Susceptible
I - Infected
D - Diagnosed
A - Ailing
R - Recognized
T - Threatened
H - Healed
E - Extinct

The parameters 'alpha', 'beta', 'gamma', and 'delta' represent the disease transmission rates between a susceptible person and individuals who are infected, diagnosed, ailing, or recognized, respectively
(Generally, transmission is highest from infected individuals (alpha), lower from those showing symptoms (gamma), and lowest from those who are diagnosed or isolated (beta and delta). These rates 
can be actively reduced through social-distancing policies like lockdowns and remote work, while the risk from patients in proper intensive care units is considered negligible.)


The parameters 'epsilon' and 'theta' represent the detection rates for asymptomatic and symptomatic cases, respectively. 
(These values reflect the overall testing volume and contact-tracing efforts, with theta typically being higher because symptomatic individuals 
are more likely to seek testing. Public health officials can increase both rates by launching massive testing and tracing campaigns.)

The parameters 'zeta' and 'eta' represent the rates at which unaware and aware infected individuals, respectively, develop noticeable clinical symptoms. 
(While these values are normally comparable and depend heavily on the specific disease, they can be reduced over time through improved medical therapies and the population's acquisition of immunity.)

The parameters 'mu' and 'nu' represent the rates at which undetected and detected infected subjects, respectively, develop life-threatening symptoms. 
(Their values are highly dependent on available treatments (which can lower nu) and diagnosis patterns (since more severe cases are more likely to be detected, raising nu). 
Similar to the symptom-development rates, these parameters can be reduced through improved medical therapies and immunity.)

The parameter 'tau' represents the mortality rate for infected individuals who have developed life-threatening symptoms. 
(This rate depends heavily on medical capabilities and can be reduced over time through improved therapies.)

The parameters 'llambda', 'kappa', 'xi', 'rho', and 'sigma' represent the recovery rates for the five different classes of infected individuals. 
(These rates are generally comparable unless specific, effective treatments are introduced for diagnosed patients, which would cause certain rates to differ significantly. 
Like previous metrics, they can be increased through improved medical treatments and population immunity.)

'''

import numpy as np
import copy

BASELINE_PARAMETERS = {
    "alpha": 0.570,
    "beta": 0.011,
    "gamma": 0.456,
    "delta": 0.011,

    "epsilon": 0.171,
    "theta": 0.371,

    "zeta": 0.125,
    "eta": 0.125,

    "mu": 0.017,
    "nu": 0.027,

    "tau": 0.01,

    "llambda": 0.034,
    "rho": 0.034,
    "kappa": 0.017,
    "xi": 0.017,
    "sigma": 0.017,
}

STATE_LABELS = ["S (Susceptible)", "I (Infected)", "D (Diagnosed)", "A (Ailing)", "R (Recognized)", "T (Threatened)", "H (Healed)", "E (Extinct)"]

# Initial states of the population

S = 0.999   # mostly healthy and susceptible population
I = 0.001   # small infected population
D = 0.0
A = 0.0
R = 0.0
T = 0.0
H = 0.0
E = 0.0

DEFAULT_Y0 = np.array([S, I, D, A, R, T, H, E])


# Define the derivatives 
def derivatives(y, p):

    S, I, D, A, R, T, H, E = y

    # Infection flux
    new_infections = S * (p["alpha"]*I + p["beta"]*D + p["gamma"]*A + p["delta"]*R)

    dS = -new_infections

    dI = new_infections - (p["epsilon"] + p["zeta"] + p["llambda"]) * I

    dD = p["epsilon"]*I - (p["eta"] + p["rho"]) * D

    dA = p["zeta"]*I - (p["theta"] + p["mu"] + p["kappa"]) * A

    dR = p["eta"]*D + p["theta"]*A - (p["nu"] + p["xi"]) * R

    dT = p["mu"]*A + p["nu"]*R - (p["sigma"] + p["tau"]) * T

    dH = p["llambda"]*I + p["rho"]*D + p["kappa"]*A + p["xi"]*R + p["sigma"]*T

    dE = p["tau"]*T

    
    return np.array([dS, dI, dD, dA, dR, dT, dH, dE])



def apply_overrides(base_params, overrides):
    updated = copy.deepcopy(base_params)
    for key, value in overrides.items():
        if key not in updated:
            raise KeyError(f"Unknown parameter '{key}'. Valid keys: {list(updated.keys())}")
        updated[key] = value
    return updated


# Calculate the rate of reproduction
def compute_r0(p):
    r1 = p["epsilon"] + p["zeta"] + p["llambda"]
    r2 = p["eta"] + p["rho"]
    r3 = p["theta"] + p["mu"] + p["kappa"]
    r4 = p["nu"] + p["xi"]
    r5 = p["sigma"] + p["tau"]

    R0 = (
    p["alpha"] / r1
    + (p["beta"] * p["epsilon"]) / (r1 * r2)
    + (p["gamma"] * p["zeta"]) / (r1 * r3)
    + (p["delta"] * p["eta"] * p["epsilon"]) / (r1 * r2 * r4)
    + (p["delta"] * p["zeta"] * p["theta"]) / (r1 * r3 * r4)
    )

    return R0


def build_infected_matrices(p):
    r1 = p["epsilon"] + p["zeta"] + p["llambda"]
    r2 = p["eta"] + p["rho"]
    r3 = p["theta"] + p["mu"] + p["kappa"]
    r4 = p["nu"] + p["xi"]
    r5 = p["sigma"] + p["tau"]

    b = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    c = np.array([p["alpha"], p["beta"], p["gamma"], p["delta"], 0.0])

    B = np.outer(b, c)

    F = np.array([
        [-r1, 0.0, 0.0, 0.0, 0.0],
        [p["epsilon"], -r2, 0.0, 0.0, 0.0],
        [p["zeta"], 0.0, -r3, 0.0, 0.0],
        [0.0, p["eta"], p["theta"], -r4, 0.0],
        [0.0, 0.0, p["mu"], p["nu"], -r5],
    ])

    return F, B

def power_method(A, tol=1e-12, max_iter=10000):
    n = A.shape[0]
    x = np.ones(n) / np.sqrt(n)  # initial normalized guess
    eigenvalue = 0.0

    # iteration
    for k in range(max_iter):
        Ax = A @ x
        new_eigenvalue = float(x.T @ Ax)

        norm = np.linalg.norm(Ax)
        if norm == 0:
            return 0.0, k

        x = Ax / norm

        if abs(new_eigenvalue - eigenvalue) < tol:
            return new_eigenvalue, k

        eigenvalue = new_eigenvalue
            
      
    raise RuntimeError(f"Power iteration did not converge within {max_iter} iterations.")