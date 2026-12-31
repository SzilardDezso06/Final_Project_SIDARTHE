import numpy as np
from model import BASELINE_PARAMETERS, DEFAULT_Y0, STATE_LABELS, derivatives
from simulate import rk4_integrate_piecewise

def numerical_jacobian(f, t, y, params, h=1e-6):
    y = np.asarray(y, dtype=float)
    n = y.size
    jacobian = np.zeros((n, n), dtype=float)

    for j in range(n):
        step = np.zeros(n, dtype=float)
        step[j] = h
        f_plus = np.asarray(f(y + step, params), dtype=float)
        f_minus = np.asarray(f(y - step, params), dtype=float)
        jacobian[:, j] = (f_plus - f_minus) / (2.0 * h)

    return jacobian
def check_convergence(y0, params, t=0.0, h_values=(1e-3, 1e-5, 1e-7)):
    matrices = [numerical_jacobian(derivatives, t, y0, params, h=h) for h in h_values]
    ref = matrices[-1]
    for h, mat in zip(h_values, matrices):
        diff = np.max(np.abs(mat - ref))
        print(f"  h = {h:.0e} -> max|J(h) - J_ref| = {diff:.3e}")

def check_dt_stability(y0, params, t_end=350.0, dt_values=(0.1, 0.05, 0.01)):
    runs = {
        dt: rk4_integrate_piecewise(derivatives, y0, (0.0, t_end), dt, [(0.0, params)])
        for dt in dt_values
    }
    _, y_ref = runs[min(dt_values)]
    print("\nRK4 dt stability & mass conservation:")
    for dt in dt_values:
        _, y = runs[dt]
        mass_err = np.max(np.abs(y.sum(axis=1) - 1.0))
        min_val = np.min(y)
        has_nan = not np.all(np.isfinite(y))
        n = min(len(y), len(y_ref))
        stride = max(1, len(y_ref) // len(y))
        diff_ref = np.max(np.abs(y[:n] - y_ref[: n * stride : stride][:n]))
        print(
            f"  dt={dt:<5g} | max|sum-1|={mass_err:.3e} | min={min_val:.3e} "
            f"| finite={not has_nan} | coarse_diff={diff_ref:.3e}"
        )
def summarize_jacobian(label, t, y, params, h=1e-6):
    jacobian = numerical_jacobian(derivatives, t, y, params, h=h)
    eigvals = np.linalg.eigvals(jacobian)
    order = np.argsort(-eigvals.real)
    eigvals = eigvals[order]

    print(f"\nJacobian at {label} (t={t:g}, h={h:.0e}):")
    print(f"  shape={jacobian.shape}, max|J|={np.max(np.abs(jacobian)):.4f}")
    print(f"  largest Re(lambda)={eigvals[0].real:+.4f}, smallest Re(lambda)={eigvals[-1].real:+.4f}")
    print("  eigenvalues (Re + Im*j):")
    for lam in eigvals:
        print(f"    {lam.real:+.5f} {lam.imag:+.5f}j")


if __name__ == "__main__":
    summarize_jacobian("DEFAULT_Y0 (baseline)", 0.0, DEFAULT_Y0, BASELINE_PARAMETERS, h=1e-6)
    check_convergence(DEFAULT_Y0, BASELINE_PARAMETERS)
    check_dt_stability(DEFAULT_Y0, BASELINE_PARAMETERS, t_end=350.0)