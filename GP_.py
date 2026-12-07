#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh_tridiagonal

#рівномірна сітка N>=3
def create_grid(xi_min, xi_max, N):
    if N < 3:
        raise ValueError("N must be >= 3.")
    xi = np.linspace(xi_min, xi_max, N)
    h = (xi_max - xi_min) / (N - 1)
    xi_int = xi[1:-1]  # u_0 = u_N-1 = 0
    return xi, xi_int, h

# тридіагональна матриця H0 (ненульові елементи)
def build_tridiagonal_H0(U_int, h):
    M = len(U_int)
    d = (2.0 / (h ** 2)) + U_int
    e = np.full(M - 1, -1.0 / (h ** 2)) # побічні діагоналі
    return d, e

# розв'язок лінійної задачі
def solve_linear_eigenproblem(xi, U_int, h, num_states=3):
    d, e = build_tridiagonal_H0(U_int, h)
    eigenvalues, eigenvectors = eigh_tridiagonal(
        d, e, select='i', select_range=(0, num_states - 1)
    )

    N = len(xi)
    states = []

    for idx in range(num_states):
        lam = eigenvalues[idx]
        u_int = eigenvectors[:, idx]

        # дискретне нормування
        u_int = u_int / np.sqrt(h * np.sum(u_int ** 2))

        # узгодження знаку
        first_nonzero = np.argmax(np.abs(u_int) > 1e-6)
        if u_int[first_nonzero] < 0:
            u_int = -u_int

        u_full = np.zeros(N)
        u_full[1:-1] = u_int
        states.append((lam, u_full))

    return states

# характеристики 
def compute_diagnostics(xi, u_full, lam, U_int, h, gamma=0.0):
    u_int = u_full[1:-1]
    d, e = build_tridiagonal_H0(U_int, h)

    H0_u = d * u_int
    H0_u[:-1] += e * u_int[1:]
    H0_u[1:] += e * u_int[:-1]

    # перевірка дискретного нормування
    delta_N = np.abs(h * np.sum(u_int ** 2) - 1.0)

    # 
    u_H0_u = h * np.dot(u_int, H0_u)
    sum_u4 = h * np.sum(u_int ** 4)
    
    E_h = u_H0_u + (gamma / 2.0) * sum_u4
    lambda_h = u_H0_u + gamma * sum_u4 # співвідношення Релея
    identity_diff = np.abs((lambda_h - E_h) - (gamma / 2.0) * sum_u4)

    # масштабована нев'язка 
    r = H0_u + gamma * (u_int ** 3) - lam * u_int
    norm_r = np.sqrt(h * np.sum(r ** 2))
    norm_H0_u = np.sqrt(h * np.sum(H0_u ** 2))
    R_rel = norm_r / (1.0 + np.abs(lam) + norm_H0_u)

    return {
        "lambda": lam,
        "E_h": E_h,
        "delta_N": delta_N,
        "identity_diff": identity_diff,
        "R_rel": R_rel,
    }


# ітераційний процес
def solve_scf(
    xi, U_int, h, gamma, branch_n=1,alpha=0.5,
    max_iter=500, tol_rho=1e-9, tol_res=1e-9, tol_norm=1e-11
):
    N = len(xi)
    d0, e = build_tridiagonal_H0(U_int, h)

    # Початкове наближення
    states_lin = solve_linear_eigenproblem(xi, U_int, h, num_states=branch_n)
    _, u_lin_full = states_lin[branch_n - 1]
    u_prev = u_lin_full[1:-1].copy()
    rho_k = u_prev ** 2

    rho_k = rho_k / (h * np.sum(rho_k))

    converged = False
    iter_count = 0
    lam_v = 0.0
    u_curr = u_prev.copy()

    for k in range(1, max_iter + 1):
        iter_count = k

        # ефективна головна діагональ
        d_k = d0 + gamma * rho_k

        # Крок 2. Знаходження n-ї власної пари поточної лінійної матриці
        _, evecs = eigh_tridiagonal(
            d_k, e, select='i', select_range=(0, branch_n - 1)
        )
        v_next = evecs[:, branch_n - 1]

        # нормування та фіксація знака
        v_next = v_next / np.sqrt(h * np.sum(v_next ** 2))
        if h * np.dot(v_next, u_prev) < 0:
            v_next = -v_next

        # нове значення густини
        rho_tilde = v_next ** 2

        # релаксація
        rho_next = (1.0 - alpha) * rho_k + alpha * rho_tilde
        rho_next = rho_next / (h * np.sum(rho_next))

        # Контроль самоузгодженості
        delta_rho = np.sqrt(h * np.sum((rho_next - rho_k) ** 2)) # зміна густини
        delta_N = np.abs(h * np.sum(v_next ** 2) - 1.0) # дискретне нормування
        # нев'язка
        H0_v = d0 * v_next
        H0_v[:-1] += e * v_next[1:]
        H0_v[1:] += e * v_next[:-1]

        lam_v = h * np.dot(v_next, H0_v) + gamma * h * np.sum(v_next ** 4)
        r = H0_v + gamma * (v_next ** 3) - lam_v * v_next
        R_rel = np.sqrt(h * np.sum(r ** 2)) / (1.0 + np.abs(lam_v) + np.sqrt(h * np.sum(H0_v ** 2)))

        u_curr = v_next
        u_prev = v_next
        rho_k = rho_next

        if delta_rho <= tol_rho and R_rel <= tol_res and delta_N <= tol_norm:
            converged = True
            break

    # Повна енергія та перевірка енергетичного співвідношення
    H0_u = d0 * u_curr
    H0_u[:-1] += e * u_curr[1:]
    H0_u[1:] += e * u_curr[:-1]
    
    u_H0_u = h * np.dot(u_curr, H0_u)
    sum_u4 = h * np.sum(u_curr ** 4)
    E_h = u_H0_u + (gamma / 2.0) * sum_u4
    energy_identity_err = np.abs((lam_v - E_h) - (gamma / 2.0) * sum_u4)
    
    u_full = np.zeros(N)
    u_full[1:-1] = u_curr

    diag = compute_diagnostics(xi, u_full, lam_v, U_int, h, gamma=gamma)
    diag["converged"] = converged
    diag["iterations"] = iter_count

    return {
            "converged": converged,
            "iterations": iter_count,
            "lambda": lam_v,
            "E_h": E_h,
            "delta_N": delta_N,
            "R_rel": R_rel,
            "energy_id_err": energy_identity_err,
            "u_full": u_full,
        }

#%% ПОТЕНЦІАЛИ ДЛЯ ЛІНІЙНОЇ ЗАДАЧІ
# нескінченно глибока прямокутна яма
def potential_infinite_well(xi):
    return np.zeros_like(xi)

# скінченна прямокутна яма
def potential_finite_well(xi, a, U_b):
    return np.where(np.abs(xi) <= a, 0.0, U_b)

# симетрична подвійна прямокутна яма
def potential_double_well(xi, b, a, U_c, U_out):
    U = np.full_like(xi, U_out, dtype=float)
    U[np.abs(xi) <= a] = 0.0
    U[np.abs(xi) <= b] = U_c
    return U
#%% ТЕСТИ

def run_1(L=4.0, N=801):
    xi, xi_int, h = create_grid(-L / 2, L / 2, N)
    U_int = potential_infinite_well(xi_int)  # Нескінченна яма U(x) = 0

    exact_dlam = 3.0 / (2.0 * L)  # 0.375 при L = 4
    exact_dE = 3.0 / (4.0 * L)    # 0.1875 при L = 4
    deltas = [0.01, 0.005] # приріст параметра нелінійності

    
    print(f"TEST 1: Verification of CSF (infinite well L = {L}, N = {N})")
    print(f"Theoretical derivatives at gamma = 0: d(lambda)/d(gamma) = {exact_dlam:.6f}, d(E)/d(gamma) = {exact_dE:.6f}")
  

    for delta in deltas:
        print(f"\n     for delta = {delta}")
        header = (
            f"{'n':<2} | {'lam(-d)':<11} | {'lam(+d)':<11} | {'D_lam':<9} | {'|err D_lam|':<11} | "
            f"{'E(-d)':<11} | {'E(+d)':<11} | {'D_E':<9} | {'|err D_E|':<11} | "
            f"{'max R_rel':<9} | {'max dN':<9} | {'iter(-/+)':<9}"
        )
        print(header)
        print("-" * len(header))

        for n in [1, 2, 3]:
            # результати для gamma = -delta та gamma = +delta
            res_minus = solve_scf(xi, U_int, h, gamma=-delta, branch_n=n, alpha=0.8)
            res_plus = solve_scf(xi, U_int, h, gamma=+delta, branch_n=n, alpha=0.8)

            assert res_minus["converged"] and res_plus["converged"], f"МСІ не зійшовся для n={n}, delta={delta}"

            # похідні за центр. різницею
            D_lam = (res_plus["lambda"] - res_minus["lambda"]) / (2.0 * delta)
            D_E = (res_plus["E_h"] - res_minus["E_h"]) / (2.0 * delta)

            # абсолютні похибки
            err_D_lam = np.abs(D_lam - exact_dlam)
            err_D_E = np.abs(D_E - exact_dE)

            # макс нелінійна нев'язка
            max_res = max(res_minus["R_rel"], res_plus["R_rel"])
            # макс похибка дискретного нормування
            max_dN = max(res_minus["delta_N"], res_plus["delta_N"])
            # к-сть ітерацій для обох випадків
            iters_str = f"{res_minus['iterations']}/{res_plus['iterations']}"

            print(
                f"{n:<2} | {res_minus['lambda']:<11.7f} | {res_plus['lambda']:<11.7f} | "
                f"{D_lam:<9.6f} | {err_D_lam:<11.2e} | "
                f"{res_minus['E_h']:<11.7f} | {res_plus['E_h']:<11.7f} | "
                f"{D_E:<9.6f} | {err_D_E:<11.2e} | "
                f"{max_res:<9.2e} | {max_dN:<9.2e} | {iters_str:<9}"
            )

    # Побудова графіків lambda_n(gamma) на малому інтервалі навколо нуля
    gamma_grid = np.linspace(-0.02, 0.02, 9)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for idx, n in enumerate([1, 2, 3]):
        ax = axes[idx]
        lam_num_list = []

        # Точне дискретне значення при gamma = 0 
        lam0_disc = (4.0 / (h ** 2)) * (np.sin(n * np.pi / (2.0 * (N - 1))) ** 2)

        for g in gamma_grid:
            res = solve_scf(xi, U_int, h, gamma=g, branch_n=n, alpha=0.8)
            lam_num_list.append(res["lambda"] - lam0_disc)

        # Аналітична лінійна поправка теорії збурень: 3 * gamma / (2 * L)
        lam_pert_shift = exact_dlam * gamma_grid

        ax.plot(gamma_grid, lam_num_list, "o-", color='blue', label=" CSF (numerical) ")
        ax.plot(gamma_grid, lam_pert_shift, "--", color='orange', linewidth=2, label=r"Theory: $\frac{3}{2L}\gamma$")
        ax.axhline(0, color="gray", linestyle=":", alpha=0.6)
        ax.axvline(0, color="gray", linestyle=":", alpha=0.6)

        ax.set_title(f"State n = {n} ($\\lambda_{n}^{{(0)}} \\approx {lam0_disc:.4f}$)")
        ax.set_xlabel(r"$\gamma$")
        ax.set_ylabel(r"$\lambda_n(\gamma) - \lambda_n^{(0)}$")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()

    plt.suptitle(f"Comparison of CSF with theory (L = {L}, N = {N})")
    plt.tight_layout()
    plt.show()

#%%
run_1(L=4.0, N=801)

# %%
