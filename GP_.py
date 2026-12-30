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
        "IPR": sum_u4,  # Показник локалізації
    }


# ітераційний процес
def solve_scf(
    xi, U_int, h, gamma, branch_n=1, u_init=None, alpha=0.5,
    max_iter=500, tol_rho=1e-9, tol_res=1e-9, tol_norm=1e-11
):
    N = len(xi)
    d0, e = build_tridiagonal_H0(U_int, h)

    # Початкове наближення
    if u_init is None:
        states_lin = solve_linear_eigenproblem(xi, U_int, h, num_states=branch_n)
        _, u_lin_full = states_lin[branch_n - 1]
        u_prev = u_lin_full[1:-1].copy()
    else:
        u_prev = u_init[1:-1].copy()
        norm = np.sqrt(h * np.sum(u_prev ** 2))
        if norm == 0:
            raise ValueError("Initial vector is zero.")
        u_prev = u_prev / norm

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

        # Знаходження n-ї власної пари поточної лінійної матриці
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
        "gamma": gamma,
        "converged": converged,
        "iterations": iter_count,
        "lambda": diag["lambda"],
        "E_h": diag["E_h"],
        "delta_N": diag["delta_N"],
        "R_rel": diag["R_rel"],
        "IPR": diag["IPR"],
        "u_full": u_full,
    }

# продовження гілки
def continue_branch(xi, U_int, h, gamma_values, branch_n=1, alpha=0.5, max_iter=500):
    valid_results = []
    u_prev_converged = None

    for g in gamma_values:
        res = solve_scf(
            xi, U_int, h, gamma=g, branch_n=branch_n,
            u_init=u_prev_converged, alpha=alpha, max_iter=max_iter
        )

        if res["converged"]:
            u_prev_converged = res["u_full"]  
            valid_results.append(res)
        else:
            print(f"[Not converged] branch n={branch_n}, gamma={g:.4f}: "
                  f"not reached convergence in {max_iter} iterations (R_rel={res['R_rel']:.2e}). "
                  f"Stopping continuation in this direction.")
            break  

    return valid_results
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

            assert res_minus["converged"] and res_plus["converged"], f"Did not converge for n={n}, delta={delta}"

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




def run_2(L=2.5, N=501):
    xi, xi_int, h = create_grid(-L / 2, L / 2, N)
    U_int = potential_infinite_well(xi_int)

    # Формуємо дві гілки продовження від gamma = 0
    gammas_pos = np.round(np.arange(0.0, 4.02, 0.02), 4)
    gammas_neg = np.round(np.arange(-0.02, -4.02, -0.02), 4)

    all_branches = {}

    print(f"TEST 2: Continuation in gamma (Infinite well L = {L}, N = {N})")
    for n in [1, 2, 3]:
        res_pos = continue_branch(xi, U_int, h, gammas_pos, branch_n=n, alpha=0.4)
        res_neg = continue_branch(xi, U_int, h, gammas_neg, branch_n=n, alpha=0.4)

        # об'єдн. та сорт за зростанням gamma
        combined = sorted(res_neg + res_pos, key=lambda item: item["gamma"])
        all_branches[n] = combined
        print(f"Branchn={n}: successfully collected {len(combined)} converged points "
              f"on interval [{combined[0]['gamma']}, {combined[-1]['gamma']}]")

    # графіки залежності lambda_n(gamma), E_n(gamma) та кількості ітерацій
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {1: "blue", 2: "orange", 3: "green"}

    for n in [1, 2, 3]:
        data = all_branches[n]
        g_arr = [d["gamma"] for d in data]
        lam_arr = [d["lambda"] for d in data]
        E_arr = [d["E_h"] for d in data]
        iter_arr = [d["iterations"] for d in data]

        axes[0].plot(g_arr, lam_arr, color=colors[n], linewidth=2, label=f"n = {n}")
        axes[1].plot(g_arr, E_arr, color=colors[n], linewidth=2, label=f"n = {n}")
        axes[2].plot(g_arr, iter_arr, color=colors[n], linewidth=1.5, label=f"n = {n}")

    axes[0].set_title(r"Eigenvalue $\lambda_n(\gamma)$")
    axes[0].set_xlabel(r"$\gamma$")
    axes[0].set_ylabel(r"$\lambda_n$")

    axes[1].set_title(r"Total energy $E_n(\gamma)$")
    axes[1].set_xlabel(r"$\gamma$")
    axes[1].set_ylabel(r"$E_n$")

    axes[2].set_title("Number of iterations")
    axes[2].set_xlabel(r"$\gamma$")
    axes[2].set_ylabel("Iterations")

    for ax in axes:
        ax.axvline(0, color="gray", linestyle=":", alpha=0.6)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()

    plt.suptitle(f"Continuation in gamma (Infinite well L = {L})")
    plt.tight_layout()
    plt.show()

    # Графіки профілів густини 
    target_gammas = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    styles = {
        -3.0: ("#08306b", "--"),
        -2.0: ("#2171b5", "-."),
        -1.0: ("#6baed6", ":"),
        0.0:  ("black", "-"),
        1.0:  ("#fd8d3c", ":"),
        2.0:  ("#e6550d", "-."),
        3.0:  ("#a63603", "--"),
    }

    for idx, n in enumerate([1, 2, 3]):
        ax = axes[idx]
        data_dict = {d["gamma"]: d for d in all_branches[n]}

        for g_target in target_gammas:
            if g_target in data_dict:
                rho = data_dict[g_target]["u_full"] ** 2
                color, ls = styles[g_target]
                lw = 2.2 if g_target == 0.0 else 1.7
                ax.plot(
                    xi, rho,
                    color=color, linestyle=ls, linewidth=lw,
                    label=f"$\\gamma = {int(g_target)}$"
                )
        
        #Межі ями
        ax.axvline(-L / 2, color="red", linestyle="-", linewidth=1.8, alpha=0.8, label="Well boundaries")
        ax.axvline(L / 2, color="red", linestyle="-", linewidth=1.8, alpha=0.8) 

        ax.set_xlim(-L / 2 - 0.15, L / 2 + 0.15)
        # Вертикальна вісь починається з 0
        ax.set_ylim(bottom=0)

        ax.set_title(f"Eigenfunction density $\\rho_{n}(x) = u_{n}^2(x; \\gamma)$")
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$\rho_n(x)$")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5, ncol=2, loc="upper right")

    plt.suptitle(f"Density profiles in the well of width L = {L}")
    plt.tight_layout()
    plt.show()

#%%
run_1(L=4.0, N=801)

# %%
run_2(L=2.5, N=501)

#%% Коміркове усереднення потенціалу подвійної прямокутної ями

def potential_double_well_cell_averaged(xi, h, b, a, U_c, U_out):
    x_left = xi - 0.5 * h
    x_right = xi + 0.5 * h

    #довжина перетинів інтервалів
    def overlap(a1, a2, b1, b2):
        return np.maximum(0.0, np.minimum(a2, b2) - np.maximum(a1, b1))

    # Довжина перетину кожної комірки з центральним бар'єром [-b, b]
    len_center = overlap(x_left, x_right, -b, b)

    # Довжина перетину кожної комірки із зовнішніми бар'єрами (-inf, -a] та [a, +inf)
    len_left_out = np.maximum(0.0, np.minimum(x_right, -a) - x_left)
    len_right_out = np.maximum(0.0, x_right - np.maximum(x_left, a))
    len_out = len_left_out + len_right_out

    # Точне середнє значення по комірці
    return (U_c * len_center + U_out * len_out) / h


#%% Порівняння вузлового та коміркового способів дискретизації подвійної прямокутної ями

def run_3(X=8.0, a=3.0, b=0.5, U_c=4.0, U_out=20.0):
    N_list = [201, 401, 801, 1601, 3201]

    lam1_nodal, lam2_nodal = [], []
    lam1_cell, lam2_cell = [], []
    h_list = []
    
    print(f"TEST 3: Discretization of double well (X={X}, a={a}, b={b}, U_c={U_c}, U_out={U_out})")
    header = (
        f"{'N':<6} | {'h':<9} | "
        f"{'lam1 (nodal)':<13} | {'lam1 (cell)':<13} | {'|diff lam1|':<11} | "
        f"{'lam2 (nodal)':<13} | {'lam2 (cell)':<13} | {'|diff lam2|':<11}"
    )
    print(header)
    print("-" * len(header))

    for N in N_list:
        xi, xi_int, h = create_grid(-X, X, N)
        h_list.append(h)

        # вузлова апроксимація
        U_nodal = potential_double_well(xi_int, b=b, a=a, U_c=U_c, U_out=U_out)
        states_nodal = solve_linear_eigenproblem(xi, U_nodal, h, num_states=2)
        l1_n, l2_n = states_nodal[0][0], states_nodal[1][0]

        # коміркове усереднення
        U_cell = potential_double_well_cell_averaged(xi_int, h, b=b, a=a, U_c=U_c, U_out=U_out)
        states_cell = solve_linear_eigenproblem(xi, U_cell, h, num_states=2)
        l1_c, l2_c = states_cell[0][0], states_cell[1][0]

        lam1_nodal.append(l1_n)
        lam2_nodal.append(l2_n)
        lam1_cell.append(l1_c)
        lam2_cell.append(l2_c)

        print(
            f"{N:<6} | {h:<9.6f} | "
            f"{l1_n:<13.8f} | {l1_c:<13.8f} | {abs(l1_n - l1_c):<11.2e} | "
            f"{l2_n:<13.8f} | {l2_c:<13.8f} | {abs(l2_n - l2_c):<11.2e}"
        )


#%%
run_3(X=8.0, a=3.0, b=0.5, U_c=4.0, U_out=20.0)
# %%
