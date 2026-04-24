#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as sc
from scipy.special import ive
from scipy.optimize import linear_sum_assignment

# Gives the s^2 - D^2 for the cold EM part of the waves
def rl_full(omega, ne, B):
    wpe = np.sqrt(ne * sc.e**2 / (sc.epsilon_0 * sc.m_e))
    wpi = np.sqrt(ne * sc.e**2 / (sc.epsilon_0 * sc.m_p))
    wce = -sc.e * B / sc.m_e
    wci = sc.e * B / sc.m_p
    R = 1.0 - wpe**2 / (omega * (omega + wce)) - wpi**2 / (omega * (omega + wci))
    L = 1.0 - wpe**2 / (omega * (omega - wce)) - wpi**2 / (omega * (omega - wci))
    return R, L, wpe, wpi, wce, wci

# I used the KKT method to solve the LS (better for low lam fits)
def fit_jpole_kkt(F, Phi, f0):
    J = Phi.shape[1]
    ones = np.ones((J, 1))
    KKT = np.block([[Phi.T @ Phi, ones], [ones.T, np.zeros((1, 1))]])
    rhs = np.concatenate([Phi.T @ F, [f0]])
    return np.linalg.solve(KKT, rhs)[:-1]

# Fit for J-poles
def jpole_fixed_poles_shared(n_list, J=12, Lambda=8.0, Lambda_min=1e-6, K=600):
    lam = np.exp(np.linspace(np.log(Lambda_min), np.log(Lambda), K))
    beta = np.linspace(Lambda_min, Lambda, J)
    Phi = 1.0 / (1.0 + lam[:, None] / beta[None, :])
    r_dict = {}
    for n in n_list:
        r_dict[n] = fit_jpole_kkt(ive(n, lam), Phi, 0.0 if n >= 1 else 1.0)
    return beta, r_dict

# Eval the J-pole for fit
def jpole_eval(lam, beta, r):
    lam = np.asarray(lam)
    return np.sum(r[None, :] / (1.0 + lam[:, None] / beta[None, :]), axis=1)

# This plot checks the validity of the J-pole fit.
def plot_jpole_fit_success(n_list, beta, r_dict, Lambda_min, Lambda_max, Kplot=4000):
    lam = np.exp(np.linspace(np.log(Lambda_min), np.log(Lambda_max), Kplot))
    fig, axes = plt.subplots(len(n_list), 2, figsize=(11, 3.0 * len(n_list)), squeeze=False)
    summary = []

    for row, n in enumerate(n_list):
        exact = ive(n, lam)
        fit = jpole_eval(lam, beta, r_dict[n])
        abs_err = np.abs(fit - exact)
        rel_err = abs_err / np.maximum(np.abs(exact), 1e-30)
        summary.append((n, np.max(abs_err), np.max(rel_err), np.sqrt(np.mean(rel_err**2))))

        axes[row, 0].semilogx(lam, exact, label="exact")
        axes[row, 0].semilogx(lam, fit, "--", label=f"J-pole, J={len(beta)}")
        axes[row, 0].set_ylabel(f"n = {n}")
        axes[row, 0].grid(True, which="both", alpha=0.3)

        axes[row, 1].loglog(lam, abs_err, label="absolute error")
        axes[row, 1].loglog(lam, rel_err, "--", label="relative error")
        axes[row, 1].grid(True, which="both", alpha=0.3)

        if row == 0:
            axes[row, 0].set_title(r"$e^{-\lambda} I_n(\lambda)$ fit")
            axes[row, 1].set_title("fit error")
            axes[row, 0].legend()
            axes[row, 1].legend()

    axes[-1, 0].set_xlabel(r"$\lambda$")
    axes[-1, 1].set_xlabel(r"$\lambda$")
    plt.tight_layout()

    print("\nFit summary over lambda in [{:.3e}, {:.3e}]".format(Lambda_min, Lambda_max))
    print(" n    max_abs_err        max_rel_err        rms_rel_err")
    for n, max_abs, max_rel, rms_rel in summary:
        print(f"{n:2d}   {max_abs: .6e}    {max_rel: .6e}    {rms_rel: .6e}")

    return fig, axes, summary

# Given the poles, compute the EVP
def k2_evp(omega, ne, T_e_eV, B, beta, r_dict, n_list):
    T_e = T_e_eV * sc.e
    v_th = np.sqrt(2.0 * T_e / sc.m_e)
    wce = -sc.e * B / sc.m_e
    rho = v_th / abs(wce)
    alpha2 = (omega / abs(wce))**2

    R, L, wpe, *_ = rl_full(omega, ne, B)
    C_cold = -(omega**2 / sc.c**2) * R * L

    J = len(beta)
    P = len(n_list) * J
    w = np.zeros(P)
    d = np.zeros(P)

    idx = 0
    for n in n_list:
        denom = n**2 - alpha2
        if abs(denom) < 1e-9:
            denom = np.copysign(1e-9, denom)

        c_n = 4.0 * n**2 * wpe**2 / (v_th**2 * denom)

        for j in range(J):
            w[idx] = c_n * r_dict[n][j]
            d[idx] = 2.0 * beta[j] / rho**2
            idx += 1

    A = np.zeros((1 + P, 1 + P))
    A[0, 0] = C_cold
    A[0, 1:] = w

    for i in range(P):
        A[1 + i, 0] = d[i]
        A[1 + i, 1 + i] = -d[i]

    return np.linalg.eigvals(np.diag([-1.0] + [1.0] * P) @ A)

# Get real k roots from the k^2 EVP
def get_k_roots(omega, ne, T_e_eV, B, beta, r_dict, n_list, imag_tol=1e3, kmin=0.0, kmax=np.inf):
    k = np.sqrt(k2_evp(omega, ne, T_e_eV, B, beta, r_dict, n_list))
    mask = np.isfinite(k) & np.isclose(np.imag(k), 0.0, atol=imag_tol)
    k = np.real(k[mask])
    return np.sort(k[np.isfinite(k) & (k > kmin) & (k < kmax)])

# Collect roots as {"x": x_i, "k": k_roots} for branch tracking
def collect_k_roots(x, ne, omega, T_e_eV, B, beta, r_dict, n_list, imag_tol=1e3, kmin=0.0, kmax=np.inf):
    return [
        {
            "x": float(x_i),
            "k": get_k_roots(omega, ne_i, T_e_eV, B, beta, r_dict, n_list, imag_tol, kmin, kmax),
        }
        for x_i, ne_i in zip(x, ne)
    ]

# Predict for branch continuation
def predict_k(branch, x_new):
    if len(branch) < 2:
        return branch[-1][1]
    x1, k1 = branch[-2]
    x2, k2 = branch[-1]
    return k2 if x2 == x1 else k2 + (k2 - k1) * (x_new - x2) / (x2 - x1)

# Track k branches over x using assignment
def track_k_branches(roots_data, max_jump_k=2e3, min_branch_len=5):
    if len(roots_data) == 0:
        return []
    active = [[(roots_data[0]["x"], kk)] for kk in roots_data[0]["k"]]
    finished = []
    for data in roots_data[1:]:
        x_now = data["x"]
        k_now = data["k"]
        if len(k_now) == 0:
            finished.extend(active)
            active = []
            continue
        if len(active) == 0:
            active = [[(x_now, kk)] for kk in k_now]
            continue
        cost = np.full((len(active), len(k_now)), 1e30)
        for i, br in enumerate(active):
            k_pred = predict_k(br, x_now)
            for j, kk in enumerate(k_now):
                dk = abs(kk - k_pred)
                if dk <= max_jump_k:
                    cost[i, j] = dk
        rows, cols = linear_sum_assignment(cost)
        used_branches = set()
        used_roots = set()
        new_active = []
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e29:
                active[i].append((x_now, k_now[j]))
                new_active.append(active[i])
                used_branches.add(i)
                used_roots.add(j)
        finished.extend(br for i, br in enumerate(active) if i not in used_branches)
        new_active.extend([(x_now, kk)] for j, kk in enumerate(k_now) if j not in used_roots)
        active = new_active
    finished.extend(active)
    return [br for br in finished if len(br) >= min_branch_len]

# n_max is amount of cyclotron sums
n_max = 8
n_list = np.arange(n_max)

# J is amount of poles
J = 24

# Lambda_min and Lambda_max define the lambda space for the fit.
# Lambda = k^2 rho_Le^2 / 2.
# So given the wavenumbers you wish, and the electron larmor radius,
# choose Lambda_min and Lambda_max.
Lambda_min = 1e-2
Lambda_max = 1

# Amount of fitting points. This number is quite large, can be lower.
K = 500000

t0 = time.time()
beta, r_dict = jpole_fixed_poles_shared(n_list, J=J, Lambda=Lambda_max, Lambda_min=Lambda_min, K=K)
t1 = time.time()

print("Time taken for poles:", t1 - t0)

fig_fit, axes_fit, fit_summary = plot_jpole_fit_success(
    n_list=n_list,
    beta=beta,
    r_dict=r_dict,
    Lambda_min=Lambda_min,
    Lambda_max=Lambda_max,
    Kplot=4000,
)

# Plasma profile (you can also make T and B as a profile)
B = 0.0911
T_e_eV = 5.0

N = 1000
L = 0.075
x = np.linspace(0.0, L, N)

n0 = 3.44e16
ne = n0 * np.exp(-((x - L / 2.0) / (L / 3.0))**2)

# Compute k(x) for these angular frequencies
omega_arr = np.array([2.90]) * 2.0 * np.pi * 1e9

# Root filtering and tracking parameters
kmin = 0
kmax = 2e4
imag_tol = 1.0e3
max_jump_k = 2.0e3
min_branch_len = 5

print("Computing EVP for each x")

t2 = time.time()

fig, ax = plt.subplots()

for index, omega in enumerate(omega_arr):
    color = f"C{index}"
    label = f"{omega / (2.0 * np.pi * 1e9):.2f} GHz"
    # compute roots using EVP
    roots_data = collect_k_roots(x=x, ne=ne, omega=omega, T_e_eV=T_e_eV, B=B, beta=beta, r_dict=r_dict, n_list=n_list, imag_tol=imag_tol, kmin=kmin, kmax=kmax,)

    # track branches
    branches = track_k_branches(roots_data, max_jump_k=max_jump_k, min_branch_len=min_branch_len)
    for br in branches:
        x_vals, k_vals = np.array(br).T
        ax.plot(x_vals, k_vals, color=color, lw=1)
    ax.plot([], [], color=color, label=label)
t3 = time.time()

ax.grid()
ax.legend()
ax.set_xlabel(r"$x\ \mathrm{[m]}$")
ax.set_ylabel(r"$k\ \mathrm{[m^{-1}]}$")
ax.set_xlim(x[0], x[-1])
ax.set_ylim(kmin, kmax)

print("Time taken for EVP:", t3 - t2)
