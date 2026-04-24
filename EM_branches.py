# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 11:18:11 2026

@author: johdew
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy.constants as sc
from scipy.special import ive
from scipy.optimize import linear_sum_assignment

# Finds roots of the full EM dispersion relation as roots in a form polynomial in omg
def em_dispersion_poly_z(k, wce, wpe, vth, Nsum):
    k, wce, wpe, vth = map(float, (k, wce, wpe, vth))
    rho = vth / wce
    n = np.arange(-Nsum, Nsum + 1)
    roots_z = n.astype(np.complex128)
    Qz = np.poly1d(np.poly(roots_z))
    Rz = np.poly1d([1.0, 0.0]) * Qz
    PA = PB = PC = np.poly1d([0.0])
    lam = 0.5 * (k * rho)**2
    beta0 = -2.0 * wpe**2 * lam / wce**2
    beta1 = wpe**2 / (lam * wce**2)
    beta2 = -1j * wpe**2 / wce**2
    for ni, rz in zip(n, roots_z):
        Qn, _ = np.polydiv(Qz, np.poly1d([1.0, -rz]))
        En = ive(ni, lam)
        d = En - 0.5 * (ive(ni - 1, lam) + ive(ni + 1, lam))
        PA += beta0 * d * Qn
        if ni:
            PB += beta1 * ni**2 * En * Qn
            PC += beta2 * ni * d * Qn
    N1 = Rz - PB
    z2 = np.poly1d([1.0, 0.0, 0.0])
    Dtilde = k**2 * N1 * Rz - (wce**2 / sc.c**2) * z2 * (PA * N1 + N1 * N1 + PC * PC)
    return np.asarray(Dtilde.c, dtype=np.complex128)

# Scale them back
def em_roots_scaled(k, wce, wpe, vth, Nsum, imag_tol=None):
    p = em_dispersion_poly_z(k, wce, wpe, vth, Nsum)
    omega = np.roots(p / np.max(np.abs(p))) * wce
    if imag_tol is not None:
        omega = omega[np.abs(omega.imag) < imag_tol]
    return omega

def collect_roots_for_klist(k_list, wce, wpe, vth, Nsum, imag_tol=1e6, fmin=1.0, fmax=6e9):
    roots = []
    for k in k_list:
        omega = em_roots_scaled(k, wce, wpe, vth, Nsum, imag_tol)
        f = omega.real / (2*np.pi)
        roots.append({'k': k, 'f': np.sort(f[np.isfinite(f) & (f > fmin) & (f < fmax)])})
    return roots

def predict_next_f(branch, k_new):
    if len(branch) < 2:
        return branch[-1][1]
    k1, f1 = branch[-2]
    k2, f2 = branch[-1]
    return f2 if k2 == k1 else f2 + (f2 - f1) * (k_new - k2) / (k2 - k1)

def track_branches(roots_data, max_jump_hz=0.5e9, min_branch_len=3):
    if not roots_data:
        return []
    active = [[(roots_data[0]['k'], f)] for f in roots_data[0]['f']]
    finished = []
    for data in roots_data[1:]:
        k_now, f_now = data['k'], data['f']
        if len(f_now) == 0:
            finished.extend(active)
            active = []
            continue
        if len(active) == 0:
            active = [[(k_now, f)] for f in f_now]
            continue
        cost = np.full((len(active), len(f_now)), 1e30)
        for i, br in enumerate(active):
            f_pred = predict_next_f(br, k_now)
            for j, f in enumerate(f_now):
                df = abs(f - f_pred)
                if df <= max_jump_hz:
                    cost[i, j] = df
        rows, cols = linear_sum_assignment(cost)
        used_branches = set()
        used_roots = set()
        new_active = []
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e29:
                active[i].append((k_now, f_now[j]))
                new_active.append(active[i])
                used_branches.add(i)
                used_roots.add(j)
        finished.extend(br for i, br in enumerate(active) if i not in used_branches)
        new_active.extend([(k_now, f)] for j, f in enumerate(f_now) if j not in used_roots)
        active = new_active
    finished.extend(active)
    return [br for br in finished if len(br) >= min_branch_len]




# Plasma parameters and k space
B = 0.0911
T = 5
n0 = 3.44e16

wce = sc.e * B / sc.m_e
wpe = np.sqrt(n0 * sc.e**2 / (sc.epsilon_0 * sc.m_e))
vth = np.sqrt(2.0 * T * sc.e / sc.m_e)

k_list1 = np.linspace(1, 40000, 4000)
Nsum = 6

# Get roots from EVP
roots_data1 = collect_roots_for_klist(k_list1, wce, wpe, vth, Nsum, imag_tol=1e6, fmin=1.0, fmax=6e9,)

# Get branches
branches1 = track_branches(roots_data1, max_jump_hz=0.25e9, min_branch_len=3,)

fig, ax = plt.subplots(1, 1)
for index, br in enumerate(branches1):
    k_vals, f_vals = np.array(br).T
    ax.plot(k_vals*1e-3, f_vals*1e-9, lw=1, color='C{}'.format(index))

ax.set_xlabel(r'$k\ \mathrm{[mm^{-1}]}$')
ax.set_ylabel(r'$f\ \mathrm{[GHz]}$')
ax.grid()
plt.tight_layout()
plt.show()