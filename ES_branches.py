import numpy as np
import scipy.constants as sc
from scipy.special import ive
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt


def ebw_roots(B, species, k, harmonics, fmin=1.0, fmax=np.inf):
    pairs = [(sp, n) for sp in species for n in range(1, int(harmonics[sp["name"]]) + 1)]
    W = np.zeros(len(pairs))
    a = np.zeros(len(pairs))
    for j, (sp, n) in enumerate(pairs):
        wp2 = sp["n_m3"] * sp["q_C"]**2 / (sc.epsilon_0 * sp["m_kg"])
        wc = abs(sp["q_C"] * B / sp["m_kg"])
        vth = np.sqrt(2.0 * sp["T_eV"] * sc.e / sp["m_kg"])
        lam = 0.5 * (k * vth / wc)**2
        W[j] = (n * wc)**2
        a[j] = 2.0 * wp2 * n**2 * ive(n, lam) / lam if lam > 0.0 else 0.0
    M = np.diag(W) + np.outer(a, np.ones(len(a)))
    w2 = np.linalg.eigvals(M)
    w2 = np.real(w2[np.isclose(np.imag(w2), 0.0, atol=1e-6)])
    f = np.sqrt(w2[w2 > 0.0]) / (2.0 * np.pi)
    return np.sort(f[np.isfinite(f) & (f > fmin) & (f < fmax)])


def collect_roots(B, species, k_list, harmonics, fmin=1.0, fmax=np.inf):
    return [{"k": float(k), "f": ebw_roots(B, species, k, harmonics, fmin, fmax)} for k in k_list]


def predict(branch, k):
    if len(branch) < 2:
        return branch[-1][1]
    k1, f1 = branch[-2]
    k2, f2 = branch[-1]
    return f2 if k2 == k1 else f2 + (f2 - f1) * (k - k2) / (k2 - k1)


def track_branches(roots, max_jump_hz=0.5e9, min_len=3):
    active = [[(roots[0]["k"], f)] for f in roots[0]["f"]]
    finished = []
    for data in roots[1:]:
        k, f_now = data["k"], data["f"]
        if len(f_now) == 0:
            finished.extend(active)
            active = []
            continue
        if len(active) == 0:
            active = [[(k, f)] for f in f_now]
            continue
        cost = np.full((len(active), len(f_now)), 1e30)
        for i, br in enumerate(active):
            for j, f in enumerate(f_now):
                df = abs(f - predict(br, k))
                if df <= max_jump_hz:
                    cost[i, j] = df
        rows, cols = linear_sum_assignment(cost)
        used_branches = set()
        used_roots = set()
        new_active = []
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e29:
                active[i].append((k, f_now[j]))
                new_active.append(active[i])
                used_branches.add(i)
                used_roots.add(j)
        finished.extend(br for i, br in enumerate(active) if i not in used_branches)
        new_active.extend([(k, f)] for j, f in enumerate(f_now) if j not in used_roots)
        active = new_active
    finished.extend(active)
    return [br for br in finished if len(br) >= min_len]


B = 0.05
Te_eV = 5.0
Ti_eV = 5.0
ne = 5e16
ni = 5e16

species = [
    {"name": "e", "n_m3": ne, "T_eV": Te_eV, "q_C": -sc.e, "m_kg": sc.m_e},
    {"name": "i", "n_m3": ni, "T_eV": Ti_eV, "q_C": +sc.e, "m_kg": sc.m_p},
]

harmonics = {"e": 6, "i": 50}

k_min = 10.0
k_max = 5000
Nk = 250
k_list = np.linspace(k_min, k_max, Nk)

fmin = 1.0
fmax = 8.0e9

roots = collect_roots(B, species, k_list, harmonics, fmin, fmax)
branches = track_branches(roots, max_jump_hz=0.25e9, min_len=3)

fig, ax = plt.subplots(figsize=(6.6, 3.2))
for br in branches:
    k, f = np.array(br).T
    ax.plot(k*1e-3, f*1e-9, color='k', lw=1)
ax.grid(True)
ax.set_xlabel(r"$k\ \mathrm{[mm^{-1}]}$")
ax.set_ylabel(r"$f\ \mathrm{[GHz]}$")
ax.set_xlim(k_min * 1e-3, k_max * 1e-3)
ax.set_ylim(fmin * 1e-9, fmax * 1e-9)

fig.tight_layout()
plt.show()