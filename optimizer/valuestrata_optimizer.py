#!/usr/bin/env python3
"""ValueStrata optimizer: the cost model and the optimization of the paper's Section 3.

Given a workload, the optimizer chooses the KV-separation threshold t, the shape of the key tree and the shape of the
value space (a value tree or a log) that minimise the cost of an average operation, Equation (1),

    J = alpha Z + beta U + gamma S,

with Z the point-lookup cost (Equations (2) and (5)), U the update cost (Equation (3)) and S the range-lookup cost
(Equation (4)), all in block I/Os of B = 4 KB. A random read costs 1, and a sequential I/O costs rho per block;
flushes and compactions are sequential, so a flushed block costs rho and a block rewritten by a compaction 2 rho.

A tree's shape is a list of levels; level i has a size ratio T_i = C_i / C_{i-1} (C_0 = the tree's flush size) and a
run limit 1 <= n_i <= T_i. The last level holds all of the tree's data. For a fixed threshold, the key tree and the
value space are shaped independently (Section 3.4), and each tree's shape is calculated, not searched: the level
cost a_i T_i / n_i + b_i n_i (Equation (8)) has its best run limit at n_i* = sqrt(a_i T_i / b_i) (Equation (7)), the
ratios give every level the same marginal cost, and survival f_i and probe positions c_i are iterated to a fixed
point. Thresholds are swept over a grid: 0 B, 64 B to the largest value size in steps of x2, and infinity (every value
inline). When every value inline costs the least but a threshold that separates values costs at most 1 % more, the
optimizer takes that threshold (Section 4).

The result is printed as a summary and as the flags of the benchmark driver bench_terark that run ValueStrata in the
chosen configuration (--flags-only prints the flags alone). A value tree runs as --system=ours; a log runs as
--system=terark (TerarkDB's log and GC) with the chosen threshold and key tree; a threshold above every value runs
--system=ours with every value inline in the shaped key tree.

Usage example (the paper's default mix J: equal shares of point lookups, range lookups of 16 keys and updates, over
25 M keys with log-normal values of median 1 KB, sigma 2.5, at most 16 KB, Zipf 0.9):

    valuestrata_optimizer.py --read_ratio=0.33 --scan_ratio=0.33 --update_ratio=0.33
"""
import argparse
import bisect
import collections
import itertools
import math
import sys
import time

import numpy as np

# ----- constants of the model (Section 3) ----------------------------------------------------------------------------
B = 4096.0                 # block size (bytes)
RHO = 0.034                # cost of one more block inside a sequential I/O, relative to a random read
DELTA = 0.25               # residual of an overlapped value read after the key-tree read (dual-path lookup)
RUN_FRACTION = 0.1         # r: share of the value tree's runs a range lookup seeks (Equation (4))
BLOOM_BITS = 10.0          # Bloom-filter bits per key in both trees
EPS = math.exp(-BLOOM_BITS * math.log(2) ** 2)   # Bloom-filter false-positive rate
MAX_RATIO = 64.0           # every size ratio T_i is capped at 64 (Section 4, the optimizer)
SEP_TIE = 0.01             # separate when that costs at most 1 % more than every value inline (Section 4)
MAX_LEVELS = 12            # level counts tried per tree
E_PTR = 8.6                # key-tree bytes of a separated value's pointer
KEY_TREE_ENTRY = 17.5      # key-tree bytes of a key (24 B key + 8 B sequence/type, prefix-compressed in blocks)
SEQ_TYPE = 8               # bytes of sequence number and type per memtable entry
MIN_VALUE = 16             # the benchmark's smallest value (log-normal sizes are clamped to [16 B, cap])
VALUE_SAMPLES = 2_000_000  # sample of value sizes the threshold statistics are taken from
VALUE_SEED = 7
INLINE = "inline"          # the infinite threshold: every value stays in the key tree
INLINE_BLOB_SIZE = 1 << 30 # bench_terark --blob_size for the infinite threshold
MIXGRAPH_THETA = 0.477     # Zipf exponent fitted (as fit_zipf_theta) to the update keys of the benchmark's MixGraph
                           # key model with its default parameters, 1.1 M draws over 25 M keys

# Flags of bench_terark that select ValueStrata (value tree, range lookups through ScanValues, 64 MB value files,
# dual-path statistics) or, for a log, TerarkDB's log and GC with ValueStrata's data blocks for large values.
OURS_FLAGS = "--system=ours --scan_values=true --target_blob_file_mb=64 --vt_spec_stats"
LOG_FLAGS = "--system=terark --target_blob_file_mb=64 --terark_gc_ratio=0.2"


# ----- workload -------------------------------------------------------------------------------------------------------
class Workload:
    """Inputs of the model. alpha, beta, gamma: point lookups, updates and range lookups per operation; ell: mean
    range-lookup length (keys); N: keys; median, sigma, cap: log-normal value sizes (bytes); theta: Zipf exponent of
    the updated keys; ops: operations after the load (they grow the value tree's last level); F: memtable bytes;
    key_raw: bytes of a key and its sequence/type in the memtable; e_key: key-tree bytes of a key."""

    def __init__(self, alpha, beta, gamma, ell=16.0, N=25_000_000, median=1024.0, sigma=2.5, cap=16384,
                 theta=0.9, ops=1_100_000, F=64 << 20, key_raw=24 + SEQ_TYPE, e_key=KEY_TREE_ENTRY):
        self.alpha, self.beta, self.gamma, self.ell = alpha, beta, gamma, ell
        self.N, self.median, self.sigma, self.cap, self.theta = N, median, sigma, cap, theta
        self.ops, self.F, self.key_raw, self.e_key = ops, F, key_raw, e_key

    def stats(self, t):
        """(phi, s_val, v_inline, byte share separated, mean value, s_key) for threshold t; s_key = key-tree bytes per
        entry: the key, plus the inline value or the pointer."""
        phi, s_val, v_in, sb, vmean = value_stats(self.median, self.sigma, self.cap, t)
        s_key = self.e_key + (1 - phi) * v_in + phi * E_PTR
        return phi, s_val, v_in, sb, vmean, s_key


_SAMPLES = {}


def value_stats(median, sigma, cap, t):
    """Share phi of values separated at threshold t (a value of v bytes is separated iff v >= t), their mean size,
    the mean inline size, the share of value bytes separated and the mean value, over a fixed sample of the
    benchmark's value sizes (log-normal, clamped to [16 B, cap], truncated to whole bytes)."""
    key = (median, sigma, cap)
    if key not in _SAMPLES:
        rng = np.random.default_rng(VALUE_SEED)
        _SAMPLES[key] = np.clip(rng.lognormal(math.log(median), sigma, VALUE_SAMPLES), MIN_VALUE, cap).astype(np.int64)
    v = _SAMPLES[key]
    if t == INLINE:
        return 0.0, 0.0, float(v.mean()), 0.0, float(v.mean())
    sep = v >= t
    phi = float(sep.mean())
    s_val = float(v[sep].mean()) if sep.any() else 0.0
    v_in = float(v[~sep].mean()) if (~sep).any() else 0.0
    return phi, s_val, v_in, float(v[sep].sum() / v.sum()), float(v.mean())


# ----- survival f_i (Section 3.2, "Handling skewness") ----------------------------------------------------------------
# Level i is compacted after K_i updates have produced E_i distinct keys, D(K_i) = E_i, with
# D(K) = sum_k (1 - (1 - p_k)^K) ~ sum_k (1 - exp(-p_k K)) for Zipf(theta) probabilities p_k over N keys;
# f_i = E_i / K_i. D is tabulated on a log grid of K and inverted by linear interpolation in ln K.
_KGRID = np.logspace(0, 12, 360)
_LOGK = np.log(_KGRID)
_CURVES = {}
_EXACT_HEAD = 20_000       # ranks summed term by term; the tail is summed by Euler-Maclaurin
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def _power_sum(a, b, theta):
    """sum_{x=a}^{b} x^-theta by Euler-Maclaurin (a >> 1, so the corrections beyond the third derivative vanish)."""
    if b < a:
        return 0.0
    la, lb = math.log(a), math.log(b)
    if abs(1.0 - theta) < 1e-12:
        integral = lb - la
    else:
        integral = math.exp((1.0 - theta) * la) * math.expm1((1.0 - theta) * (lb - la)) / (1.0 - theta)
    d1 = lambda x: -theta * x ** (-theta - 1)
    d3 = lambda x: -theta * (theta + 1) * (theta + 2) * x ** (-theta - 3)
    return integral + (a ** -theta + b ** -theta) / 2 + (d1(b) - d1(a)) / 12 - (d3(b) - d3(a)) / 720


def _distinct_tail(a, b, theta, lam):
    """sum_{x=a}^{b} (1 - exp(-lam_j x^-theta)) for every lam_j, by Euler-Maclaurin: the integral (Gauss-Legendre over
    ln x), the end-point terms and the first-derivative correction."""
    lam = np.asarray(lam, dtype=np.float64)[:, None]
    if b < a:
        return np.zeros(lam.shape[0])
    la, lb = math.log(a), math.log(b)
    panels = max(1, int(math.ceil((lb - la) / 0.125)))
    edges = np.linspace(la, lb, panels + 1)
    half = (edges[1:] - edges[:-1]) / 2
    u = ((edges[:-1] + edges[1:]) / 2)[:, None] + half[:, None] * _GL_X[None, :]
    wts = (half[:, None] * _GL_W[None, :]).ravel()
    u = u.ravel()
    x = np.exp(u)
    integral = (-np.expm1(-lam * np.exp(-theta * u)[None, :]) * x[None, :]) @ wts
    g = lambda x: -np.expm1(-lam[:, 0] * x ** -theta)
    dg = lambda x: -theta * (lam[:, 0] * x ** -theta) * np.exp(-lam[:, 0] * x ** -theta) / x
    return integral + (g(float(a)) + g(float(b))) / 2 + (dg(float(b)) - dg(float(a))) / 12


def distinct_curve(N, theta):
    """D(K) on the grid K = 10^0 .. 10^12 (360 points): expected distinct keys among K Zipf(theta) draws over N keys.
    The hottest 20,000 keys are summed term by term and the rest by Euler-Maclaurin (relative error ~1e-14), which
    avoids a sum over all N keys for every K."""
    key = (N, theta)
    if key in _CURVES:
        return _CURVES[key]
    Ks = _KGRID
    if theta <= 0:
        D = np.array([N * (1.0 - math.exp(-K / N)) for K in Ks])
    else:
        head = min(N, _EXACT_HEAD)
        w = np.arange(1, head + 1, dtype=np.float64) ** -theta
        H = float(w.sum()) + _power_sum(head + 1, N, theta)
        p = w / H
        D = np.array([float(np.sum(-np.expm1(-p * K))) for K in Ks])
        D += _distinct_tail(head + 1, N, theta, Ks / H)
    _CURVES[key] = (list(map(float, D)), list(map(float, _LOGK)))
    return _CURVES[key]


def survival(N, theta, E):
    """f = E / K for the K updates that yield E distinct keys among N keys (1 for E <= 0; E >= N takes the curve's
    end)."""
    if E <= 0:
        return 1.0
    D, logK = distinct_curve(N, theta)
    if E <= D[0]:
        lk = logK[0]
    elif E >= D[-1]:
        lk = logK[-1]
    else:
        j = bisect.bisect_right(D, E)
        x0, x1 = D[j - 1], D[j]
        lk = logK[j - 1] + (logK[j] - logK[j - 1]) * (E - x0) / (x1 - x0) if x1 > x0 else logK[j - 1]
    return min(1.0, E / max(math.exp(lk), E))


def positions(caps):
    """c_i: the share of a tree's data below level i plus half of level i's share, the probability that a lookup
    probes the runs of level i before it reaches the level holding its key (Section 3.2, "Point lookups")."""
    tot = float(sum(caps))
    w = [c / tot for c in caps]
    return [sum(w[i + 1:]) + w[i] / 2 for i in range(len(caps))]


# ----- shape calculation (Section 3.4, "Calculating the shape") -------------------------------------------------------
def _best_runs(a, b, top):
    """argmin over 1 <= n <= top of a/n + b n: the floor or ceiling of sqrt(a/b), Equation (7)."""
    if b <= 0:
        return a / top, top
    x = math.sqrt(a / b) if a > 0 else 1.0
    best = None
    for n in sorted({max(1, min(top, int(math.floor(x)))), max(1, min(top, int(math.ceil(x))))}):
        c = a / n + b * n
        if best is None or c < best[0]:
            best = (c, n)
    return best


def _caps_of(C0, ratios):
    caps, c = [], C0
    for T in ratios:
        c *= T
        caps.append(c)
    return caps


def calc_tree(beta_w, unit, b_range, b_point, N, size, C0, V_end, theta, tmax, t1max, iters=40):
    """Shape of one tree (key tree or value tree) with the least level costs.

    Level i costs a_i T_i / n_i + b_i n_i with a_i = beta_w * unit * f_i (beta_w = 2 rho beta times the tree's
    share of the entries, unit = blocks per entry: the rewrite term of Equation (3)) and b_i = b_range + b_point c_i
    (the per-run lookup cost of Equations (4) and (5)). N entries of size bytes, flush size C0, the last level holds
    V_end bytes; 1 <= T_i <= tmax, and T_1 <= t1max.

    For each level count L: the relaxed problem (real-valued n_i) gives every level the same marginal cost,
    T_i g_i'(T_i) = mu, clipped to the bounds; mu is found by bisection so the ratios multiply to V_end / C0, and
    survival and positions are iterated (damped) to a fixed point. Then the integers next to each level's
    n_i* = sqrt(a_i T_i / b_i) are tried; for fixed run limits the best ratios equalise a_i T_i / n_i (bisection
    again), and the cheapest integer shape is kept. Level counts whose relaxed cost cannot beat the best integer
    shape found so far are skipped."""
    R = V_end / C0
    if R <= 1.0 + 1e-9:                  # the data fits one flush: one level, one run
        f1 = survival(N, theta, C0 / size)
        cost, n = _best_runs(beta_w * f1 * R * unit, b_range + b_point * 0.5, 1)
        return dict(runs=[n], caps=[int(V_end)], J=cost, f=[f1])
    best = None
    relaxed = []
    for L in range(1, MAX_LEVELS + 1):
        ub = [min(tmax, t1max) if i == 0 else tmax for i in range(L)]
        if sum(math.log(u) for u in ub) < math.log(R) - 1e-9:
            continue                      # L levels cannot hold the data within the ratio bounds
        Ts = [min(u, R ** (1.0 / L)) for u in ub]
        for _ in range(iters):
            caps = _caps_of(C0, Ts)
            acc, f = C0, []
            for i in range(L):
                f.append(survival(N, theta, acc / size))
                acc += caps[i]
            pos = positions(caps) if b_point else [0.0] * L
            a = [max(1e-15, beta_w * unit * fi) for fi in f]
            b = [max(1e-15, b_range + b_point * c) for c in pos]

            def T_of(mu, ai, bi, u):
                # inverse of T g'(T) = mu: leveled (n = 1) below the knee, n = sqrt(a T / b) between, tiered (n = T)
                if ai <= bi:
                    T = mu / ai if mu <= bi else mu * mu / (ai * bi)
                else:
                    T = mu / bi if mu <= ai else mu * mu / (ai * bi)
                return min(u, max(1.0, T))

            lo, hi = -80.0, 80.0
            for _ in range(100):
                mid = (lo + hi) / 2
                if sum(math.log(T_of(math.exp(mid), ai, bi, u)) for ai, bi, u in zip(a, b, ub)) < math.log(R):
                    lo = mid
                else:
                    hi = mid
            newT = [T_of(math.exp(hi), ai, bi, u) for ai, bi, u in zip(a, b, ub)]
            newT = [math.sqrt(x * y) for x, y in zip(newT, Ts)]       # damped fixed point
            done = max(abs(math.log(x / y)) for x, y in zip(newT, Ts)) < 1e-7
            Ts = newT
            if done:
                break
        # relaxed cost with real-valued run limits: a lower bound for this level count
        g = 0.0
        for ai, bi, T in zip(a, b, Ts):
            x = math.sqrt(ai * T / bi)
            g += 2 * math.sqrt(ai * bi * T) if 1 <= x <= T else (ai * T + bi if x < 1 else ai + bi * T)
        relaxed.append((g, L, ub, Ts, a, b))
    for g, L, ub, Ts, a, b in sorted(relaxed, key=lambda x: x[0]):
        if best is not None and g >= best["J"]:
            break
        nstar = [min(T, max(1.0, math.sqrt(ai * T / bi))) for ai, bi, T in zip(a, b, Ts)]
        choices = [sorted({k for k in range(math.floor(x) - 1, math.ceil(x) + 2) if 1 <= k <= u})
                   for x, u in zip(nstar, ub)]
        for ns in itertools.product(*choices):
            T2 = [max(n, min(u, t)) for n, u, t in zip(ns, ub, Ts)]
            for _ in range(iters):
                caps = _caps_of(C0, T2)
                acc, f2 = C0, []
                for k in range(L):
                    f2.append(survival(N, theta, acc / size))
                    acc += caps[k]
                w = [max(1e-15, beta_w * unit * fk) / n for fk, n in zip(f2, ns)]
                lo, hi = -80.0, 80.0
                for _ in range(100):
                    mid = (lo + hi) / 2
                    if sum(math.log(min(u, max(n, math.exp(mid) / wk))) for wk, n, u in zip(w, ns, ub)) < math.log(R):
                        lo = mid
                    else:
                        hi = mid
                newT = [min(u, max(n, math.exp(hi) / wk)) for wk, n, u in zip(w, ns, ub)]
                newT = [math.sqrt(x * y) for x, y in zip(newT, T2)]
                done = max(abs(math.log(x / y)) for x, y in zip(newT, T2)) < 1e-7
                T2 = newT
                if done:
                    break
            caps = _caps_of(C0, T2)
            caps[-1] = V_end
            acc, J, fs, runs, prev = C0, 0.0, [], [], C0
            pos = positions(caps) if b_point else [0.0] * L
            for k in range(L):
                fk = survival(N, theta, acc / size)
                acc += caps[k]
                T = caps[k] / prev
                prev = caps[k]
                n = min(ns[k], max(1, int(T)))
                J += beta_w * fk * T * unit / n + (b_range + b_point * pos[k]) * n
                fs.append(fk)
                runs.append(n)
            if best is None or J < best["J"]:
                best = dict(runs=runs, caps=[int(x) for x in caps], J=J, f=fs)
    return best


# ----- the model ------------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, wl):
        self.wl = wl

    def key_flush(self, s_key, vmean):
        """C_0 of the key tree: the key-tree bytes of one memtable flush."""
        return self.wl.F * s_key / (self.wl.key_raw + vmean)

    def key_tree(self, s_key, vmean):
        """Key-tree shape. a_i = 2 rho beta f_i s_key/B, b_i = gamma + alpha eps c_i (Section 3.4); level 1 holds at
        most one memtable, C_1 <= F."""
        wl = self.wl
        C0 = self.key_flush(s_key, vmean)
        t = calc_tree(2 * RHO * wl.beta, s_key / B, wl.gamma, wl.alpha * EPS, wl.N, s_key, C0, wl.N * s_key,
                      wl.theta, tmax=MAX_RATIO, t1max=wl.F / C0)
        return dict(caps=t["caps"], runs=t["runs"], C0=C0)

    def value_space(self, phi, s_val, sb, b_range):
        """Value-space shape: the best value tree, or the log if that costs less. In the value tree
        a_i = 2 rho beta phi f_i s_val/B and b_i = b_range + alpha phi (1 - delta) eps c_i (Section 3.4), with
        b_range = gamma r, or 0 where the cap of Equation (4) holds."""
        wl = self.wl
        Ns, Fv = max(1, int(phi * wl.N)), wl.F * sb
        V = Ns * s_val
        V_end = V + wl.beta * phi * wl.ops * s_val
        tree = calc_tree(2 * RHO * wl.beta * phi, s_val / B, b_range,
                         wl.alpha * phi * EPS * (1 - DELTA), Ns, s_val, Fv, V_end, wl.theta,
                         tmax=MAX_RATIO, t1max=MAX_RATIO)
        # Tree against log by their shape-dependent costs: the tree's level costs against the log's R runs (every flush
        # stays a run, nothing is rewritten), of which a range lookup reads at most l phi values, one read each
        # (Equation (4)), less the rho per value its random reads save over the tree's sequential reads; the tree's
        # dual-path lookup saves point lookups 1 - delta of a value read (Equation (5); its false positives are
        # already in the tree's cost).
        R = (V + wl.beta * phi * wl.ops * s_val / 2) / Fv
        J_log = wl.gamma * min(R, wl.ell * phi) - wl.gamma * RHO * wl.ell * phi * min(1.0, s_val / B)
        J_tree = tree["J"] - wl.alpha * phi * (1 - DELTA)
        if J_log < J_tree:
            return dict(log=True, runs=[], caps=[int(V_end)], f=[1.0], C0=Fv)
        return dict(log=False, runs=tree["runs"], caps=tree["caps"], f=tree["f"], C0=Fv)

    def evaluate(self, cfg):
        """J = alpha Z + beta U + gamma S (Equation (1)) of a configuration (threshold, key tree, value space)."""
        wl = self.wl
        phi, s_val, v_in, sb, vmean, s_key = wl.stats(cfg["t"])
        kt = cfg["kt"]
        # key tree: flush at rho per block, rewrites at 2 rho per block for the surviving share (Equation (3))
        C = [self.key_flush(s_key, vmean)] + kt["caps"]
        rew, acc = 0.0, 0.0
        for j in range(1, len(C)):
            acc += C[j - 1]
            rew += survival(wl.N, wl.theta, acc / s_key) * (C[j] / C[j - 1]) / kt["runs"][j - 1]
        U = s_key / B * (RHO + 2 * RHO * rew)
        # range lookup: a seek per key-tree run and rho per key-tree block (Equation (4))
        S = sum(kt["runs"]) + RHO * (wl.ell * s_key / B)
        # point lookup: one key-tree read plus its Bloom-filter false positives (Equation (2))
        Z = 1 + sum(n * EPS * c for n, c in zip(kt["runs"], positions(kt["caps"])))
        vt = cfg["vt"]
        if phi > 0 and vt is not None:
            Ns, Fv = max(1, int(phi * wl.N)), wl.F * sb
            if vt["log"]:
                # a log: flushed once, never compacted (its GC is not charged); a random read per value in range
                # lookups, at most one per log file; the value read follows the key-tree read
                R = (Ns * s_val + wl.beta * phi * wl.ops * s_val / 2) / Fv
                U += phi * s_val / B * RHO
                S += min(R, wl.ell * phi) + RHO * wl.ell * phi * max(0.0, s_val / B - 1.0)
                Z += phi
            else:
                Cv = [Fv] + vt["caps"]
                rew, acc = 0.0, 0.0
                for i in range(1, len(Cv)):
                    acc += Cv[i - 1]
                    rew += survival(Ns, wl.theta, acc / s_val) * (Cv[i] / Cv[i - 1]) / vt["runs"][i - 1]
                U += phi * s_val / B * (RHO + 2 * RHO * rew)
                S += min(RUN_FRACTION * sum(vt["runs"]), wl.ell * phi) + RHO * wl.ell * phi * s_val / B
                # dual-path lookup (Equation (5)): the value read costs delta, or a full read after a false positive
                P_fp = min(1.0, sum(n * EPS * c for n, c in zip(vt["runs"], positions(vt["caps"]))))
                Z += phi * (DELTA + P_fp * (1 - DELTA))
        J = wl.alpha * Z + wl.beta * U + wl.gamma * S
        return dict(J=J, Z=Z, U=U, S=S, phi=phi)

    def solve(self, t):
        """Best key tree and value space for threshold t (the two are independent for a fixed t)."""
        phi, s_val, v_in, sb, vmean, s_key = self.wl.stats(t)
        kt = self.key_tree(s_key, vmean)
        if phi <= 0:
            cfg = dict(t=t, kt=kt, vt=None)
            return cfg, self.evaluate(cfg)
        rows = []
        for b_range in (self.wl.gamma * RUN_FRACTION, 0.0):   # Equation (4): with and without the range term
            cfg = dict(t=t, kt=kt, vt=self.value_space(phi, s_val, sb, b_range))
            rows.append((cfg, self.evaluate(cfg)))
        return min(rows, key=lambda x: x[1]["J"])

    def optimize(self, thresholds):
        """Equation (6): the configuration with the least J over the threshold grid (the first on ties). If it keeps
        every value inline, the cheapest configuration that separates values wins when it costs at most SEP_TIE more."""
        rows = [self.solve(t) for t in thresholds]
        best = min(rows, key=lambda x: x[1]["J"])
        sep = [x for x in rows if x[0]["vt"] is not None]
        if best[0]["vt"] is None and sep:
            alt = min(sep, key=lambda x: x[1]["J"])
            if alt[1]["J"] <= (1 + SEP_TIE) * best[1]["J"]:
                best = alt
        return best, rows


def threshold_grid(cap, step=2.0):
    """0 B, then 64 B up to the largest value size in steps of x step, and the infinite threshold."""
    g, t = [0], 64.0
    while t <= cap * 1.001:
        g.append(int(round(t)))
        t *= step
    return g + [INLINE]


# ----- bench_terark flags ---------------------------------------------------------------------------------------------
def _mb(caps):
    return ",".join(str(max(1, round(c / 2 ** 20))) for c in caps)


def pacing_factor(wl, t, vt, theta):
    """--vt_pace_w: the value tree's rewrite factor W = 1 + s_b sum_i f_i T_i / n_i (s_b = share of value bytes
    separated), for the capacities the engine is given (whole MB). The engine limits flush and compaction writes to
    W times the user bytes written."""
    phi, s_val, _, sb, _, _ = wl.stats(t)
    Ns = int(phi * wl.N)
    C = [wl.F * sb] + [max(1, round(c / 2 ** 20)) * 2 ** 20 for c in vt["caps"]]
    acc, x = 0.0, 0.0
    for i in range(1, len(C)):
        acc += C[i - 1]
        x += survival(Ns, theta, acc / s_val) * (C[i] / C[i - 1]) / vt["runs"][i - 1]
    return 1 + sb * x


def bench_flags(wl, cfg, pace_theta):
    """bench_terark flags that run the configuration (workload flags are not included).

    Key tree: level capacities (MB) and run limits, levels sized by key-tree bytes (--kt_plain_size). Value tree:
    capacities and run limits, every run above the last level drained into it after the load so the test starts
    from the shape's steady state (--vt_drain_after_load), dual-path lookup (--vt_spec_aio) and write pacing
    (--vt_pace_w). A log runs TerarkDB's value log and GC with ValueStrata's data blocks for large values and write
    pacing (--kv_mech)."""
    t, kt, vt = cfg["t"], cfg["kt"], cfg["vt"]
    key = f"--kt_plain_size --kt_caps_mb={_mb(kt['caps'])} --kt_runs={','.join(map(str, kt['runs']))}"
    if vt is None:
        return f"{OURS_FLAGS} --blob_size={INLINE_BLOB_SIZE} {key}"
    # TerarkDB separates values of at least --blob_size bytes that are also at least as long as their key; the
    # threshold 0 B is passed as 8
    blob = f"--blob_size={max(8, t)}"
    if vt["log"]:
        return f"{LOG_FLAGS} {blob} {key} --kv_mech"
    val = f"--vt_runs={','.join(map(str, vt['runs']))} --vt_caps_mb={_mb(vt['caps'])} --vt_drain_after_load"
    W = pacing_factor(wl, t, vt, pace_theta)
    return f"{OURS_FLAGS} {blob} {val} {key} --vt_spec_aio --vt_pace_w={W:.2f}"


# ----- workload inputs ------------------------------------------------------------------------------------------------
def fit_zipf_theta(counts):
    """Zipf exponent of non-Zipf keys: sort the per-key update counts, fit a line to ln(count) against ln(rank) at
    ranks 10 to 100,000, and return minus its slope (a Zipf distribution with exponent theta gives slope -theta)."""
    c = np.sort(np.asarray([x for x in counts if x > 0], dtype=np.float64))[::-1]
    ranks = [r for r in (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000) if r < len(c)]
    if len(ranks) < 2:
        raise ValueError("too few distinct keys to fit a Zipf exponent")
    x = np.log(ranks)
    y = np.log(c[np.array(ranks) - 1])
    return float(-np.polyfit(x, y, 1)[0])


def scan_length_mean(dist):
    """Mean range-lookup length of the benchmark's --scan_len_dist: 'w:lo-hi,...' segments (a length drawn
    log-uniformly in [lo, hi + 1) and rounded down; uniform if lo = 0) or 'table:FILE' (lines 'length weight')."""
    segs = []
    if dist.startswith("table:"):
        with open(dist[6:]) as f:
            for line in f:
                p = line.split()
                if len(p) >= 2 and float(p[1]) > 0:
                    segs.append((float(p[1]), int(float(p[0])), int(float(p[0]))))
    else:
        for s in dist.split(","):
            w, r = s.split(":")
            lo, hi = (int(x) for x in r.split("-"))
            if float(w) > 0:
                segs.append((float(w), max(0, lo), max(max(0, lo), hi)))
    tot, mean = sum(w for w, _, _ in segs), 0.0
    for w, lo, hi in segs:
        if lo >= hi:
            m = lo
        elif lo == 0:
            m = hi / 2
        else:
            span = math.log((hi + 1) / lo)
            m = sum(k * math.log((k + 1) / k) for k in range(lo, hi + 1)) / span
        mean += w / tot * m
    return mean


def read_update_keys(path):
    """Per-key update counts from a file with the key of every update, one per line."""
    with open(path) as f:
        return list(collections.Counter(line.strip() for line in f if line.strip()).values())


# ----- command line ---------------------------------------------------------------------------------------------------
def shape_table(name, C0, caps, runs, fs):
    lines = [f"{name}: {len(caps)} level(s), flush C_0 = {C0 / 2 ** 20:.1f} MB",
             f"  {'level':>5} {'T_i':>8} {'n_i':>5} {'f_i':>6}"]
    prev = C0
    for i, (c, n, f) in enumerate(zip(caps, runs, fs)):
        lines.append(f"  {i + 1:>5} {c / prev:8.2f} {n:5d} {f:6.3f}")
        prev = c
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("operation mix (as the benchmark: point lookups, range lookups, the rest updates)")
    g.add_argument("--read_ratio", type=float, default=0.33, help="share of point lookups")
    g.add_argument("--scan_ratio", type=float, default=0.33, help="share of range lookups")
    g.add_argument("--update_ratio", type=float, default=None,
                   help="share of updates (default: 1 - read_ratio - scan_ratio, inserts and read-modify-writes "
                        "included). Only the proportions of the three shares matter; the paper optimized its default "
                        "mix J (--read_ratio=0.33 --scan_ratio=0.33) with equal shares, --update_ratio=0.33")
    g.add_argument("--insert_ratio", type=float, default=0.0,
                   help="inserts of new keys, part of the updates (the model counts an insert as an update)")
    g.add_argument("--rmw_ratio", type=float, default=0.0,
                   help="read-modify-writes, part of the updates (the model counts one as a point lookup plus an "
                        "update)")
    g = ap.add_argument_group("data")
    g.add_argument("--num_keys", type=int, default=25_000_000, help="number of keys N")
    g.add_argument("--key_size", type=int, default=24,
                   help="key bytes; with 8 B of sequence number and type per entry, it sets the key tree's share of "
                        "a memtable flush")
    g.add_argument("--key_tree_entry", type=float, default=KEY_TREE_ENTRY,
                   help="key-tree bytes per key without its value (17.5 B measured for the benchmark's 24-byte keys)")
    g.add_argument("--value_median", type=float, default=1024, help="log-normal value size median (bytes)")
    g.add_argument("--value_sigma", type=float, default=2.5, help="log-normal value size sigma")
    g.add_argument("--value_cap", type=int, default=16384, help="largest value size (bytes)")
    g = ap.add_argument_group("keys and range lookups")
    g.add_argument("--key_model", choices=("zipf", "mixgraph"), default="zipf",
                   help="key distribution of the benchmark; mixgraph uses theta = %g, fitted to its update keys"
                        % MIXGRAPH_THETA)
    g.add_argument("--zipf", type=float, default=0.9, help="Zipf exponent of the keys")
    g.add_argument("--zipf_write", type=float, default=-1, help="Zipf exponent of the updated keys (-1 = --zipf)")
    g.add_argument("--theta", type=float, default=None,
                   help="skew theta of the model, overriding the key model's")
    g.add_argument("--fit_theta_from", metavar="FILE", default=None,
                   help="fit theta to a trace of updated keys (one key per line), as for keys that are not Zipf")
    g.add_argument("--scan_length", type=float, default=16, help="mean range-lookup length ell (keys)")
    g.add_argument("--scan_len_dist", default="",
                   help="range-lookup length distribution as the benchmark's flag; its mean replaces --scan_length")
    g = ap.add_argument_group("system")
    g.add_argument("--write_buffer_mb", type=int, default=64, help="memtable size F (MB)")
    g.add_argument("--test_ops", type=int, default=1_100_000,
                   help="operations after the load, warm-up included; they grow the value tree's last level (the "
                        "paper used 1.1 M for every workload)")
    g.add_argument("--threshold_step", type=float, default=2.0, help="step of the threshold grid")
    ap.add_argument("--table", action="store_true", help="also print the best configuration's J for every threshold")
    ap.add_argument("--flags-only", "--flags_only", dest="flags_only", action="store_true",
                    help="print only the bench_terark flags")
    a = ap.parse_args(argv)

    beta = a.update_ratio if a.update_ratio is not None else round(1.0 - a.read_ratio - a.scan_ratio, 12)
    if beta < -1e-9 or a.insert_ratio + a.rmw_ratio > beta + 1e-9:
        ap.error("the shares of inserts and read-modify-writes must fit in the updates")
    zipf_write = a.zipf_write if a.zipf_write >= 0 else a.zipf
    if a.theta is not None:
        theta = a.theta
    elif a.fit_theta_from:
        theta = fit_zipf_theta(read_update_keys(a.fit_theta_from))
    elif a.key_model == "mixgraph":
        theta = MIXGRAPH_THETA
    else:
        theta = zipf_write
    ell = scan_length_mean(a.scan_len_dist) if a.scan_len_dist else a.scan_length
    wl = Workload(alpha=a.read_ratio + a.rmw_ratio, beta=max(0.0, beta), gamma=a.scan_ratio, ell=ell, N=a.num_keys,
                  median=a.value_median, sigma=a.value_sigma, cap=a.value_cap, theta=theta, ops=a.test_ops,
                  F=a.write_buffer_mb << 20, key_raw=a.key_size + SEQ_TYPE, e_key=a.key_tree_entry)

    t0 = time.time()
    model = Model(wl)
    (cfg, r), rows = model.optimize(threshold_grid(a.value_cap, a.threshold_step))
    secs = time.time() - t0
    # The engine's write pacing takes the Zipf exponent of the benchmark's update keys (--zipf_write, else --zipf),
    # also when the keys come from another key model; this is how the paper's runs computed it.
    flags = bench_flags(wl, cfg, zipf_write)
    if a.flags_only:
        print(flags)
        return 0

    t = cfg["t"]
    phi, s_val, _, sb, vmean, s_key = wl.stats(t)
    out = [f"workload: point {wl.alpha:g}, update {wl.beta:g}, range {wl.gamma:g} (mean length {wl.ell:g}); "
           f"{wl.N:,} keys; values log-normal median {wl.median:g} B, sigma {wl.sigma:g}, cap {wl.cap} B "
           f"(mean {vmean:.0f} B); theta {wl.theta:g}; memtable {a.write_buffer_mb} MB"]
    if t == INLINE or cfg["vt"] is None:
        out.append("threshold: infinite (every value inline)" if t == INLINE else
                   f"threshold: {t} B (no value reaches it: every value inline)")
    else:
        out.append(f"threshold: {t} B, separating {100 * phi:.1f} % of the values ({100 * sb:.1f} % of the value "
                   f"bytes, mean {s_val:.0f} B)")
    kt = cfg["kt"]
    fk, acc = [], kt["C0"]
    for c in kt["caps"]:
        fk.append(survival(wl.N, wl.theta, acc / s_key))
        acc += c
    out += shape_table("key tree", kt["C0"], kt["caps"], kt["runs"], fk)
    vt = cfg["vt"]
    if vt is not None and vt["log"]:
        out.append("value space: log (TerarkDB's value log and GC)")
    elif vt is not None:
        out += shape_table("value tree", vt["C0"], vt["caps"], vt["runs"], vt["f"])
    out.append(f"predicted cost: J = {r['J']:.4f} block I/Os per operation (Z = {r['Z']:.3f}, U = {r['U']:.3f}, "
               f"S = {r['S']:.3f})")
    if a.table:
        out.append("per threshold: " + ", ".join(f"{c['t']}: {x['J']:.4f}" for c, x in rows))
    out.append(f"optimization: {secs:.1f} s")
    out.append("bench_terark flags:")
    out.append(flags)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
