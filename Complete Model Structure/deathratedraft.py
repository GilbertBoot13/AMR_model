import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from amr6classes import amrmodel, hill_E

# ---- Baseline parameters
r, c = 0.5, 2.0
P = dict(r=r, Nmax=6.71e7, beta=0.001, delta=0.025, alpha=0.10, alpha_c=0.02,
         epsil=0.000144, sigma=1e-5,
         Es=hill_E(c, 2*r, 2, 8), Er=hill_E(c, 2*r, 2, 2000))

X0 = [100.0] * 6
T_END = 1e6


def steady_state(p, delta):
    """Run to steady state at one delta. Returns (N/Nmax, plasmid fraction).

    Takes delta as an argument and copies p, so the caller's dict is never
    modified -- that matters once you start varying beta and alpha.
    """
    q = dict(p, delta=delta)
    x = odeint(amrmodel, X0, [0.0, T_END], args=(q,), mxstep=100000)[-1]
    N = x.sum()
    R_P1, R_CP1 = x[2], x[5]
    return N / p['Nmax'], (R_P1 + R_CP1) / N


def sweep_delta(p, deltas):
    """Vector of deltas -> (N_frac, plasmid_frac). For the figure."""
    out = np.array([steady_state(p, d) for d in deltas])
    return out[:, 0], out[:, 1]


def delta_crit_analytic(p):
    """Closed form: beta(1-alpha_c)/[alpha + eps(1-alpha-alpha_c)] - Er."""
    D = p['alpha'] + p['epsil'] * (1 - p['alpha'] - p['alpha_c'])
    return p['beta'] * (1 - p['alpha_c']) / D - p['Er']


def delta_crit_sim(p, lo=1e-4, hi=0.1, level=0.5, tol=1e-5):
    """Find delta_crit FROM THE SIMULATION by bisection.

    This is the one to import. Locates the delta at which the plasmid-borne
    fraction crosses `level`. Returns nan if there is no crossing in
    [lo, hi] -- check for that rather than trusting the number.

    ~16 solves instead of the 50 a sweep would cost, and it gives a value
    rather than a grid resolution.
    """
    f = lambda d: steady_state(p, d)[1] - level
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return float('nan')
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def figure(p, deltas, fname='simple_fig2.png'):
    N_frac, plasmid_frac = sweep_delta(p, deltas)

    # Panel b needs no simulation -- it is just the two terms of lambda.
    d_r = deltas + p['Er']
    g = d_r / (1 - p['alpha_c'])
    gain = p['beta'] * np.ones_like(deltas)
    loss = -g * (p['alpha'] + p['epsil'] * (1 - p['alpha'] - p['alpha_c']))

    dc = delta_crit_analytic(p)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))

    ax[0].plot(deltas, N_frac)
    ax[0].set_ylabel('N / Nmax')

    ax[1].plot(deltas, gain, '--', label='gain: +beta')
    ax[1].plot(deltas, loss, '--', label='loss: -alpha x growth')
    ax[1].plot(deltas, gain + loss, 'k', lw=2, label='net (lambda)')
    ax[1].axhline(0, color='grey')
    ax[1].set_ylabel('per-hour change in plasmid carriers')
    ax[1].legend()

    ax[2].plot(deltas, plasmid_frac)
    ax[2].set_ylabel('fraction with ARG on plasmid')

    for a in ax:
        a.axvline(dc, color='grey', ls=':')
        a.set_xlabel('death rate delta')

    plt.tight_layout()
    plt.savefig(fname, dpi=110)
    return fig


if __name__ == '__main__':
    print('delta_crit (analytic) :', delta_crit_analytic(P))
    print('delta_crit (simulated):', delta_crit_sim(P))
    figure(P, np.linspace(0.0005, 0.05, 50))
    print('baseline delta untouched:', P['delta'])