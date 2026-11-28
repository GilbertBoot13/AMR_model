import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from amr6classes import amrmodel, hill_E

# Baseline parameters, same as amr6.py
r, c = 0.5, 2.0
p = dict(r=r, Nmax=6.71e7, beta=0.001, delta=0.025, alpha=0.10, alpha_c=0.02,
         epsil=0.000144, sigma=1e-5,
         Es=hill_E(c, 2*r, 2, 8), Er=hill_E(c, 2*r, 2, 2000))

# ---- Panels a and c: loop over delta, run the model, keep only the final state
def varydelta(deltas,N_frac,plasmid_frac):
    deltas = np.linspace(0.0005, 0.05, 50)
    N_frac = []
    plasmid_frac = []
    for d in deltas:
        p['delta'] = d
        x = odeint(amrmodel, [100]*6, [0, 1e6], args=(p,), mxstep=100000)[-1]
        S, S_P0, R_P1, R_C, R_CP0, R_CP1 = x
        N = x.sum()
        N_frac.append(N / p['Nmax'])
        plasmid_frac.append((R_P1 + R_CP1) / N)
        
        # ---- Panel b: no simulation needed, just the two rates
        g = deltas / (1 - p['alpha_c'])        # steady state: growth rate = death rate
        gain = p['beta'] * np.ones_like(deltas)
        loss = -p['alpha'] * g
        net = gain + loss
        delta_crit = p['beta'] * (1 - p['alpha_c']) / p['alpha']

        # ---- Plot
        fig, ax = plt.subplots(1, 3, figsize=(13, 4))

        ax[0].plot(deltas, N_frac)
        ax[0].set_ylabel('N / Nmax')

        ax[1].plot(deltas, gain, '--', label='gain: +beta')
        ax[1].plot(deltas, loss, '--', label='loss: -alpha x growth')
        ax[1].plot(deltas, net, 'k', lw=2, label='net')
        ax[1].axhline(0, color='grey')
        ax[1].set_ylabel('per-hour change in plasmid carriers')
        ax[1].legend()

        ax[2].plot(deltas, plasmid_frac)
        ax[2].set_ylabel('fraction with ARG on plasmid')

        for a in ax:
            a.axvline(delta_crit, color='grey', ls=':')
            a.set_xlabel('death rate delta')

        plt.tight_layout()
        plt.savefig('simple_fig2.png', dpi=110)


