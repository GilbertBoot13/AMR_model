"""Figure 1: all six classes over time, at two death rates. Needs amr6.py alongside."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from amr6classes import amrmodel, hill_E, LABELS

r, c = 0.5, 2.0
p = dict(r=r, Nmax=6.71e7, beta=0.001, delta=0.025, alpha=0.10, alpha_c=0.02,
         epsil=0.000144, sigma=1e-5,
         Es=hill_E(c, 2*r, 2, 8), Er=hill_E(c, 2*r, 2, 2000))

COLOURS = ['#2a78d6', '#e87ba4', '#1baf7a', '#eda100', '#eb6834', '#008300']

def run(delta, t_end):
    """Return time and the fraction of the population in each of the six classes."""
    p['delta'] = delta
    t = np.linspace(0, t_end, 1000)
    out = odeint(amrmodel, [100.0]*6, t, args=(p,), mxstep=100000)
    return t, out / out.sum(1, keepdims=True)

panels = [(0.025, 4000,  'a  delta = 0.025 (baseline), 4000 h',   1),
          (0.005, 4000,  'b  delta = 0.005, 4000 h',              1),
          (0.005, 60000, 'c  delta = 0.005, run on to 60,000 h', 1000)]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for ax, (delta, t_end, title, xscale) in zip(axes, panels):
    t, frac = run(delta, t_end)
    for i, label in enumerate(LABELS):
        ax.plot(t / xscale, frac[:, i], color=COLOURS[i], lw=2.2, label=label)
    ax.set_title(title, loc='left', fontweight='bold')
    ax.set_xlabel('time (thousand h)' if xscale > 1 else 'time (h)')
    ax.set_ylim(0, 1.02)

axes[0].set_ylabel('fraction of population')
axes[0].legend(frameon=False)
plt.tight_layout()
plt.savefig('fig1_all.png', dpi=130)