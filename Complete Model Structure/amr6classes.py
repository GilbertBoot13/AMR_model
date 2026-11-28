"""
Six-class ODE model: antibiotic resistance gene (ARG) carriage on plasmid vs chromosome.

Built on the slurry-tank model of Baker et al. (2016), with segregational loss
from Arya et al. (2021). Splits the single resistant class into four, so that
the same ARG can be carried chromosomally, on a plasmid, or both.

Classes
    S      no chromosomal ARG, no plasmid
    S_P0   no chromosomal ARG, plasmid without ARG
    R_P1   no chromosomal ARG, plasmid carrying ARG
    R_C    chromosomal ARG, no plasmid
    R_CP0  chromosomal ARG, plasmid without ARG
    R_CP1  chromosomal ARG, plasmid carrying ARG

Taken from the source papers
    Logistic growth r(1 - N/Nmax)                              Baker Eq 1-2, Arya Eq 1-2
    Frequency-dependent conjugation beta*recipients*donors/N   Baker Eq 1-2, Arya Eq 1-2
    Antibiotic-induced death via Hill function Es, Er          Arya Eq 3 (additive death)
    Segregational plasmid loss epsilon                         Arya Eq 1-2, Table 1
    Transposition rate sigma                                   Sousa et al. (2013)

Key assumptions
    - Plasmid-bearing cells cannot receive a second plasmid (entry exclusion,
      and P0/P1 share a backbone so are incompatible). Only S and R_C are
      recipients.
    - Two fitness costs, one per location: alpha for carrying the plasmid, and
      alpha_c for carrying the ARG on the chromosome. Double carriers (R_CP0,
      R_CP1) pay both. This follows the two-cost structure used by the
      strain-structure model (bioRxiv 2026), which splits cost by location
      rather than separating plasmid-carriage cost from ARG cost. With
      alpha_c = 0 the model reduces to a single plasmid-only cost.
    - One background death rate delta for all classes.
    - Transposition copies the ARG (the donor keeps its copy), so both donor
      classes move to R_CP1. One rate sigma is used for both directions,
      justifiable for a low-copy conjugative plasmid where target-site
      availability is roughly symmetric.
    - Transposition is replication-coupled: it scales with the division rate,
      matching the per-generation units in which the rate was measured.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

LABELS = ['S', 'S_P0', 'R_P1', 'R_C', 'R_CP0', 'R_CP1']


def hill_E(c, Emax, H, MIC):
    # Antibiotic-induced death rate (per hour) at concentration c.
    return Emax * c**H / (MIC**H + c**H)


def amrmodel(x, t, p):
    r, Nmax = p['r'], p['Nmax']
    Es, Er = p['Es'], p['Er']
    delta = p['delta']
    beta, epsil = p['beta'], p['epsil']
    alpha, alpha_c = p['alpha'], p['alpha_c']
    sigma = p['sigma']

    S, S_P0, R_P1, R_C, R_CP0, R_CP1 = x

    N = S + S_P0 + R_P1 + R_C + R_CP0 + R_CP1
    growth = r * (1 - N / Nmax)

    # --- Conjugation -------------------------------------------------------
    # Donor pools, grouped by plasmid cargo. Ex. R_CP0 donates P0 and R_CP1
    # donates P1.
    donP0 = S_P0 + R_CP0
    donP1 = R_P1 + R_CP1

    # Only plasmid-free cells (S, R_C) are recipients.
    conj_S_P0  = beta * S   * donP0 / N
    conj_S_P1  = beta * S   * donP1 / N
    conj_RC_P0 = beta * R_C * donP0 / N
    conj_RC_P1 = beta * R_C * donP1 / N

    # --- Division of plasmid-bearing classes -------------------------------
    # Divisions only (no death here). A fraction epsil of divisions produces a
    # plasmid-free daughter (segregational loss); the rest stay in the class.
    # Costs are additive by location: alpha for the plasmid, alpha_c for the
    # chromosomal ARG. R_CP0 and R_CP1 carry both and so pay both.
    div_S_P0  = growth * (1 - alpha)           * S_P0
    div_R_P1  = growth * (1 - alpha)           * R_P1
    div_R_CP0 = growth * (1 - alpha - alpha_c) * R_CP0
    div_R_CP1 = growth * (1 - alpha - alpha_c) * R_CP1

    # --- Transposition -----------------------------------------------------
    # The ARG is copied, not moved, so each donor gains a second copy and
    # becomes R_CP1. Only R_P1 and R_CP0 can donate: the other classes either
    # carry no ARG or already carry both copies.
    trans_P_to_C = sigma * div_R_P1     # plasmid -> chromosome
    trans_C_to_P = sigma * div_R_CP0    # chromosome -> plasmid

    # --- Death -------------------------------------------------------------
    # Background death delta for everyone, plus antibiotic-induced death:
    # Es for sensitive classes, Er for resistant ones.
    die_s = delta + Es
    die_r = delta + Er

    # --- Equations ---------------------------------------------------------
    # S: sensitive, no plasmid cost. Loses cells to conjugation, regains them
    # when S_P0 or R_P1 segregate.
    dS = (growth * S
          - die_s * S
          - conj_S_P0 - conj_S_P1
          + epsil * (div_S_P0 + div_R_P1))

    dS_P0 = ((1 - epsil) * div_S_P0
             - die_s * S_P0
             + conj_S_P0)

    dR_P1 = ((1 - epsil) * div_R_P1
             - die_r * R_P1
             - trans_P_to_C
             + conj_S_P1)

    # R_C: resistant, no plasmid cost, but pays the chromosomal ARG cost.
    dR_C = (growth * (1 - alpha_c) * R_C
            - die_r * R_C
            - conj_RC_P0 - conj_RC_P1
            + epsil * (div_R_CP0 + div_R_CP1))

    dR_CP0 = ((1 - epsil) * div_R_CP0
              - die_r * R_CP0
              - trans_C_to_P
              + conj_RC_P0)

    dR_CP1 = ((1 - epsil) * div_R_CP1
              - die_r * R_CP1
              + trans_P_to_C
              + trans_C_to_P
              + conj_RC_P1)

    return [dS, dS_P0, dR_P1, dR_C, dR_CP0, dR_CP1]


if __name__ == "__main__":
    c = 2.0                    # Baker's concentration is of this order
                               # (theta/(gamma*V) ~ 1-10 ug/L), will sweep.

    r = 0.5                    # From Baker et al. (2016)
    delta = 0.005              # background death rate

    # Baker's Emax was a dimensionless growth multiplier (2.0). Scaling by r
    # converts it to an additive death rate, preserving zero net growth of S
    # at c = MICs.
    Emax = 2.0 * r
    H = 2.0                    # From Baker et al. (2016)
    MICs, MICr = 8.0, 2000.0   # From Baker et al. (2016)

    params = dict(
        r=r,
        Nmax=6.71e7,         # From Arya et al. (2021)
        Es=hill_E(c, Emax, H, MICs),
        Er=hill_E(c, Emax, H, MICr),
        beta=0.001,          # From Baker et al. (2016)
        delta=delta,
        alpha=   0.10,       # plasmid carriage cost. Both papers take 0.1.
        alpha_c= 0.02,        # signficant literature suggests seperate cost 
                             # for chromosome carriage Rajer &
                             # Sandegren (2022)
        epsil=0.000144,      # From Arya et al. (2021)
        sigma=1e-2,          # per division. Sousa et al. (2013) pooled
                             # genomic rate 1.15e-5 per element per
                             # generation. Sweep 1e-7 to 1e-4.
    )

    x0 = [100.0] * 6          # equal start: no class favoured by initial conditions
    t = np.arange(0, 10**5, 0.5)
    out = odeint(amrmodel, x0, t, args=(params,))

    print("Es = %.4f   Er = %.4g" % (params['Es'], params['Er']))
    print("min value anywhere = %.4g" % out.min())   # negative => invalid run
    print("final N / Nmax = %.4f" % (out[-1].sum() / params['Nmax']))
    print("\nfinal state:")
    tot = out[-1].sum()
    for lab, v in zip(LABELS, out[-1]):
        print("  %-6s %12.4e   (%.4f)" % (lab, v, v / tot))

    for i, lab in enumerate(LABELS):
        plt.plot(t, out[:, i], label=lab)
    # log scale: classes span many orders of magnitude
    plt.yscale('linear'); plt.legend(); plt.xlabel('time (h)'); plt.ylabel('cells')
    plt.savefig('amr6.png', dpi=110)