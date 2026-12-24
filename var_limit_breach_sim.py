"""Market risk analyst: the desk is over its VaR limit. Why, and what is the cheapest fix?

A simulated case (synthetic data, $ millions). A five-position desk has a 1-day 99% VaR limit.
Overnight three things change: volatility rises, correlations rise (less diversification) and
the credit position grows. The analyst
  1. attributes the VaR increase to volatility, correlation and position changes,
  2. finds which positions drive today's VaR (component VaR),
  3. compares a pro-rata cut with a targeted cut,
  4. checks the new VaR against simulated days from today's regime.

Run:  python var_limit_breach_sim.py
"""
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
Z99 = 2.3263478740
LIMIT = 3.0                                    # 1-day 99% VaR limit, $m (sized so the desk starts near 80% utilisation)
NAMES = ["Equity", "Rates", "FX", "Credit", "Commodity"]
W_Y = np.array([60.0, 100.0, 40.0, 50.0, 30.0])       # notional exposure yesterday, $m
W_T = np.array([60.0, 100.0, 40.0, 65.0, 30.0])       # today: credit position grew
V_Y = np.array([0.010, 0.004, 0.006, 0.005, 0.015])   # daily volatility yesterday
V_T = np.array([0.013, 0.004, 0.006, 0.008, 0.019])   # today: equity, credit, commodity more volatile

def corr(pairs):
    c = np.eye(5)
    for (i, j), v in pairs.items():
        c[i, j] = c[j, i] = v
    return c

# order: Equity 0, Rates 1, FX 2, Credit 3, Commodity 4
C_Y = corr({(0,1): -0.30, (0,2): 0.20, (0,3): 0.50, (0,4): 0.20, (1,2): 0.00,
            (1,3): -0.10, (1,4): 0.00, (2,3): 0.15, (2,4): 0.20, (3,4): 0.15})
C_T = corr({(0,1): 0.00, (0,2): 0.40, (0,3): 0.80, (0,4): 0.50, (1,2): 0.10,
            (1,3): 0.20, (1,4): 0.10, (2,3): 0.40, (2,4): 0.40, (3,4): 0.45})
assert np.linalg.eigvalsh(C_Y).min() > 0 and np.linalg.eigvalsh(C_T).min() > 0

def cov(v, c): return np.outer(v, v) * c
def sigma_p(w, v, c): return float(np.sqrt(w @ cov(v, c) @ w))
def var99(w, v, c): return Z99 * sigma_p(w, v, c)

def component_var(w, v, c):
    """Euler decomposition: the pieces add up exactly to total VaR."""
    S = cov(v, c)
    return Z99 * w * (S @ w) / sigma_p(w, v, c)

def attribution():
    """Share of the VaR increase due to volatility, correlation and positions.
    Averaged over all 6 orders of applying the changes, because a one-order answer depends on the order."""
    state = {"vol": (V_Y, V_T), "corr": (C_Y, C_T), "pos": (W_Y, W_T)}
    def f(on):
        v = V_T if "vol" in on else V_Y
        c = C_T if "corr" in on else C_Y
        w = W_T if "pos" in on else W_Y
        return var99(w, v, c)
    factors = list(state)
    contrib = {k: 0.0 for k in factors}
    seq_vol_first = {}
    for order in itertools.permutations(factors):
        on = set()
        for k in order:
            before = f(on); on.add(k); contrib[k] += (f(on) - before) / 6
    # one fixed order for comparison: vol, then corr, then positions
    on = set()
    for k in ("vol", "corr", "pos"):
        before = f(on); on.add(k); seq_vol_first[k] = f(on) - before
    seq_pos_first = {}
    on = set()
    for k in ("pos", "corr", "vol"):
        before = f(on); on.add(k); seq_pos_first[k] = f(on) - before
    return contrib, seq_vol_first, seq_pos_first

def prorata_cut():
    scale = LIMIT / var99(W_T, V_T, C_T)
    w = W_T * scale
    return w, W_T - w

def targeted_cut(step=0.5):
    """Sell, in small steps, from the position with the highest marginal VaR per $ until under the limit."""
    w = W_T.copy()
    S = cov(V_T, C_T)
    while var99(w, V_T, C_T) > LIMIT:
        marginal = (S @ w) / sigma_p(w, V_T, C_T)          # change in sigma per $ held
        marginal = np.where(w >= step, marginal, -np.inf)
        w[int(np.argmax(marginal))] -= step
    return w, W_T - w

def main():
    rng = np.random.default_rng(SEED)
    vy, vt = var99(W_Y, V_Y, C_Y), var99(W_T, V_T, C_T)
    print(f"Limit {LIMIT:.1f} | VaR yesterday {vy:.2f} ({vy/LIMIT:.0%} of limit) | VaR today {vt:.2f} ({vt/LIMIT:.0%} of limit, "
          f"excess {vt - LIMIT:.2f})")

    contrib, sv, sp = attribution()
    print("\nWHY did VaR rise? change in VaR, $m")
    print(f"  total change {vt - vy:+.2f}")
    for k, lab in (("vol", "volatility"), ("corr", "correlation"), ("pos", "positions")):
        print(f"  {lab:<12} order-averaged {contrib[k]:+.2f} ({contrib[k]/(vt-vy):.0%})")
    print(f"  one fixed order (vol, corr, pos): vol {sv['vol']:+.2f}, corr {sv['corr']:+.2f}, pos {sv['pos']:+.2f}")
    print(f"  reverse order (pos, corr, vol):   vol {sp['vol']:+.2f}, corr {sp['corr']:+.2f}, pos {sp['pos']:+.2f}")

    cv = component_var(W_T, V_T, C_T)
    print(f"\nWHERE is today's VaR? component VaR, $m (sum = {cv.sum():.2f})")
    for n, w, c in zip(NAMES, W_T, cv):
        print(f"  {n:<10} notional {w:6.1f} ({w / W_T.sum():4.0%} of notional)  component VaR {c:5.2f} ({c / cv.sum():4.0%} of VaR)")

    wp, sold_p = prorata_cut()
    wt, sold_t = targeted_cut()
    print(f"\nFIXES to get back to the limit")
    print(f"  pro-rata cut:  sell {sold_p.sum():5.1f}  -> VaR {var99(wp, V_T, C_T):.2f}   by position {np.round(sold_p, 1)}")
    print(f"  targeted cut:  sell {sold_t.sum():5.1f}  -> VaR {var99(wt, V_T, C_T):.2f}   by position {np.round(sold_t, 1)}")
    print(f"  targeted sells {1 - sold_t.sum() / sold_p.sum():.0%} less notional than pro-rata")

    # does the new number describe the new regime? simulate days from today's world
    n = 1_000_000
    L = np.linalg.cholesky(cov(V_T, C_T))
    pnl = (rng.standard_normal((n, 5)) @ L.T) @ W_T
    stale = var99(W_T, V_Y, C_Y)        # today's positions, yesterday's volatilities and correlations
    print(f"\nCHECK against {n:,} simulated days from today's regime (today's positions)")
    print(f"  VaR with yesterday's volatility and correlation: {stale:.2f} -> loss exceeds it on {(pnl < -stale).mean():.2%} of days (target 1%)")
    print(f"  VaR with today's volatility and correlation:     {vt:.2f} -> loss exceeds it on {(pnl < -vt).mean():.2%} of days")
    plot(vy, vt, contrib, wp, wt, sold_p, sold_t)

def plot(vy, vt, contrib, wp, wt, sold_p, sold_t):
    BG, INK, MUTED = "#0B1220", "#F4F6FB", "#A9B6CF"
    BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle("A desk breaches its VaR limit: why, and the cheapest fix (simulated, synthetic data)",
                 fontsize=15, fontweight="bold", y=1.0)

    labs = ["Yesterday", "Today", "Pro-rata\ncut", "Targeted\ncut"]
    vals = [vy, vt, var99(wp, V_T, C_T), var99(wt, V_T, C_T)]
    cols = [BLUE, ORANGE, GREEN, GREEN]
    b = ax[0].bar(labs, vals, color=cols, width=.62)
    ax[0].axhline(LIMIT, color=INK, ls="--", lw=1.5); ax[0].text(-0.42, LIMIT + .06, f"limit {LIMIT:.1f}", color=INK, ha="left")
    for r, v in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, v + .06, f"{v:.1f}", ha="center", color=INK)
    ax[0].set_ylim(0, max(vals) * 1.2); ax[0].set_ylabel("1-day 99% VaR ($m)")
    ax[0].set_title("The breach", color=INK, loc="left")

    steps = [("vol", "Volatility"), ("corr", "Correlation"), ("pos", "Positions")]
    base = vy
    ax[1].bar(0, vy, color=BLUE, width=.62); ax[1].text(0, vy + .06, f"{vy:.1f}", ha="center", color=INK)
    for i, (k, lab) in enumerate(steps, 1):
        ax[1].bar(i, contrib[k], bottom=base, color=ORANGE, width=.62)
        ax[1].text(i, base + contrib[k] + .06, f"+{contrib[k]:.1f}", ha="center", color=INK)
        base += contrib[k]
    ax[1].bar(4, vt, color=ORANGE, width=.62); ax[1].text(4, vt + .06, f"{vt:.1f}", ha="center", color=INK)
    ax[1].axhline(LIMIT, color=INK, ls="--", lw=1.5)
    ax[1].set_xticks(range(5)); ax[1].set_xticklabels(["Yesterday", "Volatility", "Correlation", "Positions", "Today"], fontsize=10)
    ax[1].set_ylim(0, vt * 1.2); ax[1].set_ylabel("VaR ($m)")
    ax[1].set_title("Why VaR rose (order-averaged)", color=INK, loc="left")

    x = np.arange(5); w = .38
    ax[2].bar(x - w / 2, sold_p, w, color=BLUE, label=f"Pro-rata: sell {sold_p.sum():.1f}")
    ax[2].bar(x + w / 2, sold_t, w, color=GREEN, label=f"Targeted: sell {sold_t.sum():.1f}")
    ax[2].set_xticks(x); ax[2].set_xticklabels(NAMES, fontsize=10)
    ax[2].set_ylabel("Notional sold ($m)")
    ax[2].set_title("Two ways back under the limit", color=INK, loc="left")
    ax[2].set_ylim(0, 38); ax[2].legend(frameon=False, loc="upper right")

    for a in ax:
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(color=MUTED, alpha=.15, axis="y")
    fig.text(0.01, -0.02, "Parametric (delta-normal) VaR on five illustrative positions, $ millions. Expected returns and trading costs ignored. "
             "Education only.", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("var_limit_breach.png", dpi=160, bbox_inches="tight", facecolor=BG)

if __name__ == "__main__":
    main()
