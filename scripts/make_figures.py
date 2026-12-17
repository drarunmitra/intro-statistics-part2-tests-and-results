"""Teaching figures for the deck. Simulated or toy data, seeded. Run: python scripts/make_figures.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "images"
rng = np.random.default_rng(2026)

# Toy data: length of hospital stay (days), n = 10, one long stay
los = np.array([2, 3, 4, 4, 4, 5, 5, 6, 7, 30])
los_no = los[:-1]
for name, x in (("with outlier", los), ("without outlier", los_no)):
    q1, q3 = np.percentile(x, [25, 75])
    print(f"{name}: n={len(x)} mean={x.mean():.2f} median={np.median(x):.1f} "
          f"range={x.max()-x.min()} sd={x.std(ddof=1):.2f} q1={q1:.2f} q3={q3:.2f}")

plt.rcParams.update({"font.size": 14})
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 2]})
ax[0].hist(los, bins=range(0, 34, 2), color="#4a7ebb", edgecolor="white")
ax[0].axvline(los.mean(), color="#b03030", lw=2, label=f"mean = {los.mean():.1f}")
ax[0].axvline(np.median(los), color="#2a7a2a", lw=2, ls="--", label=f"median = {np.median(los):.1f}")
ax[0].set(xlabel="Length of stay (days)", ylabel="Patients", title="Histogram")
ax[0].legend(frameon=False)
ax[1].boxplot(los, vert=False, widths=0.5, flierprops={"marker": "o", "markerfacecolor": "#b03030"})
ax[1].set(xlabel="Length of stay (days)", yticks=[], title="Box plot")
fig.tight_layout()
fig.savefig(out / "los_example.png", dpi=110)
plt.close(fig)

# Sampling distribution of the mean from a skewed population
pop = rng.exponential(scale=5, size=200_000)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True)
ax[0].hist(pop, bins=60, color="#999999", density=True)
ax[0].set_title("Population (skewed)")
for a, n in zip(ax[1:], (5, 30, 200)):
    means = rng.choice(pop, size=(5000, n)).mean(axis=1)
    a.hist(means, bins=50, color="#4a7ebb", density=True)
    a.set_title(f"Means of n = {n}\nSE = {means.std():.2f}")
for a in ax:
    a.set_yticks([]); a.set_xlabel("Value"); a.set_xlim(0, 25)
fig.tight_layout()
fig.savefig(out / "sampling_distribution.png", dpi=110)
plt.close(fig)
print("saved")

# Forest plot: RECOVERY dexamethasone trial, 28-day mortality, rate ratios and 95% CI
# Values from the published abstract: Horby et al., N Engl J Med 2021, doi:10.1056/NEJMoa2021436
rows = [
    ("All patients (age-adjusted)", 0.83, 0.75, 0.93),
    ("On invasive ventilation", 0.64, 0.51, 0.81),
    ("On oxygen only", 0.82, 0.72, 0.94),
    ("No respiratory support", 1.19, 0.92, 1.55),
]
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, (lab, rr, lo, hi) in enumerate(rows[::-1]):
    ax.plot([lo, hi], [i, i], color="#333333", lw=2.5)
    ax.plot(rr, i, "s", color="#b03030", ms=11)
    ax.text(2.35, i, f"{rr:.2f} ({lo:.2f} to {hi:.2f})", va="center")
ax.axvline(1, color="black", lw=1.5)
ax.set_xscale("log")
ax.set_xticks([0.5, 0.75, 1, 1.5, 2]); ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2"])
ax.set_xlim(0.45, 2.1); ax.minorticks_off()
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.set_xlabel("Rate ratio (95% CI)   <  1: fewer deaths with dexamethasone    |    > 1: more deaths")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.subplots_adjust(right=0.78)
fig.savefig(out / "forest_recovery.png", dpi=110)
plt.close(fig)

# Schematic: CI versus the null and a minimum clinically important difference (hypothetical)
cases = [
    ("A. Significant and clinically important", -9, -13, -5),
    ("B. Significant but clinically trivial", -1.5, -2.2, -0.8),
    ("C. Not significant, too imprecise to say", -6, -15, 3),
    ("D. Not significant, precisely small", -0.4, -1.3, 0.5),
]
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, (lab, est, lo, hi) in enumerate(cases[::-1]):
    ax.plot([lo, hi], [i, i], color="#333333", lw=2.5)
    ax.plot(est, i, "s", color="#b03030", ms=11)
ax.axvline(0, color="black", lw=1.5)
ax.axvline(-5, color="#2a7a2a", lw=1.5, ls="--")
ax.text(-5.3, 3.55, "smallest difference that matters", color="#2a7a2a", ha="right", fontsize=12)
ax.text(0.3, 3.55, "no effect", ha="left", fontsize=12)
ax.set_yticks(range(len(cases))); ax.set_yticklabels([c[0] for c in cases[::-1]])
ax.set_ylim(-0.6, 3.9); ax.set_xlim(-16, 5)
ax.set_xlabel("Difference in outcome (hypothetical, units arbitrary)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(out / "ci_scenarios.png", dpi=110)
plt.close(fig)
print("forest + scenarios saved")
