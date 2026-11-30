from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path("data/processed/analysis")
STATS = Path("results/statistics")
OUT = Path("results/figures")

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

levels = ["A2_0", "B1_1", "B1_2", "B2_0"]
level_names = ["A2", "B1.1", "B1.2", "B2"]

blue = "#35618D"
orange = "#D08045"
gray = "#A6A6A6"

rng = np.random.default_rng(42)

writers = pd.read_csv(DATA / "writers.csv")
sentences = pd.read_csv(DATA / "sentences.csv")

chinese = writers[
    writers.population.isin(["CHN", "TWN"])
].copy()


def save(fig, name):
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight",
        )
    plt.close(fig)


def bootstrap_rate(data, n_boot=5000):
    # Resample writers, preserving their paired essays.
    counts = data[
        ["topic_conservative", "n_sentences"]
    ].to_numpy()

    idx = rng.integers(
        0, len(counts),
        size=(n_boot, len(counts)),
    )

    samples = counts[idx].sum(axis=1)
    rates = 100 * samples[:, 0] / samples[:, 1]

    point = (
        100 * counts[:, 0].sum()
        / counts[:, 1].sum()
    )

    lower, upper = np.quantile(
        rates, [0.025, 0.975]
    )

    return point, lower, upper


# ==========================================
# Figure 1: Primary proficiency relationship
# ==========================================

fig, ax = plt.subplots(figsize=(6, 4))

rows = []

for level in levels:
    subset = chinese[
        chinese.proficiency == level
    ]

    point, lower, upper = bootstrap_rate(subset)

    rows.append({
        "proficiency": level,
        "writers": len(subset),
        "rate": point,
        "lower": lower,
        "upper": upper,
    })

rates = pd.DataFrame(rows)

ax.errorbar(
    range(4),
    rates.rate,
    yerr=[
        rates.rate - rates.lower,
        rates.upper - rates.rate,
    ],
    fmt="o-",
    color=blue,
    linewidth=1.8,
    capsize=4,
    label="CHN + TWN",
)

ax.set_xticks(
    range(4),
    [
        f"{level}\n(n={n})"
        for level, n in zip(
            level_names, rates.writers
        )
    ],
)

ax.set_xlabel("English proficiency")
ax.set_ylabel("Sentences with topic frames (%)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "fig1_proficiency")

rates.to_csv(
    OUT / "fig1_bootstrap_rates.csv",
    index=False,
)


# ==========================================
# Figure 2: Population differences
# ==========================================

rows = []

for pop, group in writers.groupby("population"):

    point, lower, upper = bootstrap_rate(group)

    rows.append({
        "population": pop,
        "rate": point,
        "lower": lower,
        "upper": upper,
    })

rates = pd.DataFrame(rows).sort_values("rate")

fig, ax = plt.subplots(figsize=(6, 5))

colors = [
    blue if p in ["CHN", "TWN"]
    else orange if p == "ENS"
    else gray
    for p in rates.population
]

ax.barh(
    rates.population,
    rates.rate,
    color=colors,
    xerr=[
        rates.rate - rates.lower,
        rates.upper - rates.rate,
    ],
    capsize=3,
)

native_rate = rates.loc[
    rates.population == "ENS", "rate"
].iloc[0]

ax.axvline(
    native_rate,
    color=orange,
    linestyle="--",
    linewidth=1,
    label="Native English reference",
)

ax.set_xlabel("Sentences with topic frames (%)")
ax.legend(frameon=False)
ax.grid(axis="x", alpha=0.2)

save(fig, "fig2_population")

rates.to_csv(
    OUT / "fig2_bootstrap_rates.csv",
    index=False,
)


# ==========================================
# Figure 3: Subtype frequencies
# ==========================================

rates = pd.read_csv(
    STATS / "chinese_subtype_rates.csv"
).set_index("proficiency").reindex(levels)

fig, ax = plt.subplots(figsize=(6, 4))

for col, label, color, marker in [
    ("aboutness_rate", "Aboutness", blue, "o"),
    ("entity_domain_rate", "Entity domain", orange, "s"),
]:

    ax.plot(
        range(4),
        100 * rates[col],
        marker=marker,
        color=color,
        linewidth=1.8,
        label=label,
    )

ax.set_xticks(range(4), level_names)
ax.set_xlabel("English proficiency")
ax.set_ylabel("Sentences containing subtype (%)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save(fig, "fig3_subtypes")


# ==========================================
# Figure 4: Construction-specific frequencies
# ==========================================

rates = pd.read_csv(
    STATS / "construction_proficiency_rates.csv"
).set_index("proficiency").reindex(levels)

fig, ax = plt.subplots(figsize=(6, 4))

for col, label, marker in [
    ("marker_for", "for", "o"),
    ("marker_to", "to", "s"),
    ("marker_as_for", "as for", "^"),
    ("marker_about", "about", "D"),
    ("marker_in", "in", "v"),
]:

    ax.plot(
        range(4),
        rates[col],
        marker=marker,
        linewidth=1.6,
        label=label,
    )

ax.set_xticks(range(4), level_names)
ax.set_xlabel("English proficiency")
ax.set_ylabel("Occurrences per 1,000 sentences")
ax.set_ylim(bottom=0)
ax.legend(frameon=False, ncol=2)
ax.grid(axis="y", alpha=0.2)

save(fig, "fig4_constructions")


print("=== GENERATED FIGURES ===")

for path in sorted(OUT.iterdir()):
    print(path)

