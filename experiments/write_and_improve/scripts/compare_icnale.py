from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("results/statistics")
FIG = Path("results/figures")

icnale = pd.read_csv(
    "../../data/processed/analysis/sentences.csv"
)

wi = pd.read_csv(
    "data/processed/analysis_sentences.csv"
)

icnale = icnale[
    icnale.population.isin(["CHN", "TWN"])
].copy()

wi = wi[wi.population == "Chinese"].copy()

icnale["cefr"] = icnale.proficiency.map({
    "A2_0": "A2",
    "B1_1": "B1",
    "B1_2": "B1",
    "B2_0": "B2"
})

icnale["topic"] = icnale.topic_conservative

def summarize(data):
    t = data.groupby("cefr").agg(
        writers=("writer_id", "nunique"),
        sentences=("sentence_id", "size"),
        topics=("topic", "sum"),
        aboutness=("aboutness", "sum"),
        entity_domain=("entity_domain", "sum")
    )

    for col in ["topics", "aboutness", "entity_domain"]:
        t[col+"_pct"] = 100*t[col]/t.sentences

    return t

a = summarize(icnale)
b = summarize(wi)

comparison = pd.concat(
    [a, b],
    keys=["ICNALE", "Write & Improve"],
    names=["corpus", "cefr"]
)

comparison.to_csv(
    OUT / "cross_corpus_comparison.csv"
)

print("\n=== CROSS-CORPUS COMPARISON ===")
print(comparison.round(4).to_string())

bands = ["A2", "B1", "B2", "C1"]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

for ax, col, title in [
    (axes[0], "topics_pct", "All topic frames"),
    (axes[1], "aboutness_pct", "Aboutness"),
    (axes[2], "entity_domain_pct", "Entity domain")
]:

    ax.plot(
        bands, a.reindex(bands)[col],
        "o-", label="ICNALE CHN/TWN"
    )

    ax.plot(
        bands, b.reindex(bands)[col],
        "s-", label="W&I Chinese L1"
    )

    ax.set_title(title)
    ax.set_xlabel("Proficiency band")
    ax.set_ylabel("Sentences (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()

for ext in ["pdf", "png"]:
    fig.savefig(
        FIG / f"wi_fig6_cross_corpus.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

