from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

OUTPUT = Path("results/statistics")

sentences = pd.read_csv(
    "data/processed/analysis/sentences.csv"
)

phrases = pd.read_csv(
    "data/processed/analysis/lexical_phrases.csv"
)

# Define construction-specific outcomes.
markers = ["for", "to", "as for", "about", "in"]

outcomes = []

for marker in markers:

    col = "marker_" + marker.replace(" ", "_")

    ids = set(
        phrases.loc[
            phrases.marker == marker,
            "sentence_id"
        ]
    )

    sentences[col] = (
        sentences.sentence_id.isin(ids)
    ).astype(int)

    outcomes.append(col)

# Sensitivity analysis:
# exclude potentially stance-related expressions.
stance_pattern = (
    r"^(?:as for|for|to)\s+"
    r"(?:me|myself|us|ourselves|me personally)$"
)

stance = phrases.phrase.str.match(
    stance_pattern,
    na=False
)

filtered = phrases[~stance]

sentences["topic_without_stance"] = (
    sentences.sentence_id.isin(
        filtered.sentence_id
    )
).astype(int)

# Separate for-constructions from all others.
sentences["topic_without_for"] = (
    sentences.sentence_id.isin(
        phrases.loc[
            phrases.marker != "for",
            "sentence_id"
        ]
    )
).astype(int)

sentences["rank_centered"] = (
    sentences.proficiency_rank - 2.5
)

chinese = sentences[
    sentences.population.isin(["CHN", "TWN"])
].copy()

learners = sentences[
    (sentences.population != "ENS")
    & sentences.proficiency_rank.notna()
].copy()

print("=== POTENTIAL STANCE EXPRESSIONS ===")
print(
    phrases.loc[stance]
    .groupby(["population", "phrase"])
    .size()
    .to_string()
)

def fit(formula, data):
    return smf.glm(
        formula=formula,
        data=data,
        family=sm.families.Binomial()
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": data.writer_id}
    )

# 1. Sentence-normalized construction frequencies.
print("\n=== CHINESE CONSTRUCTIONS BY PROFICIENCY ===")

columns = [
    "topic_conservative",
    *outcomes,
    "topic_without_stance",
    "topic_without_for",
]

rates = chinese.groupby(
    "proficiency"
)[columns].mean() * 1000

print(rates.round(3).to_string())

rates.to_csv(
    OUTPUT / "construction_proficiency_rates.csv"
)

# 2. Construction-specific proficiency associations.
rows = []

for outcome in columns:

    model = fit(
        f"{outcome} ~ rank_centered "
        "+ C(population) + C(prompt)",
        chinese,
    )

    ci = model.conf_int().loc["rank_centered"]

    rows.append({
        "outcome": outcome,
        "positives": chinese[outcome].sum(),
        "odds_ratio": np.exp(
            model.params["rank_centered"]
        ),
        "ci_lower": np.exp(ci.iloc[0]),
        "ci_upper": np.exp(ci.iloc[1]),
        "p_value": model.pvalues["rank_centered"],
    })

results = pd.DataFrame(rows)

# Correct the five exploratory marker tests.
mask = results.outcome.isin(outcomes)

results.loc[mask, "p_fdr"] = multipletests(
    results.loc[mask, "p_value"],
    method="fdr_bh"
)[1]

print("\n=== CONSTRUCTION PROFICIENCY TRENDS ===")
print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT / "construction_proficiency_trends.csv",
    index=False
)

# 3. Compare populations at matched proficiency.
print("\n=== CONSTRUCTION POPULATION EFFECTS ===")

for outcome in outcomes:

    model = fit(
        f"{outcome} ~ rank_centered "
        "+ C(population) + C(prompt)",
        learners,
    )

    ci = model.conf_int()

    table = pd.DataFrame({
        "odds_ratio": np.exp(model.params),
        "ci_lower": np.exp(ci[0]),
        "ci_upper": np.exp(ci[1]),
        "p_value": model.pvalues,
    })

    mask = table.index.str.startswith(
        "C(population"
    )

    table.loc[mask, "p_fdr"] = multipletests(
        table.loc[mask, "p_value"],
        method="fdr_bh"
    )[1]

    print(f"\n{outcome}")
    print(table.round(4).to_string())

    table.to_csv(
        OUTPUT / f"population_{outcome}.csv"
    )

print("\nSaved construction analysis.")
