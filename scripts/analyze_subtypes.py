from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

OUTPUT = Path("results/statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    "data/processed/analysis/sentences.csv"
)

df["rank_centered"] = df.proficiency_rank - 2.5

chinese = df[
    df.population.isin(["CHN", "TWN"])
].copy()

learners = df[
    (df.population != "ENS")
    & df.proficiency_rank.notna()
].copy()

outcomes = [
    "aboutness",
    "entity_domain",
]

def fit(formula, data):
    return smf.glm(
        formula=formula,
        data=data,
        family=sm.families.Binomial(),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": data.writer_id},
    )

# 1. Descriptive subtype frequencies.
print("=== CHINESE SUBTYPES BY PROFICIENCY ===")

summary = chinese.groupby("proficiency").agg(
    writers=("writer_id", "nunique"),
    sentences=("sentence_id", "count"),
    aboutness=("aboutness", "sum"),
    entity_domain=("entity_domain", "sum"),
)

for subtype in outcomes:
    summary[f"{subtype}_rate"] = (
        summary[subtype] / summary.sentences
    )

print(summary.round(5).to_string())

summary.to_csv(
    OUTPUT / "chinese_subtype_rates.csv"
)

print("\n=== SUBTYPES BY POPULATION ===")

summary = df.groupby("population").agg(
    writers=("writer_id", "nunique"),
    sentences=("sentence_id", "count"),
    aboutness=("aboutness", "sum"),
    entity_domain=("entity_domain", "sum"),
)

for subtype in outcomes:
    summary[f"{subtype}_rate"] = (
        summary[subtype] / summary.sentences
    )

print(summary.round(5).to_string())

summary.to_csv(
    OUTPUT / "population_subtype_rates.csv"
)

# 2. Proficiency trend for each subtype.
rows = []

for group, data in [
    ("Chinese", chinese),
    ("All learners", learners),
]:

    for outcome in outcomes:

        formula = (
            f"{outcome} ~ rank_centered "
            "+ C(population) + C(prompt)"
        )

        model = fit(formula, data)
        ci = model.conf_int().loc["rank_centered"]

        rows.append({
            "group": group,
            "subtype": outcome,
            "positives": data[outcome].sum(),
            "odds_ratio": np.exp(
                model.params["rank_centered"]
            ),
            "ci_lower": np.exp(ci.iloc[0]),
            "ci_upper": np.exp(ci.iloc[1]),
            "p_value": model.pvalues["rank_centered"],
        })

trends = pd.DataFrame(rows)

trends["p_fdr"] = multipletests(
    trends.p_value,
    method="fdr_bh",
)[1]

print("\n=== SUBTYPE PROFICIENCY TRENDS ===")
print(trends.round(4).to_string(index=False))

trends.to_csv(
    OUTPUT / "subtype_proficiency_trends.csv",
    index=False,
)

# 3. Directly test whether subtype slopes differ.
print("\n=== SUBTYPE BY PROFICIENCY INTERACTION ===")

for group, data in [
    ("Chinese", chinese),
    ("All learners", learners),
]:

    stacked = data.melt(
        id_vars=[
            "writer_id",
            "population",
            "prompt",
            "rank_centered",
        ],
        value_vars=outcomes,
        var_name="subtype",
        value_name="present",
    )

    model = fit(
        "present ~ rank_centered * C(subtype) "
        "+ C(population) * C(subtype) "
        "+ C(prompt) * C(subtype)",
        stacked,
    )

    print(f"\n{group}")
    print(model.wald_test_terms(scalar=True))

# 4. Population differences for each subtype.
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

    mask = table.index.str.startswith("C(population")

    table.loc[mask, "p_fdr"] = multipletests(
        table.loc[mask, "p_value"],
        method="fdr_bh",
    )[1]

    print(f"\n=== POPULATION EFFECTS: {outcome} ===")
    print(table.round(4).to_string())

    table.to_csv(
        OUTPUT / f"population_{outcome}.csv"
    )

print("\nSaved subtype analysis.")
