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

# Native English writers are excluded from
# proficiency-based models.
learners = df[
    (df.population != "ENS")
    & (df.proficiency_rank.notna())
].copy()

learners["rank_centered"] = (
    learners.proficiency_rank - 2.5
)

learners["chinese"] = learners.population.isin(
    ["CHN", "TWN"]
).astype(int)

def fit(formula, data):
    return smf.glm(
        formula=formula,
        data=data,
        family=sm.families.Binomial(),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": data.writer_id},
    )

def odds_table(model):
    ci = model.conf_int()

    return pd.DataFrame({
        "odds_ratio": np.exp(model.params),
        "ci_lower": np.exp(ci[0]),
        "ci_upper": np.exp(ci[1]),
        "p_value": model.pvalues,
    })

print("=== ALL LEARNERS ===")
print("Writers:", learners.writer_id.nunique())
print("Sentences:", len(learners))

# E1: General proficiency association,
# controlling for population.
model = fit(
    "topic_conservative ~ rank_centered "
    "+ C(population) + C(prompt)",
    learners,
)

print("\n=== GENERAL PROFICIENCY TREND ===")
print(odds_table(model).round(4).to_string())

# E2: Does the proficiency trend vary
# between learner populations?
model = fit(
    "topic_conservative ~ "
    "rank_centered * C(population) + C(prompt)",
    learners,
)

print("\n=== POPULATION INTERACTION ===")
print(model.wald_test_terms(scalar=True))

# E3: Does the Chinese-group proficiency
# slope differ from other learners?
model = fit(
    "topic_conservative ~ rank_centered "
    "+ C(population) + C(prompt) "
    "+ rank_centered:chinese",
    learners,
)

print("\n=== CHINESE-SPECIFIC TREND ===")
print(odds_table(model).round(4).to_string())

# E4: Separate proficiency trend for
# each learner population.
rows = []

for pop, subset in learners.groupby("population"):

    model = fit(
        "topic_conservative ~ rank_centered "
        "+ C(prompt)",
        subset,
    )

    ci = model.conf_int().loc["rank_centered"]

    rows.append({
        "population": pop,
        "writers": subset.writer_id.nunique(),
        "sentences": len(subset),
        "topics": subset.topic_conservative.sum(),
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

print("\n=== POPULATION-SPECIFIC TRENDS ===")
print(trends.round(4).to_string(index=False))

trends.to_csv(
    OUTPUT / "population_trends.csv",
    index=False,
)

# E5: Population differences relative to
# native English writers.
# No proficiency rank is assigned to ENS.
model = fit(
    "topic_conservative ~ "
    "C(population, Treatment(reference='ENS')) "
    "+ C(prompt)",
    df,
)

table = odds_table(model)

mask = table.index.str.startswith(
    "C(population"
)

table.loc[mask, "p_fdr"] = multipletests(
    table.loc[mask, "p_value"],
    method="fdr_bh",
)[1]

print("\n=== POPULATIONS VS NATIVE ENGLISH ===")
print(table.round(4).to_string())

table.to_csv(
    OUTPUT / "population_vs_native.csv"
)

# Observed proficiency rates for plotting.
rates = learners.groupby(
    ["population", "proficiency"]
).agg(
    writers=("writer_id", "nunique"),
    sentences=("sentence_id", "count"),
    topics=("topic_conservative", "sum"),
).reset_index()

rates["rate"] = rates.topics / rates.sentences

print("\n=== OBSERVED POPULATION RATES ===")
print(rates.round(5).to_string(index=False))

rates.to_csv(
    OUTPUT / "population_proficiency_rates.csv",
    index=False,
)

print("\nSaved population analysis.")
