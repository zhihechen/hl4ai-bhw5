from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import spearmanr, chi2

OUTPUT = Path("results/statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)

sentences = pd.read_csv(
    "data/processed/analysis/sentences.csv"
)

writers = pd.read_csv(
    "data/processed/analysis/writers.csv"
)

# Primary research population.
df = sentences[
    sentences.population.isin(["CHN", "TWN"])
].copy()

w = writers[
    writers.population.isin(["CHN", "TWN"])
].copy()

df["rank_centered"] = df.proficiency_rank - 2.5
df["rank_squared"] = df.rank_centered ** 2

print("=== PRIMARY DATASET ===")
print("Writers:", df.writer_id.nunique())
print("Sentences:", len(df))
print("Topic sentences:", df.topic_conservative.sum())

# Writer-level nonparametric correlation.
print("\n=== SPEARMAN CORRELATION ===")

rho, p = spearmanr(
    w.proficiency_rank,
    w.topic_conservative_rate
)

print("Spearman rho:", rho)
print("p-value:", p)

formulas = {
    "M1_linear": (
        "topic_conservative ~ rank_centered "
        "+ C(population) + C(prompt)"
    ),

    "M2_categorical": (
        "topic_conservative ~ "
        "C(proficiency, Treatment(reference='A2_0')) "
        "+ C(population) + C(prompt)"
    ),

    "M3_quadratic": (
        "topic_conservative ~ rank_centered "
        "+ rank_squared "
        "+ C(population) + C(prompt)"
    ),

    "M4_interaction": (
        "topic_conservative ~ "
        "rank_centered * C(population) "
        "+ C(prompt)"
    ),
}

models = {}
results = []

for name, formula in formulas.items():

    print("\n" + "=" * 70)
    print(name)
    print(formula)

    model = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial(),
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": df.writer_id},
    )

    models[name] = model

    print(model.summary())

    ci = model.conf_int()

    table = pd.DataFrame({
        "coefficient": model.params,
        "odds_ratio": np.exp(model.params),
        "ci_lower": np.exp(ci[0]),
        "ci_upper": np.exp(ci[1]),
        "p_value": model.pvalues,
    })

    print("\n=== ODDS RATIOS ===")
    print(table.round(4).to_string())

    table.to_csv(OUTPUT / f"{name}.csv")

    results.append({
        "model": name,
        "aic": model.aic,
        "log_likelihood": model.llf,
        "n_parameters": len(model.params),
    })

    if name == "M2_categorical":
        print("\n=== JOINT WALD TESTS ===")
        print(model.wald_test_terms(scalar=True))

print("\n=== MODEL COMPARISON ===")

summary = pd.DataFrame(results)
print(summary.round(4).to_string(index=False))

summary.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

# Standardized predictions:
# equal weighting of CHN/TWN and both prompts.
prediction_rows = []

model = models["M2_categorical"]

for level, rank in [
    ("A2_0", 1),
    ("B1_1", 2),
    ("B1_2", 3),
    ("B2_0", 4),
]:

    grid = pd.DataFrame([
        {
            "proficiency": level,
            "proficiency_rank": rank,
            "population": pop,
            "prompt": prompt,
        }
        for pop in ["CHN", "TWN"]
        for prompt in df.prompt.unique()
    ])

    predicted = model.predict(grid)

    prediction_rows.append({
        "proficiency": level,
        "adjusted_probability": predicted.mean(),
    })

adjusted = pd.DataFrame(prediction_rows)

print("\n=== ADJUSTED PROBABILITIES ===")
print(adjusted.round(6).to_string(index=False))

adjusted.to_csv(
    OUTPUT / "adjusted_proficiency_rates.csv",
    index=False
)

# Original word-normalized measure as robustness check.
print("\n=== WORD-NORMALIZED ROBUSTNESS ===")

rho_word, p_word = spearmanr(
    w.proficiency_rank,
    w.topic_sentences_per_1000_words
)

print("Spearman rho:", rho_word)
print("p-value:", p_word)

# Uncertainty sensitivity.
print("\n=== LIBERAL ANNOTATION SENSITIVITY ===")

print(
    "Additional positive sentences:",
    (df.topic_liberal - df.topic_conservative).sum()
)

print("\nSaved statistical results to:", OUTPUT)
