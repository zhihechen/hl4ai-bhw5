from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

DATA = Path("data/processed")
RESULTS = Path("results")
OUT = RESULTS / "statistics"
FIG = RESULTS / "figures"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

LEVELS = [
    "A1", "A1+", "A2", "A2+",
    "B1", "B1+", "B2", "B2+",
    "C1", "C1+", "C2"
]

BANDS = ["A1", "A2", "B1", "B2", "C1", "C2"]

# ========================================
# 1. Load and verify annotations
# ========================================

s = pd.read_json(
    DATA / "sentences.jsonl", lines=True
)

c = pd.read_json(
    DATA / "phrase_initial.jsonl", lines=True
)

p = pd.read_json(
    RESULTS / "corpus_initial_32b_v5.jsonl",
    lines=True
)

p = p[p.valid == True].drop_duplicates(
    "candidate_id", keep="last"
).copy()

assert s.sentence_id.is_unique
assert c.candidate_id.is_unique
assert set(c.candidate_id) == set(p.candidate_id)
assert p.sentence_id.isin(s.sentence_id).all()
assert p.position.eq("SENTENCE_INITIAL").all()

p["aboutness"] = p.label.eq("ABOUTNESS").astype(int)
p["entity_domain"] = p.label.eq("ENTITY_DOMAIN").astype(int)
p["uncertain"] = p.label.eq("UNCERTAIN").astype(int)

p["topic"] = p.label.isin([
    "ABOUTNESS", "ENTITY_DOMAIN"
]).astype(int)

p["topic_liberal"] = p.label.isin([
    "ABOUTNESS", "ENTITY_DOMAIN", "UNCERTAIN"
]).astype(int)

features = [
    "topic", "topic_liberal",
    "aboutness", "entity_domain", "uncertain"
]

s = s.merge(
    p.groupby("sentence_id")[features].max().reset_index(),
    on="sentence_id",
    how="left",
    validate="one_to_one"
)

s[features] = s[features].fillna(0).astype(int)

s["has_initial_candidate"] = (
    s.sentence_id.isin(c.sentence_id)
).astype(int)

s["n_sentences"] = 1
s["cefr"] = s.proficiency.str.replace("+", "", regex=False)

s["rank"] = s.cefr.map(
    {x: i+1 for i, x in enumerate(BANDS)}
)

s["fine_rank"] = s.proficiency.map(
    {x: i+1 for i, x in enumerate(LEVELS)}
)

s["rank_c"] = s["rank"] - 3.5
s["fine_rank_c"] = s["fine_rank"] - 6

assert s["rank"].notna().all()

s["chinese"] = s.population.eq("Chinese").astype(int)

# ========================================
# 2. Lexical constructions
# ========================================

positive = p[p.topic == 1].copy()

positive["phrase_norm"] = (
    positive.candidate_phrase
    .str.lower().str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip(" ,.;:")
)

positive = positive.drop_duplicates([
    "sentence_id", "phrase_norm", "label"
])

markers = [
    "with regard to", "with respect to",
    "in regard to", "in relation to",
    "in connection with", "in terms of",
    "as regards", "as for", "as to",
    "regarding", "concerning",
    "about", "for", "to", "in", "on",
    "among", "from", "with"
]

def get_marker(text):
    for m in sorted(markers, key=len, reverse=True):
        if re.match(r"^" + re.escape(m) + r"\b", text):
            return m
    return "other"

positive["marker"] = positive.phrase_norm.map(get_marker)

for marker in ["for", "to", "as for", "in", "about"]:
    col = "marker_" + marker.replace(" ", "_")
    ids = positive.loc[
        positive.marker == marker, "sentence_id"
    ]
    s[col] = s.sentence_id.isin(ids).astype(int)

s["topic_without_for"] = s.sentence_id.isin(
    positive.loc[
        positive.marker != "for", "sentence_id"
    ]
).astype(int)

stance = positive.phrase_norm.str.fullmatch(
    r"(?:as for|for|to)\s+"
    r"(?:me|myself|us|ourselves|me personally)"
)

s["topic_without_stance"] = s.sentence_id.isin(
    positive.loc[~stance, "sentence_id"]
).astype(int)

marker_cols = [
    "marker_for", "marker_to", "marker_as_for",
    "marker_in", "marker_about"
]

positive.marker.value_counts().to_csv(
    OUT / "lexical_marker_counts.csv"
)

# ========================================
# 3. Descriptive statistics
# ========================================

chinese = s[s.chinese == 1].copy()
other = s[s.chinese == 0].copy()

def summarize(data, keys):
    agg = {
        "writers": ("writer_id", "nunique"),
        "essays": ("essay_id", "nunique"),
        "sentences": ("sentence_id", "size"),
        "words": ("word_count", "sum"),
        "prompts": ("prompt", "nunique"),
        "candidates": ("has_initial_candidate", "sum"),
    }

    outcomes = features + marker_cols + [
        "topic_without_for", "topic_without_stance"
    ]

    for col in outcomes:
        agg[col] = (col, "sum")

    t = data.groupby(keys).agg(**agg)

    for col in outcomes:
        t[col + "_pct"] = 100 * t[col] / t.sentences

    t["topics_per_1000_words"] = (
        1000 * t.topic / t.words
    )

    return t

overall_rates = summarize(s, ["cefr"]).reindex(BANDS)
chinese_rates = summarize(chinese, ["cefr"]).reindex(BANDS)
other_rates = summarize(other, ["cefr"]).reindex(BANDS)

fine_rates = summarize(
    s, ["proficiency"]
).reindex(LEVELS)

chinese_fine = summarize(
    chinese, ["proficiency"]
).reindex(LEVELS)

population_rates = summarize(s, ["population"])

overall_rates.to_csv(OUT / "overall_cefr.csv")
chinese_rates.to_csv(OUT / "chinese_cefr.csv")
other_rates.to_csv(OUT / "other_cefr.csv")
fine_rates.to_csv(OUT / "overall_fine_cefr.csv")
chinese_fine.to_csv(OUT / "chinese_fine_cefr.csv")
population_rates.to_csv(OUT / "population_rates.csv")

summarize(
    s, ["population", "cefr"]
).to_csv(OUT / "population_cefr.csv")

summarize(
    s, ["prompt", "cefr"]
).to_csv(OUT / "prompt_cefr.csv")

print("\n=== DATASET SUMMARY ===")
print("Sentences:", len(s))
print("Essays:", s.essay_id.nunique())
print("Writers:", s.writer_id.nunique())
print("Positive sentences:", s.topic.sum())
print("Deduplicated positive phrases:", len(positive))
print("Chinese writers:", chinese.writer_id.nunique())
print("Chinese sentences:", len(chinese))
print("Chinese positive sentences:", chinese.topic.sum())

cols = [
    "writers", "essays", "sentences",
    "topic", "topic_pct",
    "aboutness_pct", "entity_domain_pct"
]

print("\n=== ALL LEARNERS ===")
print(overall_rates[cols].round(4).to_string())

print("\n=== CHINESE LEARNERS ===")
print(chinese_rates[cols].round(4).to_string())

print("\n=== OTHER LEARNERS ===")
print(other_rates[cols].round(4).to_string())

print("\n=== ALL L1 GROUPS ===")
print(population_rates[cols].round(4).to_string())

# Save locally; these contain corpus-derived data.
s.to_csv(DATA / "analysis_sentences.csv", index=False)

essays = summarize(
    s, [
        "essay_id", "writer_id", "population",
        "proficiency", "cefr", "prompt"
    ]
).reset_index()

essays.to_csv(DATA / "analysis_essays.csv", index=False)

# ========================================
# 4. Logistic regressions
# ========================================

rows = []

# Pool very small L1 groups only for regression.
# Keep original identities in descriptive tables.
l1_sizes = s.groupby("population").agg(
    writers=("writer_id", "nunique"),
    essays=("essay_id", "nunique")
)

small = l1_sizes.index[
    (l1_sizes.writers < 5) |
    (l1_sizes.essays < 10)
]

s["l1_model"] = s.population.where(
    ~s.population.isin(small), "Other_sparse"
)

chinese = s[s.chinese == 1].copy()
other = s[s.chinese == 0].copy()

def fit(name, data, formula, terms, outcome="topic"):
    d = data.copy()
    n_original = len(d)

    # Fixed-effect groups with no outcome variation
    # can cause complete separation.
    controls = [
        col for col in ["prompt", "l1_model"]
        if f"C({col})" in formula
    ]

    while controls and len(d):
        before = len(d)

        for col in controls:
            variation = d.groupby(col)[outcome].transform(
                "nunique"
            )
            d = d[variation > 1]

        if len(d) == before:
            break

    base = {
        "model": name,
        "formula": formula,
        "n_sentences": len(d),
        "n_excluded": n_original - len(d),
        "n_writers": d.writer_id.nunique(),
        "n_positive": int(d[outcome].sum()),
        "n_prompts": d.prompt.nunique(),
    }

    try:
        if d[outcome].nunique() < 2:
            raise ValueError("Insufficient outcome variation")

        if d.writer_id.nunique() < 10:
            raise ValueError("Too few writer clusters")

        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")

            model = smf.glm(
                formula,
                data=d,
                family=sm.families.Binomial()
            ).fit(
                cov_type="cluster",
                cov_kwds={"groups": d.writer_id},
                maxiter=100
            )

        ci = model.conf_int()

        unstable = (
            not model.converged
            or not np.isfinite(model.bse).all()
            or (model.params.abs() > 20).any()
            or (model.bse > 10).any()
            or np.linalg.matrix_rank(model.model.exog)
               < model.model.exog.shape[1]
            or any("separation" in str(w.message).lower()
                   for w in ws)
        )

        status = "CHECK" if unstable else "OK"

        for term in terms:
            if term not in model.params.index:
                continue

            rows.append({
                **base,
                "term": term,
                "OR": np.exp(model.params[term]),
                "lower": np.exp(ci.loc[term, 0]),
                "upper": np.exp(ci.loc[term, 1]),
                "p": model.pvalues[term],
                "status": status
            })

        return model

    except Exception as e:
        print(f"MODEL FAILED: {name}: {e}")

        rows.append({
            **base,
            "term": "ERROR",
            "status": str(e)
        })

        return None

# Main analyses: all available proficiency levels.
for name, d, l1 in [
    ("all", s, " + C(l1_model)"),
    ("chinese", chinese, ""),
    ("other", other, " + C(l1_model)")
]:

    fit(
        name + "_ordinal",
        d,
        "topic ~ rank_c" + l1,
        ["rank_c"]
    )

    fit(
        name + "_ordinal_prompt",
        d,
        "topic ~ rank_c + C(prompt)" + l1,
        ["rank_c"]
    )

    fit(
        name + "_quadratic_prompt",
        d,
        "topic ~ rank_c + I(rank_c ** 2) + C(prompt)" + l1,
        ["rank_c", "I(rank_c ** 2)"]
    )

    fit(
        name + "_fine_rank_prompt",
        d,
        "topic ~ fine_rank_c + C(prompt)" + l1,
        ["fine_rank_c"]
    )

    # Flexible categorical model over central levels.
    # A1 and C2 remain in full-range descriptive
    # and ordinal analyses.
    central = d[d.cefr.isin(["A2", "B1", "B2", "C1"])]

    fit(
        name + "_categorical",
        central,
        "topic ~ C(cefr, Treatment(reference='A2'))"
        " + C(prompt)" + l1,
        [
            f"C(cefr, Treatment(reference='A2'))[T.{b}]"
            for b in ["B1", "B2", "C1"]
        ]
    )

    # A2-B2 replication range.
    overlap = d[d.cefr.isin(["A2", "B1", "B2"])]

    fit(
        name + "_A2_B2",
        overlap,
        "topic ~ rank_c + C(prompt)" + l1,
        ["rank_c"]
    )

# Direct interaction test.
fit(
    "chinese_interaction",
    s,
    "topic ~ rank_c + rank_c:chinese"
    " + C(l1_model) + C(prompt)",
    ["rank_c", "rank_c:chinese"]
)

# L1 comparisons relative to Chinese.
l1_terms = [
    f"C(l1_model, Treatment(reference='Chinese'))[T.{x}]"
    for x in sorted(s.l1_model.unique())
    if x != "Chinese"
]

fit(
    "population_comparison",
    s,
    "topic ~ rank_c + C(prompt)"
    " + C(l1_model, Treatment(reference='Chinese'))",
    l1_terms
)

# ========================================
# 5. Subtypes, constructions and robustness
# ========================================

for name, d, controls in [
    ("all", s, " + C(prompt) + C(l1_model)"),
    ("chinese", chinese, " + C(prompt)")
]:

    for outcome in [
        "aboutness",
        "entity_domain",
        *marker_cols,
        "topic_liberal",
        "topic_without_for",
        "topic_without_stance"
    ]:

        if d[outcome].sum() < 10:
            print(
                f"SKIP sparse outcome: {name} {outcome}"
            )
            continue

        fit(
            name + "_" + outcome,
            d,
            outcome + " ~ rank_c" + controls,
            ["rank_c"],
            outcome=outcome
        )

models = pd.DataFrame(rows)
models["p_fdr"] = np.nan

# Separate FDR families.
families = [
    ["population_comparison"]
]

for name in ["all", "chinese"]:
    families.append([
        name + "_aboutness",
        name + "_entity_domain"
    ])

    families.append([
        name + "_" + x for x in marker_cols
    ])

for family in families:
    mask = (
        models.model.isin(family)
        & models.p.notna()
        & models.status.eq("OK")
    )

    if mask.any():
        models.loc[mask, "p_fdr"] = multipletests(
            models.loc[mask, "p"],
            method="fdr_bh"
        )[1]

models.to_csv(OUT / "regression_results.csv", index=False)

print("\n=== REGRESSION RESULTS ===")

print(models[[
    "model", "term", "OR", "lower", "upper",
    "p", "p_fdr", "n_writers",
    "n_excluded", "status"
]].round(5).to_string(index=False))

# ========================================
# 6. Writer-level bootstrap confidence intervals
# ========================================

rng = np.random.default_rng(42)

def bootstrap(data, bands=BANDS, n_boot=5000):
    records = []

    for band in bands:
        d = data[data.cefr == band]

        w = d.groupby("writer_id").agg(
            topics=("topic", "sum"),
            sentences=("sentence_id", "size")
        )

        if w.empty:
            continue

        a = w.to_numpy()

        idx = rng.integers(
            0, len(a),
            size=(n_boot, len(a))
        )

        samples = a[idx].sum(axis=1)
        rates = 100 * samples[:, 0] / samples[:, 1]

        records.append({
            "cefr": band,
            "writers": len(w),
            "rate": 100 * d.topic.mean(),
            "lower": np.quantile(rates, .025),
            "upper": np.quantile(rates, .975)
        })

    return pd.DataFrame(records)

boot = {}

for name, d in [
    ("all", s),
    ("chinese", chinese),
    ("other", other)
]:

    boot[name] = bootstrap(d)
    boot[name].to_csv(
        OUT / f"{name}_bootstrap.csv", index=False
    )

# ========================================
# 7. Figures
# ========================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

def save(fig, name):
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(
            FIG / f"{name}.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)

def plot_boot(ax, t, label):
    x = t.cefr.map({x:i for i,x in enumerate(BANDS)})

    ax.errorbar(
        x, t.rate,
        yerr=[
            np.maximum(0, t.rate-t.lower),
            np.maximum(0, t.upper-t.rate)
        ],
        marker="o",
        capsize=3,
        label=label
    )

fig, ax = plt.subplots(figsize=(6, 4))

plot_boot(ax, boot["all"], "All learners")

ax.set_xticks(range(6), BANDS)
ax.set_xlabel("Human-rated CEFR")
ax.set_ylabel("Topic sentences (%)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)

save(fig, "wi_fig1_overall")

fig, ax = plt.subplots(figsize=(6, 4))

plot_boot(ax, boot["chinese"], "Chinese L1")
plot_boot(ax, boot["other"], "Other L1")

ax.set_xticks(range(6), BANDS)
ax.set_xlabel("Human-rated CEFR")
ax.set_ylabel("Topic sentences (%)")
ax.set_ylim(bottom=0)
ax.legend(frameon=False)

save(fig, "wi_fig2_chinese")

# Subtype comparison
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, t, name in [
    (axes[0], overall_rates, "All learners"),
    (axes[1], chinese_rates, "Chinese L1")
]:

    ax.plot(
        BANDS, t.aboutness_pct,
        "o-", label="Aboutness"
    )

    ax.plot(
        BANDS, t.entity_domain_pct,
        "s-", label="Entity domain"
    )

    ax.set_title(name)
    ax.set_xlabel("CEFR")
    ax.set_ylabel("Sentences (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)

save(fig, "wi_fig3_subtypes")

# Construction-specific trends
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, t, name in [
    (axes[0], overall_rates, "All learners"),
    (axes[1], chinese_rates, "Chinese L1")
]:

    for col in marker_cols:
        ax.plot(
            BANDS,
            10*t[col+"_pct"],
            marker="o",
            label=col.replace("marker_", "")
        )

    ax.set_title(name)
    ax.set_xlabel("CEFR")
    ax.set_ylabel("Per 1,000 sentences")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)

save(fig, "wi_fig4_constructions")

# L1 comparison
fig, ax = plt.subplots(figsize=(6, 7))

t = population_rates.sort_values("topic_pct")

ax.barh(t.index, t.topic_pct)
ax.set_xlabel("Topic sentences (%)")

save(fig, "wi_fig5_population")

print("\n=== GENERATED FILES ===")
print("Statistics:", OUT)
print("Figures:", FIG)

