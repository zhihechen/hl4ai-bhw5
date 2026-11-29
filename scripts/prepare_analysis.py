from pathlib import Path
import pandas as pd

DATA = Path("data/processed")
RESULTS = Path("results")
OUTPUT = DATA / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

sentences = pd.read_json(
    DATA / "sentences.jsonl",
    lines=True,
)

candidates = pd.read_json(
    DATA / "phrase_initial.jsonl",
    lines=True,
)

pred = pd.read_json(
    RESULTS / "corpus_initial_32b_v5.jsonl",
    lines=True,
).drop_duplicates("candidate_id", keep="last")

assert sentences.sentence_id.is_unique
assert candidates.candidate_id.is_unique

assert set(pred.candidate_id) == set(
    candidates.candidate_id
)

assert pred.valid.all(), "Invalid predictions remain"

assert pred.position.eq("SENTENCE_INITIAL").all()

assert pred.label.isin({
    "ABOUTNESS",
    "ENTITY_DOMAIN",
    "NOT_TOPIC",
    "UNCERTAIN",
}).all()

# Phrase-level indicators.
pred["aboutness"] = (
    pred.label == "ABOUTNESS"
).astype(int)

pred["entity_domain"] = (
    pred.label == "ENTITY_DOMAIN"
).astype(int)

pred["uncertain"] = (
    pred.label == "UNCERTAIN"
).astype(int)

pred["topic_conservative"] = (
    pred.label.isin([
        "ABOUTNESS",
        "ENTITY_DOMAIN",
    ])
).astype(int)

pred["topic_liberal"] = (
    pred.label.isin([
        "ABOUTNESS",
        "ENTITY_DOMAIN",
        "UNCERTAIN",
    ])
).astype(int)

features = [
    "aboutness",
    "entity_domain",
    "uncertain",
    "topic_conservative",
    "topic_liberal",
]

# A sentence counts at most once for each feature,
# even if it contains multiple candidate phrases.
sentence_features = (
    pred.groupby("sentence_id")[features]
    .max()
    .reset_index()
)

# Preserve ALL sentences, including those without candidates.
sentences = sentences.merge(
    sentence_features,
    on="sentence_id",
    how="left",
    validate="one_to_one",
)

sentences[features] = (
    sentences[features].fillna(0).astype(int)
)

sentences["n_sentences"] = 1

sentences["has_initial_candidate"] = (
    sentences.sentence_id.isin(candidates.sentence_id)
).astype(int)

# Preserve actual population identities.
sentences["analysis_group"] = sentences.population

sentences.loc[
    sentences.population.isin(["CHN", "TWN"]),
    "analysis_group",
] = "Chinese"

sentences.loc[
    sentences.population == "ENS",
    "analysis_group",
] = "Native English"

# Assign ordinal proficiency only to learners.
sentences["proficiency_rank"] = (
    sentences.proficiency.map({
        "A2_0": 1,
        "B1_1": 2,
        "B1_2": 3,
        "B2_0": 4,
    })
)

sentences.loc[
    sentences.population == "ENS",
    "proficiency_rank",
] = float("nan")

sentences.to_csv(
    OUTPUT / "sentences.csv",
    index=False,
)

# Aggregate to essay level.
count_columns = [
    "n_sentences",
    "word_count",
    "has_initial_candidate",
    *features,
]

essay_keys = [
    "essay_id",
    "writer_id",
    "population",
    "analysis_group",
    "proficiency",
    "prompt",
]

essays = (
    sentences.groupby(
        essay_keys, dropna=False
    )[count_columns]
    .sum()
    .reset_index()
)

# Aggregate both essays to writer level.
writer_keys = [
    "writer_id",
    "population",
    "analysis_group",
    "proficiency",
]

writers = (
    essays.groupby(
        writer_keys, dropna=False
    )[count_columns]
    .sum()
    .reset_index()
)

for df in [essays, writers]:

    df["proficiency_rank"] = (
        df.proficiency.map({
            "A2_0": 1,
            "B1_1": 2,
            "B1_2": 3,
            "B2_0": 4,
        })
    )

    df.loc[
        df.population == "ENS",
        "proficiency_rank",
    ] = float("nan")

    for feature in features:
        df[f"{feature}_rate"] = (
            df[feature] / df.n_sentences
        )

    df["topic_sentences_per_1000_words"] = (
        1000 * df.topic_conservative
        / df.word_count
    )

essays.to_csv(
    OUTPUT / "essays.csv",
    index=False,
)

writers.to_csv(
    OUTPUT / "writers.csv",
    index=False,
)

assert len(sentences) == 80570
assert len(essays) == 5600
assert len(writers) == 2800

assert writers.n_sentences.sum() == len(sentences)

print("=== DATASET SIZES ===")
print("Sentences:", len(sentences))
print("Essays:", len(essays))
print("Writers:", len(writers))

print("\n=== TOPIC COUNTS ===")
print(sentences[features].sum())

print("\n=== WRITERS WITH ZERO TOPICS ===")
print((writers.topic_conservative == 0).sum())

# Main research population.
chinese = writers[
    writers.population.isin(["CHN", "TWN"])
]

assert len(chinese) == 600

print("\n=== CHINESE WRITERS BY PROFICIENCY ===")

summary = chinese.groupby("proficiency").agg(
    n_writers=("writer_id", "count"),
    n_sentences=("n_sentences", "sum"),
    n_topics=("topic_conservative", "sum"),
    mean_writer_rate=("topic_conservative_rate", "mean"),
    std_writer_rate=("topic_conservative_rate", "std"),
)

summary["pooled_rate"] = (
    summary.n_topics / summary.n_sentences
)

print(summary.round(5).to_string())

print("\n=== CHN AND TWN SEPARATELY ===")

summary = chinese.groupby(
    ["population", "proficiency"]
).agg(
    n_writers=("writer_id", "count"),
    n_sentences=("n_sentences", "sum"),
    n_topics=("topic_conservative", "sum"),
    mean_writer_rate=("topic_conservative_rate", "mean"),
)

summary["pooled_rate"] = (
    summary.n_topics / summary.n_sentences
)

print(summary.round(5).to_string())

print("\n=== POPULATION COMPARISON ===")

summary = writers.groupby("population").agg(
    n_writers=("writer_id", "count"),
    n_sentences=("n_sentences", "sum"),
    n_topics=("topic_conservative", "sum"),
    mean_writer_rate=("topic_conservative_rate", "mean"),
)

summary["pooled_rate"] = (
    summary.n_topics / summary.n_sentences
)

print(summary.round(5).to_string())

print("\nSaved analysis datasets to:", OUTPUT)
