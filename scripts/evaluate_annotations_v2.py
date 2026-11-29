from pathlib import Path
import pandas as pd

DATA = Path("data/annotation")
RESULTS = Path("results")

POSITIVE = {"ABOUTNESS", "ENTITY_DOMAIN"}

# Load provisional reference annotations.
gold = pd.read_csv(
    DATA / "gold_validation_ai_annotated.csv",
    dtype=str,
    keep_default_na=False,
)

meta = pd.read_csv(
    DATA / "gold_validation_metadata.csv"
)

assert gold.annotation_id.is_unique
assert meta.annotation_id.is_unique
assert set(gold.annotation_id) == set(meta.annotation_id)

gold["reference"] = (
    gold.has_initial_topic
    .str.strip()
    .str.upper()
    .map({
        "1": 1,
        "1.0": 1,
        "0": 0,
        "0.0": 0,
    })
)

gold = gold.merge(
    meta[
        [
            "annotation_id",
            "sentence_id",
            "population",
            "proficiency",
            "stratum",
            "stratum_pool_size",
            "stratum_sample_size",
        ]
    ],
    on="annotation_id",
    validate="one_to_one",
)

gold["weight"] = (
    gold.stratum_pool_size
    / gold.stratum_sample_size
)

print("=== REFERENCE DISTRIBUTION ===")
print(gold.reference.value_counts(dropna=False))

candidates = pd.read_json(
    DATA / "phrase_validation.jsonl",
    lines=True,
)

assert candidates.candidate_id.is_unique

# Does the extractor find any initial PP?
initial_ids = set(
    candidates.loc[
        candidates.position == "SENTENCE_INITIAL",
        "sentence_id",
    ]
)

gold["has_initial_candidate"] = (
    gold.sentence_id.isin(initial_ids)
)

# Exclude uncertain reference annotations from scoring.
known = gold[gold.reference.notna()].copy()

print("\nReference sentences:", len(gold))
print("Scorable sentences:", len(known))
print("Excluded references:", len(gold) - len(known))

print("\n=== EXTRACTION COVERAGE ===")

positive_gold = known[known.reference == 1]

coverage = positive_gold.has_initial_candidate.sum()

print("Reference positives:", len(positive_gold))
print("With initial candidate:", coverage)
print("Without initial candidate:",
      len(positive_gold) - coverage)

print(
    "\nCoverage is an upper bound on recall, "
    "not exact phrase extraction recall."
)


def metrics(df, weighted=False):

    w = (
        df.weight
        if weighted
        else pd.Series(1.0, index=df.index)
    )

    y = df.reference
    p = df.prediction

    tp = w[(y == 1) & (p == 1)].sum()
    fp = w[(y == 0) & (p == 1)].sum()
    fn = w[(y == 1) & (p == 0)].sum()
    tn = w[(y == 0) & (p == 0)].sum()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    accuracy = (tp + tn) / (tp + fp + fn + tn)

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


methods = {
    "direct": "validation_32b_direct.jsonl",
    "thinking": "validation_32b_thinking.jsonl",
    "thinking_v5_conservative": "validation_32b_thinking_v5.jsonl",
    "thinking_v5_liberal": "validation_32b_thinking_v5.jsonl",

    "structured": "validation_32b_structured.jsonl",
}

summary = []
comparison = gold.copy()

for method, filename in methods.items():

    pred = pd.read_json(
        RESULTS / filename,
        lines=True,
    ).drop_duplicates("candidate_id", keep="last")

    assert set(pred.candidate_id) == set(
        candidates.candidate_id
    ), f"Incomplete predictions: {method}"

    assert pred.valid.all(), f"Invalid outputs: {method}"

    assert pred.label.isin(
        POSITIVE | {"NOT_TOPIC", "UNCERTAIN"}
    ).all(), f"Uncertain or unexpected labels: {method}"

    initial = pred[
        pred.position == "SENTENCE_INITIAL"
    ]

    positive_labels = POSITIVE.copy()

    if method.endswith("_liberal"):
        positive_labels.add("UNCERTAIN")

    topic_ids = set(
        initial.loc[
            initial.label.isin(positive_labels),
            "sentence_id",
        ]
    )

    uncertain_ids = set(
        initial.loc[
            initial.label == "UNCERTAIN",
            "sentence_id",
        ]
    ) - topic_ids

    print("Unresolved initial sentences:", len(uncertain_ids))

    df = known.copy()

    df["prediction"] = (
        df.sentence_id.isin(topic_ids).astype(int)
    )

    comparison[method] = (
        comparison.sentence_id.isin(topic_ids).astype(int)
    )

    print(f"\n=== {method.upper()} ===")

    for weighted in [False, True]:

        scores = metrics(df, weighted)

        print(
            "\nWeighted:" if weighted
            else "\nUnweighted:"
        )

        for key, value in scores.items():
            print(f"{key:12s}: {value:.4f}")

        summary.append({
            "method": method,
            "weighted": weighted,
            **scores,
        })

    print("\n--- FALSE POSITIVES ---")

    for r in df[
        (df.reference == 0)
        & (df.prediction == 1)
    ].itertuples():
        print(r.annotation_id, r.sentence)

    print("\n--- FALSE NEGATIVES ---")

    for r in df[
        (df.reference == 1)
        & (df.prediction == 0)
    ].itertuples():
        print(r.annotation_id, r.sentence)


pd.DataFrame(summary).to_csv(
    RESULTS / "validation_metrics.csv",
    index=False,
)

comparison.to_csv(
    RESULTS / "validation_comparison.csv",
    index=False,
)

print("\n=== FINAL COMPARISON ===")

print(
    pd.DataFrame(summary)[
        [
            "method",
            "weighted",
            "precision",
            "recall",
            "f1",
            "accuracy",
        ]
    ].round(4).to_string(index=False)
)

print("\nSaved results/validation_metrics.csv")
print("Saved results/validation_comparison.csv")
