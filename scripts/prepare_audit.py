from pathlib import Path
import pandas as pd

OUT = Path("data/annotation")
OUT.mkdir(parents=True, exist_ok=True)

sentences = pd.read_csv(
    "data/processed/analysis/sentences.csv"
)

phrases = pd.read_csv(
    "data/processed/analysis/lexical_phrases.csv"
)

positive = sentences[
    sentences.topic_conservative == 1
]

selected = set()
samples = []

def sample(pool, n, category):

    pool = pool[
        ~pool.sentence_id.isin(selected)
    ].drop_duplicates("sentence_id")

    subset = pool.sample(
        n=min(n, len(pool)),
        random_state=42
    ).copy()

    subset["audit_stratum"] = category
    subset["pool_size"] = len(pool)
    subset["sample_size"] = len(subset)

    selected.update(subset.sentence_id)
    samples.append(subset)

for marker, n in [
    ("for", 20),
    ("to", 10),
    ("as for", 10),
]:

    ids = phrases.loc[
        phrases.marker == marker,
        "sentence_id"
    ]

    sample(
        positive[positive.sentence_id.isin(ids)],
        n,
        f"positive_{marker}"
    )

sample(
    positive,
    10,
    "remaining_positive"
)

sample(
    sentences[
        (sentences.has_initial_candidate == 1)
        & (sentences.topic_liberal == 0)
    ],
    30,
    "rejected_candidate"
)

sample(
    sentences[
        sentences.has_initial_candidate == 0
    ],
    20,
    "no_candidate"
)

audit = pd.concat(
    samples, ignore_index=True
).sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

audit["audit_id"] = [
    f"H{i:03d}" for i in range(len(audit))
]

audit.to_csv(
    OUT / "human_audit_metadata.csv",
    index=False
)

# Blind annotation: no prediction or demographics.
blind = audit[["audit_id", "sentence"]].copy()

blind["has_initial_topic"] = ""
blind["topic_phrase"] = ""
blind["subtype"] = ""
blind["notes"] = ""

blind.to_csv(
    OUT / "human_audit.csv",
    index=False
)

print("=== AUDIT SIZE ===")
print(len(audit))

print("\n=== AUDIT STRATA ===")
print(audit.audit_stratum.value_counts())

print("\n=== POPULATION COVERAGE ===")
print(audit.population.value_counts())

print("\nSaved human audit datasets.")
