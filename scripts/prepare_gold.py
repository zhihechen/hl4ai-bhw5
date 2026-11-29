from pathlib import Path
import pandas as pd

OUTPUT = Path("data/annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

sentences = pd.read_json(
    "data/processed/sentences.jsonl",
    lines=True,
)

phrases = pd.read_json(
    "data/processed/phrase_candidates.jsonl",
    lines=True,
)

pilot = pd.read_csv(
    "data/annotation/pilot_metadata.csv"
)

# Exclude previous development examples.
pool = sentences[
    ~sentences.sentence_id.isin(
        pilot.sentence_id
    )
].copy()

initial_ids = set(
    phrases.loc[
        phrases.position == "SENTENCE_INITIAL",
        "sentence_id"
    ]
)

candidate_ids = set(phrases.sentence_id)

strong_ids = set(
    phrases.loc[
        phrases.candidate_phrase.str.match(
            r"(?i)^(regarding|concerning|as for|as to|"
            r"with regard to|with respect to|"
            r"in regard to|in terms of|as regards|"
            r"in relation to|on the subject of)\b",
            na=False,
        ),
        "sentence_id"
    ]
)

pool["stratum"] = "NO_CANDIDATE"

pool.loc[
    pool.sentence_id.isin(candidate_ids),
    "stratum"
] = "OTHER_POSITION"

pool.loc[
    pool.sentence_id.isin(initial_ids),
    "stratum"
] = "INITIAL_PP"

pool.loc[
    pool.sentence_id.isin(strong_ids),
    "stratum"
] = "STRONG_MARKER"

print("=== AVAILABLE SENTENCES ===")
print(pool.stratum.value_counts())

allocation = {
    "STRONG_MARKER": 60,
    "INITIAL_PP": 70,
    "OTHER_POSITION": 40,
    "NO_CANDIDATE": 30,
}

for split, multiplier, seed in [
    ("validation", 1.0, 42),
    ("test", 1.5, 43),
]:

    selected = []

    for stratum, count in allocation.items():

        n = int(count * multiplier)

        subset = pool[
            pool.stratum == stratum
        ]

        sample = subset.sample(
            n=n,
            random_state=seed,
        ).copy()

        sample["stratum_pool_size"] = len(subset)
        sample["stratum_sample_size"] = n

        selected.append(sample)

    gold = pd.concat(selected).sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    prefix = "V" if split == "validation" else "T"

    gold["annotation_id"] = [
        f"{prefix}{i:03d}"
        for i in range(len(gold))
    ]

    # Human-facing annotation file.
    human = gold[
        ["annotation_id", "sentence"]
    ].copy()

    human["has_initial_topic"] = ""
    human["initial_topic_phrase"] = ""
    human["initial_topic_subtype"] = ""
    human["other_topic_phrases"] = ""
    human["notes"] = ""

    human.to_csv(
        OUTPUT / f"gold_{split}.csv",
        index=False,
    )

    # Private metadata for later evaluation.
    gold.to_csv(
        OUTPUT / f"gold_{split}_metadata.csv",
        index=False,
    )

    print(f"\n=== {split.upper()} ===")
    print("Total:", len(gold))
    print(gold.stratum.value_counts())

    print("\nPopulations:")
    print(gold.population.value_counts())

    print("\nProficiency:")
    print(gold.proficiency.value_counts())

    # Avoid overlap between validation and test.
    pool = pool[
        ~pool.sentence_id.isin(gold.sentence_id)
    ].copy()

print("\nDone.")
