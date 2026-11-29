from pathlib import Path

import pandas as pd

DATA = Path("data/processed")
OUTPUT = Path("data/annotation")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

sentences = pd.read_json(
    DATA / "sentences.jsonl",
    lines=True,
)

candidates = pd.read_json(
    DATA / "annotation_candidates.jsonl",
    lines=True,
)

strong = pd.read_json(
    DATA / "strong_marker_candidates.jsonl",
    lines=True,
)

strong_ids = set(strong.sentence_id)
candidate_ids = set(candidates.sentence_id)

weak = candidates[
    ~candidates.sentence_id.isin(strong_ids)
].copy()

# Stratum 1: Strong lexical markers
pool1 = strong.copy()

# Stratum 2: Initial for/about
pool2 = weak[
    weak.sentence.str.contains(
        r"^\s*[\"“']?(?:for|about)\b",
        case=False,
        regex=True,
    )
].copy()

# Stratum 3: Other initial prepositional phrases
pool3 = weak[
    weak.has_initial_pp
    & ~weak.sentence_id.isin(pool2.sentence_id)
].copy()

# Stratum 4: Remaining weak lexical candidates
pool4 = weak[
    ~weak.has_initial_pp
    & ~weak.sentence_id.isin(pool2.sentence_id)
].copy()

# Stratum 5: Non-candidates
pool5 = sentences[
    ~sentences.sentence_id.isin(candidate_ids)
].copy()

strata = [
    ("strong_marker", pool1, 30),
    ("initial_for_about", pool2, 20),
    ("other_initial_pp", pool3, 20),
    ("noninitial_weak_marker", pool4, 20),
    ("noncandidate", pool5, 10),
]

samples = []

for name, pool, n in strata:

    sample = pool.sample(
        n=min(n, len(pool)),
        random_state=SEED,
    ).copy()

    sample["stratum"] = name
    samples.append(sample)

pilot = pd.concat(
    samples,
    ignore_index=True,
)

# Shuffle to reduce annotation bias
pilot = pilot.sample(
    frac=1,
    random_state=SEED,
).reset_index(drop=True)

pilot["annotation_id"] = [
    f"P{i:03d}" for i in range(len(pilot))
]

# Save metadata separately
metadata = pilot[
    [
        "annotation_id",
        "sentence_id",
        "writer_id",
        "population",
        "proficiency",
        "prompt",
        "stratum",
    ]
]

metadata.to_csv(
    OUTPUT / "pilot_metadata.csv",
    index=False,
)

# Hide metadata from the annotator
annotation = pilot[
    [
        "annotation_id",
        "sentence",
    ]
].copy()

annotation["phrase"] = ""
annotation["function"] = ""
annotation["position"] = ""
annotation["syntactic_status"] = ""
annotation["notes"] = ""

annotation.to_csv(
    OUTPUT / "pilot_annotation.csv",
    index=False,
)

print("=== PILOT DISTRIBUTION ===")
print(pilot.stratum.value_counts())

print("\n=== POPULATIONS ===")
print(pilot.population.value_counts())

print("\n=== OUTPUT ===")
print("Saved pilot_metadata.csv")
print("Saved pilot_annotation.csv")
