import re
from pathlib import Path

import pandas as pd

DATA = Path("data/processed")

sentences = pd.read_json(
    DATA / "sentences.jsonl",
    lines=True,
)

initial_pp = pd.read_csv(
    DATA / "initial_pp_candidates.csv"
)

# Broad lexical triggers.
# These are candidates, not confirmed topic frames.
MARKERS = [
    "with regard to",
    "with respect to",
    "in regard to",
    "in relation to",
    "on the subject of",
    "when it comes to",
    "in terms of",
    "in connection with",
    "as far as",
    "as regards",
    "as for",
    "as to",
    "regarding",
    "concerning",
    "about",
    "for",
]

pattern = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(x)
        for x in sorted(
            MARKERS, key=len, reverse=True
        )
    )
    + r")\b",
    re.IGNORECASE,
)

initial_map = (
    initial_pp
    .set_index("sentence_id")["initial_phrase"]
    .to_dict()
)

records = []

for row in sentences.itertuples(index=False):

    text = row.sentence

    matches = list(pattern.finditer(text))

    has_initial_pp = (
        row.sentence_id in initial_map
    )

    if not has_initial_pp and not matches:
        continue

    markers = [
        {
            "marker": m.group().lower(),
            "start": m.start(),
            "end": m.end(),
        }
        for m in matches
    ]

    records.append({
        "sentence_id": row.sentence_id,
        "essay_id": row.essay_id,
        "writer_id": row.writer_id,
        "population": row.population,
        "research_group": row.research_group,
        "proficiency": row.proficiency,
        "prompt": row.prompt,
        "sentence": text,
        "has_initial_pp": has_initial_pp,
        "initial_phrase": initial_map.get(
            row.sentence_id
        ),
        "markers": markers,
        "has_lexical_marker": bool(matches),
    })

candidates = pd.DataFrame(records)

candidates.to_json(
    DATA / "annotation_candidates.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

print("\n=== CANDIDATE STATISTICS ===")
print(f"Total sentences: {len(sentences)}")
print(f"Candidate sentences: {len(candidates)}")

print(
    "Candidate rate:",
    f"{len(candidates) / len(sentences):.2%}",
)

print("\n=== EXTRACTION METHOD OVERLAP ===")

print(pd.crosstab(
    candidates.has_initial_pp,
    candidates.has_lexical_marker,
))

print("\n=== CANDIDATES BY POPULATION ===")

print(
    candidates.groupby("population")
    .size()
    .sort_values(ascending=False)
)

print("\n=== MARKER FREQUENCIES ===")

marker_counts = (
    candidates["markers"]
    .explode()
    .dropna()
    .map(lambda x: x["marker"])
    .value_counts()
)

print(marker_counts)

# ------------------------------------
# Extract relatively precise markers
# for linguistic exploration
# ------------------------------------

STRONG_MARKERS = set(MARKERS) - {
    "for", "about"
}

strong = candidates[
    candidates.markers.map(
        lambda xs: any(
            x["marker"] in STRONG_MARKERS
            for x in xs
        )
    )
]

print("\n=== STRONG MARKER CANDIDATES ===")
print(f"Sentences: {len(strong)}")

print("\n=== STRONG MARKERS BY POPULATION ===")
print(strong.groupby("population").size())

sample = strong.sample(
    n=min(60, len(strong)),
    random_state=42,
)

print("\n=== STRONG MARKER EXAMPLES ===")

for row in sample.itertuples(index=False):
    print(f"[{row.population}]")
    print(row.sentence)
    print()

strong.to_json(
    DATA / "strong_marker_candidates.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

print("\nSaved annotation_candidates.jsonl")
print("Saved strong_marker_candidates.jsonl")
