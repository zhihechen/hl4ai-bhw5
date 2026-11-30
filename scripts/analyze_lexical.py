from pathlib import Path
import re
import pandas as pd

OUTPUT = Path("results/statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_json(
    "results/corpus_initial_32b_v5.jsonl",
    lines=True,
).drop_duplicates("candidate_id", keep="last")

assert df.valid.all()

df = df[
    df.label.isin(["ABOUTNESS", "ENTITY_DOMAIN"])
].copy()

# Normalize capitalization and whitespace.
df["phrase"] = (
    df.candidate_phrase
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip(" ,.;:!?")
)

# Multiword markers must be checked first.
markers = [
    "with regard to",
    "with respect to",
    "in regard to",
    "in relation to",
    "on the subject of",
    "in terms of",
    "in connection with",
    "as regards",
    "as for",
    "as to",
    "regarding",
    "concerning",
    "about",
    "for",
    "to",
    "on",
    "in",
    "of",
    "with",
    "from",
    "as",
]

markers = sorted(markers, key=len, reverse=True)

pattern = re.compile(
    r"^(" + "|".join(map(re.escape, markers)) + r")\b"
)

def extract_marker(phrase):
    match = pattern.match(phrase)
    if match:
        return match.group(1)
    return "OTHER"

df["marker"] = df.phrase.map(extract_marker)

df["complement"] = df.apply(
    lambda r: (
        r.phrase[len(r.marker):].strip()
        if r.marker != "OTHER"
        else r.phrase
    ),
    axis=1,
)

# Remove duplicate normalized phrases in a sentence.
df = df.drop_duplicates(
    ["sentence_id", "phrase", "label"]
)

chinese = df[
    df.population.isin(["CHN", "TWN"])
]

print("=== TOTAL POSITIVE PHRASES ===")
print(len(df))

print("\n=== TOP 30 EXPRESSIONS: ALL WRITERS ===")
print(df.phrase.value_counts().head(30))

print("\n=== TOP 30 EXPRESSIONS: CHINESE WRITERS ===")
print(chinese.phrase.value_counts().head(30))

print("\n=== TOPIC MARKERS BY POPULATION ===")
print(
    pd.crosstab(
        df.population,
        df.marker
    ).to_string()
)

print("\n=== TOPIC MARKERS BY SUBTYPE ===")
print(
    pd.crosstab(
        df.marker,
        df.label
    ).to_string()
)

print("\n=== CHINESE MARKERS BY PROFICIENCY ===")
print(
    pd.crosstab(
        chinese.proficiency,
        chinese.marker
    ).to_string()
)

print("\n=== TOP EXPRESSIONS BY PROFICIENCY ===")

for level in ["A2_0", "B1_1", "B1_2", "B2_0"]:

    subset = chinese[
        chinese.proficiency == level
    ]

    print(f"\n{level}")
    print("Total phrases:", len(subset))
    print(subset.phrase.value_counts().head(15))

print("\n=== TOP EXPRESSIONS BY PROMPT ===")

for prompt, subset in chinese.groupby("prompt"):
    print(f"\n{prompt}")
    print(subset.phrase.value_counts().head(15))

print("\n=== MARKER PRODUCTIVITY ===")

productivity = df.groupby("marker").agg(
    tokens=("phrase", "size"),
    phrase_types=("phrase", "nunique"),
    complement_types=("complement", "nunique"),
    writers=("writer_id", "nunique"),
)

print(
    productivity.sort_values(
        "tokens", ascending=False
    ).to_string()
)

pd.crosstab(
    df.population,
    df.marker
).to_csv(OUTPUT / "markers_by_population.csv")

pd.crosstab(
    chinese.proficiency,
    chinese.marker
).to_csv(OUTPUT / "chinese_markers_by_proficiency.csv")

productivity.to_csv(
    OUTPUT / "marker_productivity.csv"
)

# Keep lexical annotations local because they
# contain expressions extracted from ICNALE.
df.to_csv(
    "data/processed/analysis/lexical_phrases.csv",
    index=False,
)

print("\nSaved lexical analysis.")
