import re
from pathlib import Path

import pandas as pd

ROOT = Path("data/raw/ICNALE_WE_2.6")
SOURCE = ROOT / "WE_1_Classified_Unmerged"
OUTPUT = Path("data/processed")

OUTPUT.mkdir(parents=True, exist_ok=True)

PATTERN = re.compile(
    r"WE_([A-Z]{3})_([A-Z]{3}\d*)_"
    r"(\d+)_(.+)\.txt$"
)

PROFICIENCY_ORDER = {
    "A2_0": 1,
    "B1_1": 2,
    "B1_2": 3,
    "B2_0": 4,
}

records = []
unmatched = []

for path in sorted(SOURCE.rglob("*.txt")):
    match = PATTERN.fullmatch(path.name)

    if match is None:
        unmatched.append(str(path))
        continue

    population, prompt_code, number, proficiency = (
        match.groups()
    )

    writer_id = f"{population}_{number}"
    prompt = re.sub(r"\d+$", "", prompt_code)

    if population in {"CHN", "TWN"}:
        research_group = "Chinese"
    elif population == "ENS":
        research_group = "Native English"
    elif population == "HKG":
        research_group = "Excluded"
    else:
        research_group = population

    text = path.read_text(
        encoding="utf-8-sig"
    ).strip()

    records.append({
        "essay_id": path.stem,
        "writer_id": writer_id,
        "population": population,
        "research_group": research_group,
        "proficiency": proficiency,
        "proficiency_rank": PROFICIENCY_ORDER.get(
            proficiency
        ),
        "prompt": prompt,
        "prompt_code": prompt_code,
        "text": text,
        "word_count": len(text.split()),
        "source_path": str(path),
    })

df = pd.DataFrame(records)

# ---------------------------
# Validate dataset integrity
# ---------------------------

print("\n=== DATASET OVERVIEW ===")
print(f"Essays: {len(df)}")
print(f"Writers: {df.writer_id.nunique()}")
print(f"Unmatched filenames: {len(unmatched)}")
print(f"Empty essays: {(df.word_count == 0).sum()}")
print(f"Duplicate essay IDs: {df.essay_id.duplicated().sum()}")

if unmatched:
    print("\nUnmatched filename examples:")
    print("\n".join(unmatched[:10]))

print("\n=== ESSAYS PER WRITER ===")
print(df.groupby("writer_id").size().value_counts().sort_index())

print("\n=== PROFICIENCY CONSISTENCY ===")

inconsistent = (
    df.groupby("writer_id")["proficiency"]
    .nunique()
    .gt(1)
)

print(f"Inconsistent writers: {inconsistent.sum()}")

print("\n=== DUPLICATE WRITER-PROMPT PAIRS ===")
print(df.duplicated(["writer_id", "prompt"]).sum())

print("\n=== POPULATION DISTRIBUTION ===")
print(
    df.groupby("population")
    .agg(
        essays=("essay_id", "count"),
        writers=("writer_id", "nunique"),
    )
)

print("\n=== PROFICIENCY DISTRIBUTION ===")
print(pd.crosstab(df.population, df.proficiency))

print("\n=== CHINESE GROUP ===")

chinese = df[df.research_group == "Chinese"]

print(
    chinese.groupby(["proficiency", "population"])
    .agg(
        essays=("essay_id", "count"),
        writers=("writer_id", "nunique"),
    )
)

print("\n=== PROMPT DISTRIBUTION ===")
print(pd.crosstab(df.population, df.prompt))

print("\n=== WORD COUNT STATISTICS ===")
print(df.groupby("population").word_count.describe().round(1))

# ---------------------------
# Export standardized data
# ---------------------------

df.to_json(
    OUTPUT / "essays.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

writers = (
    df.groupby("writer_id")
    .agg(
        population=("population", "first"),
        research_group=("research_group", "first"),
        proficiency=("proficiency", "first"),
        proficiency_rank=("proficiency_rank", "first"),
        essay_count=("essay_id", "count"),
        total_words=("word_count", "sum"),
    )
    .reset_index()
)

writers.to_csv(
    OUTPUT / "writers.csv",
    index=False,
)

print("\n=== OUTPUT ===")
print("Saved data/processed/essays.jsonl")
print("Saved data/processed/writers.csv")
