from pathlib import Path
import pandas as pd

RAW = Path(
    "../../data/raw/write-and-improve-corpus-2024-v2/"
    "whole-corpus/en-writeandimprove2024-corpus.tsv"
)

OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RAW, sep="\t", dtype=str, low_memory=False
)

df = df[
    df.is_final_version.str.strip().str.upper().eq("TRUE")
].copy()

levels = [
    "A1", "A1+", "A2", "A2+",
    "B1", "B1+", "B2", "B2+",
    "C1", "C1+", "C2"
]

assert len(df) == 5050
assert df.public_essay_id.is_unique
assert df.humannotator_cefr_level.isin(levels).all()
assert df.text.notna().all()

essays = pd.DataFrame({
    "essay_id": "WI_" + df.public_essay_id,
    "writer_id": "WI_" + df.public_user_id,
    "population": df.language,
    "research_group": df.language,
    "proficiency": df.humannotator_cefr_level,
    "proficiency_rank": df.humannotator_cefr_level.map(
        {x: i + 1 for i, x in enumerate(levels)}
    ),
    "prompt": "PROMPT_" + df.public_prompt_id,
    "prompt_code": "PROMPT_" + df.public_prompt_id,
    "text": df.text,
    "word_count": df.text.str.split().str.len(),
    "corpus": "WriteAndImprove2024",
})

essays.to_json(
    OUT / "essays.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

print("=== PREPARED DATASET ===")
print("Essays:", len(essays))
print("Writers:", essays.writer_id.nunique())
print("Languages:", essays.population.nunique())
print("Prompts:", essays.prompt.nunique())
print("Words:", essays.word_count.sum())

print("\n=== PROFICIENCY ===")
print(essays.proficiency.value_counts().reindex(levels))

print("\n=== CHINESE SUBSET ===")
chinese = essays[essays.population == "Chinese"]
print(chinese.groupby("proficiency").agg(
    essays=("essay_id", "nunique"),
    writers=("writer_id", "nunique"),
).reindex(levels))

