from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

DATA = Path("data/processed/essays.jsonl")
OUTPUT = Path("data/processed")

df = pd.read_json(DATA, lines=True)

nlp = spacy.load(
    "en_core_web_sm",
    disable=["ner"],
)

sentence_records = []
candidate_records = []

docs = nlp.pipe(
    df["text"].tolist(),
    batch_size=64,
)

for essay, doc in tqdm(
    zip(df.itertuples(index=False), docs),
    total=len(df),
):
    for i, sent in enumerate(doc.sents):
        tokens = [
            t for t in sent
            if not t.is_space and not t.is_punct
        ]

        if not tokens:
            continue

        first = tokens[0]

        sentence_id = f"{essay.essay_id}_{i:03d}"

        record = {
            "sentence_id": sentence_id,
            "essay_id": essay.essay_id,
            "writer_id": essay.writer_id,
            "population": essay.population,
            "research_group": essay.research_group,
            "proficiency": essay.proficiency,
            "prompt": essay.prompt,
            "sentence": sent.text.strip(),
            "word_count": len(tokens),
            "first_word": first.text.lower(),
            "first_pos": first.pos_,
            "first_dep": first.dep_,
        }

        sentence_records.append(record)

        # Broad syntactic candidate detection
        if first.pos_ != "ADP":
            continue

        subtree = sorted(
            [
                t for t in first.subtree
                if sent.start <= t.i < sent.end
            ],
            key=lambda t: t.i,
        )

        phrase = doc[
            subtree[0].i : subtree[-1].i + 1
        ].text.strip()

        candidate_records.append({
            **record,
            "initial_phrase": phrase,
            "phrase_lower": phrase.lower(),
            "phrase_length": len(subtree),
        })

sentences = pd.DataFrame(sentence_records)
candidates = pd.DataFrame(candidate_records)

sentences.to_json(
    OUTPUT / "sentences.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

candidates.to_csv(
    OUTPUT / "initial_pp_candidates.csv",
    index=False,
)

# ---------------------------
# Descriptive statistics
# ---------------------------

print("\n=== SENTENCE STATISTICS ===")
print(f"Total sentences: {len(sentences)}")
print(f"Initial ADP candidates: {len(candidates)}")

print(
    f"Candidate rate: "
    f"{len(candidates) / len(sentences):.2%}"
)

print("\n=== SENTENCES PER ESSAY ===")
print(
    sentences.groupby("essay_id")
    .size()
    .describe()
)

print("\n=== MOST COMMON SENTENCE-INITIAL POS ===")
print(sentences.first_pos.value_counts().head(15))

print("\n=== TOP 30 INITIAL PREPOSITIONS ===")
print(candidates.first_word.value_counts().head(30))

print("\n=== TOP 50 INITIAL PHRASES ===")
print(candidates.phrase_lower.value_counts().head(50))

chinese = candidates[
    candidates.research_group == "Chinese"
]

print("\n=== TOP 50 CHINESE GROUP PHRASES ===")
print(chinese.phrase_lower.value_counts().head(50))

native = candidates[
    candidates.population == "ENS"
]

print("\n=== TOP 50 NATIVE ENGLISH PHRASES ===")
print(native.phrase_lower.value_counts().head(50))

print("\n=== RANDOM CHINESE CANDIDATES ===")

sample = chinese.sample(
    n=min(50, len(chinese)),
    random_state=42,
)

for row in sample.itertuples():
    print(f"[{row.proficiency}] {row.initial_phrase}")
    print(f"    {row.sentence}")
    print()

# Save exploration sample
sample.to_csv(
    OUTPUT / "exploration_sample.csv",
    index=False,
)

print("\n=== OUTPUT ===")
print("Saved sentences.jsonl")
print("Saved initial_pp_candidates.csv")
print("Saved exploration_sample.csv")
