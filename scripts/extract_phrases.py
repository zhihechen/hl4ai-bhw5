
import re
from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

DATA = Path("data/processed")
OUTPUT = Path("data/annotation")

OUTPUT.mkdir(parents=True, exist_ok=True)

nlp = spacy.load(
    "en_core_web_sm",
    disable=["ner"],
)

sentences = pd.read_json(
    DATA / "sentences.jsonl",
    lines=True,
)

# Potential topic-introducing expressions
MARKERS = [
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
]

pattern = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(x)
        for x in sorted(MARKERS, key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)

PREFIX_PATTERN = re.compile(
    r"^(?:(?:however|but|and|of course|"
    r"firstly|secondly|thirdly|first|second|"
    r"third|finally|moreover|furthermore|"
    r"therefore|nevertheless|in addition|"
    r"on the other hand|for example)"
    r"[\s,;:]+)*$",
    re.IGNORECASE,
)


def get_position(text, start):
    prefix = text[:start].strip(
        " \t\r\n,;:\"'“”"
    )

    if not prefix:
        return "SENTENCE_INITIAL"

    if PREFIX_PATTERN.fullmatch(prefix + " "):
        return "SENTENCE_INITIAL"

    return "OTHER_POSITION"


def extract_phrases(doc):
    text = doc.text
    candidates = {}

    def add(start, end, source):
        phrase = text[start:end]

        # Remove surrounding whitespace and punctuation
        clean = phrase.strip(" \t\r\n,;:.")
        if not clean:
            return

        start += phrase.index(clean)
        end = start + len(clean)
        phrase = clean

        if len(phrase.split()) < 2:
            return

        key = (start, end)

        if key in candidates:
            return

        candidates[key] = {
            "candidate_phrase": phrase,
            "start_char": start,
            "end_char": end,
            "position": get_position(text, start),
            "extraction_method": source,
        }

    # Method A: dependency-based initial PPs
    for token in doc:

        if token.pos_ != "ADP":
            continue

        if get_position(text, token.idx) != "SENTENCE_INITIAL":
            continue

        subtree = list(token.subtree)

        if len(subtree) < 2:
            continue

        start = token.idx
        end = max(t.idx + len(t.text) for t in subtree)

        add(start, end, "INITIAL_ADP")

    # Method B: lexical markers anywhere in the sentence
    for match in pattern.finditer(text):

        span = doc.char_span(
            match.start(),
            match.end(),
            alignment_mode="expand",
        )

        if span is None:
            continue

        # Exclude infinitival "to"
        if match.group().lower() == "to":
            if span[-1].pos_ != "ADP":
                continue

        descendants = [
            t
            for token in span
            for t in token.subtree
        ]

        end = max(
            t.idx + len(t.text)
            for t in descendants
        )

        add(
            match.start(),
            end,
            "LEXICAL_DEPENDENCY",
        )

        # Additional comma-boundary candidate
        position = get_position(
            text, match.start()
        )

        if position == "SENTENCE_INITIAL":
            comma = text.find(",", match.end())

            if comma != -1:
                add(
                    match.start(),
                    comma,
                    "COMMA_BOUNDARY",
                )

    return list(candidates.values())


records = []

docs = nlp.pipe(
    sentences.sentence.tolist(),
    batch_size=128,
)

for row, doc in tqdm(
    zip(sentences.itertuples(index=False), docs),
    total=len(sentences),
):

    phrases = extract_phrases(doc)

    for i, phrase in enumerate(phrases):

        records.append({
            "candidate_id": f"{row.sentence_id}_{i}",
            "sentence_id": row.sentence_id,
            "writer_id": row.writer_id,
            "essay_id": row.essay_id,
            "population": row.population,
            "proficiency": row.proficiency,
            "research_group": row.research_group,
            "prompt": row.prompt,
            "sentence": row.sentence,
            **phrase,
        })

df = pd.DataFrame(records)

df.to_json(
    DATA / "phrase_candidates.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

print("\n=== PHRASE CANDIDATES ===")
print("Total phrases:", len(df))
print("Unique sentences:", df.sentence_id.nunique())

print("\n=== POSITIONS ===")
print(df.position.value_counts())

print("\n=== EXTRACTION METHODS ===")
print(df.extraction_method.value_counts())

# Reuse the previous 100-sentence pilot
pilot_metadata = pd.read_csv(
    OUTPUT / "pilot_metadata.csv"
)

pilot = df[
    df.sentence_id.isin(
        pilot_metadata.sentence_id
    )
].copy()

pilot = pilot.merge(
    pilot_metadata[["sentence_id", "annotation_id"]],
    on="sentence_id",
    how="left",
)

pilot.to_json(
    OUTPUT / "phrase_pilot.jsonl",
    orient="records",
    lines=True,
    force_ascii=False,
)

print("\n=== PHRASE PILOT ===")
print("Candidates:", len(pilot))
print("Sentences:", pilot.sentence_id.nunique())

for row in pilot.head(30).itertuples():
    print("=" * 60)
    print(row.annotation_id, row.position)
    print("Sentence:", row.sentence)
    print("Candidate:", row.candidate_phrase)

print("\nSaved phrase_candidates.jsonl")
print("Saved phrase_pilot.jsonl")
