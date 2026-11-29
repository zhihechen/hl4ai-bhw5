import json
import argparse
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("path")
args = parser.parse_args()

with open(args.path) as f:
    records = [json.loads(line) for line in f]

# Keep the latest record for each sentence.
records = list({
    r["id"]: r for r in records
}.values())

valid = [r for r in records if r["valid"]]
invalid = [r for r in records if not r["valid"]]

functions = Counter()
positions = Counter()
subtypes = Counter()

topic_frames = []
integrated_topics = []

for r in valid:
    for a in r["annotations"]:
        functions[a["function"]] += 1

        if a["function"] != "TOPIC":
            continue

        if a["syntactic_status"] == "FRAME":
            topic_frames.append((r, a))
            positions[a["position"]] += 1
            subtypes[a["topic_subtype"]] += 1
        else:
            integrated_topics.append((r, a))

print("\n=== VALIDITY ===")
print("Total:", len(records))
print("Valid:", len(valid))
print("Invalid:", len(invalid))

print("\n=== FUNCTION DISTRIBUTION ===")
for k, v in functions.most_common():
    print(k, v)

print("\n=== TOPIC FRAME POSITIONS ===")
print(positions)

print("\n=== TOPIC SUBTYPES ===")
print(subtypes)

print("\n=== INDEPENDENT TOPIC FRAMES ===")

for r, a in topic_frames:
    print("=" * 70)
    print(r["id"], r["sentence"])
    print("Phrase:", a["phrase"])
    print("Subtype:", a["topic_subtype"])
    print("Position:", a["position"])
    print("Construction:", a["construction_type"])

print("\n=== NON-FRAME TOPIC ANNOTATIONS ===")

for r, a in integrated_topics:
    print("=" * 70)
    print(r["id"], r["sentence"])
    print("Phrase:", a["phrase"])
    print("Status:", a["syntactic_status"])

print("\n=== INVALID OUTPUTS ===")

for r in invalid:
    print(r["id"], r["error"])