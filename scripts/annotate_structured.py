import argparse
import json
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-8B")
parser.add_argument(
    "--input",
    default="data/annotation/phrase_pilot.jsonl",
)
parser.add_argument(
    "--output",
    default="results/phrase_pilot_predictions.jsonl",
)
parser.add_argument("--batch-size", type=int, default=512)
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

LABELS = {
    "ABOUTNESS",
    "ENTITY_DOMAIN",
    "NOT_TOPIC",
    "UNCERTAIN",
}

df = pd.read_json(args.input, lines=True)

if args.limit is not None:
    df = df.head(args.limit)

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

# Resume previously interrupted inference.
completed = set()

if output.exists():
    with output.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("valid"):
                completed.add(r["candidate_id"])

df = df[~df.candidate_id.isin(completed)]

print("Remaining candidates:", len(df))

if df.empty:
    raise SystemExit(0)

system_prompt = Path(
    "prompts/annotation_v4.txt"
).read_text()

llm = LLM(
    model=args.model,
    dtype="bfloat16",
    max_model_len=4096,
    gpu_memory_utilization=0.85,
    enable_prefix_caching=True,
    seed=42,
)

tokenizer = llm.get_tokenizer()

params = SamplingParams(
    temperature=0,
    max_tokens=64,
)

records = df.to_dict(orient="records")

with output.open("a", encoding="utf-8") as f:

    for start in range(0, len(records), args.batch_size):

        batch = records[start:start + args.batch_size]
        prompts = []

        for r in batch:
            content = json.dumps({
                "sentence": r["sentence"],
                "candidate": r["candidate_phrase"],
            }, ensure_ascii=False)

            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": content,
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            prompts.append(prompt)

        outputs = llm.generate(prompts, params)

        for r, prediction in zip(batch, outputs):

            raw = prediction.outputs[0].text
            parts = [
                x.strip().upper()
                for x in raw.strip().split("|")
            ]

            complete_pp = None
            independent = None
            function = None
            label = None

            valid = (
                len(parts) == 3
                and parts[0] in {"YES", "NO", "UNCERTAIN"}
                and parts[1] in {"YES", "NO", "UNCERTAIN"}
                and parts[2] in {
                    "ABOUTNESS",
                    "ENTITY_DOMAIN",
                    "OTHER",
                    "UNCERTAIN"
                }
                and prediction.outputs[0].finish_reason
                != "length"
            )

            if valid:
                complete_pp, independent, function = parts

                if (
                    complete_pp == "NO"
                    or independent == "NO"
                    or function == "OTHER"
                ):
                    label = "NOT_TOPIC"

                elif "UNCERTAIN" in parts:
                    label = "UNCERTAIN"

                else:
                    label = function

            result = {
                **r,
                "model": args.model,
                "raw_output": raw,
                "complete_pp": complete_pp,
                "independent": independent,
                "function": function,
                "label": label if valid else None,
                "valid": valid,
            }

            f.write(
                json.dumps(result, ensure_ascii=False)
                + "\n"
            )

        f.flush()

        print(
            f"Completed "
            f"{min(start + len(batch), len(records))}"
            f"/{len(records)}"
        )

print("Saved:", output)
