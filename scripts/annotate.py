
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams


FUNCTIONS = {
    "TOPIC", "STANCE", "CONTEXT", "CONNECTIVE",
    "EXAMPLE", "TIME", "CAUSE", "PURPOSE",
    "MEANS", "OTHER", "UNCERTAIN",
}

TOPIC_SUBTYPES = {
    "ABOUTNESS", "ENTITY_DOMAIN", "NA",
}

POSITIONS = {
    "SENTENCE_INITIAL",
    "CLAUSE_INITIAL",
    "NON_INITIAL",
}

SYNTACTIC_STATUSES = {
    "FRAME", "INTEGRATED", "UNCERTAIN",
}

CONSTRUCTION_TYPES = {
    "PP", "CLAUSAL", "OTHER",
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-8B",
    )
    parser.add_argument(
        "--input",
        default="data/annotation/pilot_annotation.csv",
    )
    parser.add_argument(
        "--output",
        default="results/pilot_predictions.jsonl",
    )
    parser.add_argument(
        "--prompt",
        default="prompts/annotation.txt",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
    )

    return parser.parse_args()


def load_data(path):
    path = Path(path)

    if path.suffix == ".csv":
        return pd.read_csv(path)

    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)

    raise ValueError(f"Unsupported file: {path}")


def parse_output(raw, sentence):
    # Remove optional Markdown fences
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    obj = json.loads(text)

    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")

    annotations = obj.get("annotations")

    if not isinstance(annotations, list):
        raise ValueError("Missing annotations list")

    for ann in annotations:
        required = {
            "phrase",
            "function",
            "topic_subtype",
            "position",
            "syntactic_status",
            "construction_type",
        }

        if not required.issubset(ann):
            raise ValueError("Missing annotation fields")

        phrase = ann["phrase"]

        if not isinstance(phrase, str) or not phrase.strip():
            raise ValueError("Empty annotation phrase")

        if phrase not in sentence:
            raise ValueError(
                f"Phrase not found in sentence: {phrase}"
            )

        if ann["function"] not in FUNCTIONS:
            raise ValueError("Invalid function")

        if ann["topic_subtype"] not in TOPIC_SUBTYPES:
            raise ValueError("Invalid topic subtype")

        if ann["position"] not in POSITIONS:
            raise ValueError("Invalid position")

        if ann["syntactic_status"] not in SYNTACTIC_STATUSES:
            raise ValueError("Invalid syntactic status")

        if ann["construction_type"] not in CONSTRUCTION_TYPES:
            raise ValueError("Invalid construction type")

        if ann["function"] == "TOPIC":
            if ann["topic_subtype"] == "NA":
                raise ValueError("Missing topic subtype")
        elif ann["topic_subtype"] != "NA":
            raise ValueError("Non-topic has topic subtype")

    return annotations


def main():
    args = parse_args()

    df = load_data(args.input)

    if args.limit is not None:
        df = df.head(args.limit)

    id_column = (
        "annotation_id"
        if "annotation_id" in df.columns
        else "sentence_id"
    )

    system_prompt = Path(args.prompt).read_text(
        encoding="utf-8"
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Resume interrupted inference.
    # Previously failed records can be retried.
    completed = set()

    if output_path.exists():
        with output_path.open() as f:
            for line in f:
                record = json.loads(line)
                if record.get("valid"):
                    completed.add(str(record["id"]))

    df = df[
        ~df[id_column].astype(str).isin(completed)
    ]

    print(f"Already completed: {len(completed)}")
    print(f"Sentences remaining: {len(df)}")

    if df.empty:
        return

    print(f"Loading model: {args.model}")

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        seed=42,
    )

    tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1024,
    )

    records = df.to_dict(orient="records")

    valid_count = 0
    invalid_count = 0

    with output_path.open("a", encoding="utf-8") as f:

        for start in range(
            0, len(records), args.batch_size
        ):
            batch = records[
                start : start + args.batch_size
            ]

            prompts = []

            for row in batch:
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"sentence": row["sentence"]},
                            ensure_ascii=False,
                        ),
                    },
                ]

                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )

                prompts.append(prompt)

            outputs = llm.generate(
                prompts,
                sampling_params,
            )

            for row, output in zip(batch, outputs):

                raw = output.outputs[0].text

                result = {
                    "id": str(row[id_column]),
                    "sentence": row["sentence"],
                    "raw_output": raw,
                    "valid": False,
                    "annotations": None,
                    "error": None,
                }

                try:
                    if output.outputs[0].finish_reason == "length":
                        raise ValueError("Truncated output")

                    result["annotations"] = parse_output(
                        raw,
                        row["sentence"],
                    )
                    result["valid"] = True
                    valid_count += 1

                except (ValueError, TypeError, KeyError) as e:
                    result["error"] = str(e)
                    invalid_count += 1

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    ) + "\n"
                )

            f.flush()

            print(
                f"Processed: "
                f"{min(start + len(batch), len(records))}"
                f"/{len(records)} | "
                f"Valid: {valid_count} | "
                f"Invalid: {invalid_count}"
            )

    print("\n=== ANNOTATION SUMMARY ===")
    print(f"Valid: {valid_count}")
    print(f"Invalid: {invalid_count}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
