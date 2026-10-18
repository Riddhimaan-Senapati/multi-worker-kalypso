#!/usr/bin/env python3
"""Score MEDEC benchmark responses saved by runpod.py.

Reads each response.json, compares it with the MEDEC CSV, prints
error-detection and sentence-ID metrics, and writes them to scores.json next
to the response. Rows absent from a response were rejected by the filter, so
they count as "no error" predictions.

    python tools/score_medec.py results/<run>
    python tools/score_medec.py path/to/response.json --csv <MEDEC csv>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data/full/medec/MEDEC-TrainingSet-1000.csv"


# Section 1: arguments and response discovery

def find_responses(path):
    """Return the response.json files to score: the file itself, or every
    medec-NN/response.json under a results folder."""
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("response.json") if p.parent.name.startswith("medec-"))


# Section 2: expected answers from the CSV

def load_expected(csv_path):
    """Return the CSV rows; expected[i] is row i, matching a result's idx."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Section 3: predictions from response.json

def load_predicted(response_path):
    """Return the response and {idx: result} for rows that passed the filter."""
    with open(response_path, encoding="utf-8") as f:
        response = json.load(f)
    predicted = {row["idx"]: row for row in response["results"]}
    return response, predicted


def check_text_ids(expected, predicted):
    """Fail if a result's note does not match its CSV row, e.g. the sample
    CSV was given for a full-dataset run."""
    for idx, row in predicted.items():
        if idx >= len(expected):
            raise SystemExit(f"Row {idx} is past the end of the {len(expected)}-row CSV; wrong --csv?")
        text = " ".join(str(message.get("content", "")) for message in row["input_context"])
        text_id = expected[idx]["Text ID"]
        if f"Text ID: {text_id}\n" not in text:
            raise SystemExit(f"Row {idx} does not match CSV Text ID {text_id}; wrong --csv?")


# Section 4: error detection

def ratio(top, bottom):
    return top / bottom if bottom else 0.0


def score_detection(expected, predicted):
    tp = fp = fn = tn = 0
    for idx, row in enumerate(expected):
        has_error = row["Error Flag"] == "1"
        said_error = idx in predicted
        if has_error and said_error:
            tp += 1
        elif said_error:
            fp += 1
        elif has_error:
            fn += 1
        else:
            tn += 1
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "accuracy": ratio(tp + tn, len(expected)),
        "pass_rate": ratio(len(predicted), len(expected)),
    }


# Section 5: error sentence ID

def parse_sentence_id(reply):
    """Return the sentence ID if the reply is only an integer, else None.
    Refusals such as "There is no medical error ... (e.g., 0)" contain stray
    digits, so a number inside other text is not taken as an answer."""
    match = re.fullmatch(r"\s*(-?\d+)\.?\s*", reply)
    return int(match.group(1)) if match else None


def score_sentence_ids(expected, predicted):
    """Compare map 1's sentence ID with the CSV, on rows where the note has an
    error and the filter said so (true positives)."""
    correct = scored = no_answer = 0
    for idx, row in predicted.items():
        if expected[idx]["Error Flag"] != "1":
            continue
        scored += 1
        guess = parse_sentence_id(row["outputs"][1]["value"])
        if guess is None:
            no_answer += 1
        elif guess == int(expected[idx]["Error Sentence ID"]):
            correct += 1
    errors = sum(1 for row in expected if row["Error Flag"] == "1")
    return {
        "correct": correct,
        "scored": scored,
        "no_answer": no_answer,
        "errors": errors,
        "conditional_accuracy": ratio(correct, scored),
        "end_to_end_accuracy": ratio(correct, errors),
    }


# Section 6: scores.json

def save_scores(response_path, response, csv_path, detection, sentence_ids):
    """Write the scores next to response.json so runs can be compiled later
    without rescoring."""
    scores = {
        "model_name": response.get("model_name"),
        "csv": str(csv_path),
        "detection": detection,
        "sentence_id": sentence_ids,
    }
    with open(response_path.parent / "scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="A response.json file or a results folder")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="MEDEC CSV the run used; default: the full 1000-row dataset")
    args = parser.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"{args.csv} not found. Extract it with: unzip data/full/medec.zip -d data/full")
    responses = find_responses(args.path)
    if not responses:
        raise SystemExit(f"No medec response.json found under {args.path}")

    expected = load_expected(args.csv)
    for response_path in responses:
        response, predicted = load_predicted(response_path)
        check_text_ids(expected, predicted)
        detection = score_detection(expected, predicted)
        sentence_ids = score_sentence_ids(expected, predicted)
        save_scores(response_path, response, args.csv, detection, sentence_ids)

        print(f"\n{response_path}")
        print(f"  model: {response.get('model_name')}; rows: {len(expected)}; passed filter: {len(predicted)}")
        print("  detection: TP {tp}  FP {fp}  FN {fn}  TN {tn}".format(**detection))
        print("             precision {precision:.3f}  recall {recall:.3f}  f1 {f1:.3f}  "
              "accuracy {accuracy:.3f}  pass rate {pass_rate:.3f}".format(**detection))
        print("  sentence ID: {correct} correct of {scored} detected errors ({no_answer} not an integer)".format(
            **sentence_ids))
        print("             conditional {conditional_accuracy:.3f}  "
              "end to end {end_to_end_accuracy:.3f} (of {errors} errors)".format(**sentence_ids))
        print(f"  saved: {response_path.parent / 'scores.json'}")


if __name__ == "__main__":
    main()
