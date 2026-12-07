"""Filter generated lines using sealed image-only OCR predictions and diversity limits."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .data import normalize, pinned_bytes


def edit_distance(target, prediction):
    previous = list(range(len(prediction) + 1))
    for index, target_char in enumerate(target, 1):
        current = [index]
        for offset, predicted_char in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[offset] + 1,
                               previous[offset - 1] + (target_char != predicted_char)))
        previous = current
    return previous[-1]


def candidates(path, sha256):
    document = json.loads(pinned_bytes(path, sha256))
    root = path.resolve().parent
    ids = set()
    images = []
    for row in document["items"]:
        relative = Path(row["image"])
        image = (root / relative).resolve(strict=True)
        if relative.is_absolute() or not image.is_relative_to(root) or not image.is_file():
            raise ValueError("Candidate images must reside inside the round directory")
        item_id = row["id"]
        if not isinstance(item_id, str) or not item_id or item_id in ids or not normalize(row["text"]):
            raise ValueError("Use unique candidate IDs and nonempty targets")
        ids.add(item_id)
        with image.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        images.append({"id": item_id, "file": str(relative), "sha256": digest})
    if not ids:
        raise ValueError("Candidate manifest is empty")
    return document, images


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def write_new(path, data):
    with path.open("xb") as handle:
        handle.write(data)


def select(candidates_doc, images, prediction_rows, threshold, max_per_text, max_per_style):
    predictions = {}
    for row in prediction_rows:
        if row["id"] in predictions or not isinstance(row["text"], str):
            raise ValueError("Expected one valid prediction per image ID")
        predictions[row["id"]] = normalize(row["text"])
    if predictions.keys() != {row["id"] for row in images}:
        raise ValueError("Prediction and candidate image IDs differ")
    digest = {row["id"]: row["sha256"] for row in images}
    used, by_text, by_style = set(), Counter(), Counter()
    accepted, audit = [], []
    for row in candidates_doc["items"]:
        item_id = row["id"]
        text = normalize(row["text"])
        style = tuple(sorted(row["reference_ids"]))
        cer = edit_distance(text, predictions[item_id]) / len(text)
        if cer > threshold:
            reason = "cer"
        elif digest[item_id] in used:
            reason = "duplicate_file"
        elif by_text[text] >= max_per_text:
            reason = "text_cap"
        elif by_style[style] >= max_per_style:
            reason = "style_cap"
        else:
            reason = "accepted"
            accepted.append(row)
            used.add(digest[item_id])
            by_text[text] += 1
            by_style[style] += 1
        audit.append({"id": item_id, "image_sha256": digest[item_id], "cer": cer, "decision": reason})
    return {**candidates_doc, "items": accepted}, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("image-list", "select"):
        stage = stages.add_parser(name)
        stage.add_argument("--candidates", required=True, type=Path)
        stage.add_argument("--candidates-sha256", required=True)
        stage.add_argument("--output", required=True, type=Path)
    choose = stages.choices["select"]
    choose.add_argument("--image-list-sha256", required=True)
    choose.add_argument("--predictions", required=True, type=Path)
    choose.add_argument("--predictions-sha256", required=True)
    choose.add_argument("--audit", required=True, type=Path)
    choose.add_argument("--cer", type=float, default=0.05)
    choose.add_argument("--max-per-text", type=int, default=2)
    choose.add_argument("--max-per-style", type=int, default=20)
    args = parser.parse_args()
    doc, images = candidates(args.candidates, args.candidates_sha256)
    image_data = jsonl(images)
    if args.stage == "image-list":
        write_new(args.output, image_data)
        print(f"Listed {len(images)} images. SHA-256 {hashlib.sha256(image_data).hexdigest()}")
        return
    if not math.isfinite(args.cer) or not 0 <= args.cer <= 1 or min(args.max_per_text, args.max_per_style) < 1:
        parser.error("Use CER in [0, 1] and positive diversity caps")
    if args.output.resolve().parent != args.candidates.resolve().parent:
        parser.error("Place the accepted manifest alongside the candidate manifest")
    if args.output.exists() or args.audit.exists() or args.output.resolve() == args.audit.resolve():
        parser.error("Choose distinct new manifest and audit files")
    if hashlib.sha256(image_data).hexdigest() != args.image_list_sha256:
        raise ValueError("Candidate image bytes changed after the image-only roster was pinned")
    predictions = [json.loads(line) for line in pinned_bytes(args.predictions, args.predictions_sha256).splitlines()]
    accepted, audit = select(doc, images, predictions, args.cer, args.max_per_text, args.max_per_style)
    accepted["filter"] = {"candidates_sha256": args.candidates_sha256,
                          "predictions_sha256": args.predictions_sha256,
                          "image_list_sha256": args.image_list_sha256,
                          "cer": args.cer, "max_per_text": args.max_per_text,
                          "max_per_style": args.max_per_style}
    write_new(args.output, (json.dumps(accepted, ensure_ascii=False, indent=2) + "\n").encode())
    write_new(args.audit, jsonl(audit))
    print(f"Accepted {len(accepted['items'])} of {len(images)} candidates")


if __name__ == "__main__":
    main()
