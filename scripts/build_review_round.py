"""Build a static review bundle from a reviewed manifest and local image files."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile


TOKEN = re.compile(r"[a-zA-Z0-9_-]{1,80}")
IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".webp"}
REVIEW_FILES = ("index.html", "review.css", "review.js")


def build(manifest_path, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    round_id, items = manifest["id"], manifest["items"]
    if not isinstance(round_id, str) or not TOKEN.fullmatch(round_id):
        raise ValueError("Invalid round ID")
    if not isinstance(items, list) or not items:
        raise ValueError("A round must contain at least one item")
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new output directory")

    source_root = manifest_path.resolve().parent
    source_files = Path(__file__).resolve().parents[1] / "review"
    seen = set()
    with tempfile.TemporaryDirectory(prefix=".review-", dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        images = bundle / "images"
        images.mkdir(parents=True)
        rows = []
        for item in items:
            item_id, text = item["id"], item["text"]
            if not isinstance(item_id, str) or not TOKEN.fullmatch(item_id) or item_id in seen:
                raise ValueError("Each item must have a valid, unique ID")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing target text for {item_id}")
            seen.add(item_id)
            path = (source_root / item["image"]).resolve(strict=True)
            if not path.is_relative_to(source_root) or path.suffix.lower() not in IMAGE_FORMATS or not path.is_file():
                raise ValueError(f"Expected a raster image inside the input directory for {item_id}")
            payload = path.read_bytes()
            if not payload:
                raise ValueError(f"Empty image for {item_id}")
            name = hashlib.sha256(payload).hexdigest() + path.suffix.lower()
            (images / name).write_bytes(payload)
            rows.append({"id": item_id, "text": text, "image": f"images/{name}"})
        for name in REVIEW_FILES:
            shutil.copyfile(source_files / name, bundle / name)
        document = json.dumps({"schema": 1, "id": round_id, "items": rows}, ensure_ascii=False, indent=2) + "\n"
        raw = document.encode("utf-8")
        (bundle / "round.json").write_bytes(raw)
        bundle.rename(output)
    return len(rows), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        count, digest = build(args.manifest, args.output)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"Could not build round: {error}\n")
    print(f"Built {count} review items. round.json SHA-256 {digest}")


if __name__ == "__main__":
    main()
