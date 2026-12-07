"""Read a hash-pinned manifest of approved line images."""

from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import re
import unicodedata

from PIL import Image, ImageOps
import torch


SHA256 = re.compile(r"[a-f0-9]{64}")
MAX_IMAGE_PIXELS = 10_000_000


def pinned_bytes(path, digest):
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("Expected a SHA-256 digest")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return data


def normalize(text):
    return unicodedata.normalize("NFC", " ".join(text.split()))


def text_direction(text):
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in {"R", "AL", "L"}:
            return "rtl" if direction != "L" else "ltr"
    return "ltr"


def ink_tensor(raw, shape, direction):
    height, width = shape
    with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "TIFF")) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Line image exceeds the pixel limit")
        image = ImageOps.exif_transpose(image).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        gray = Image.alpha_composite(white, image).convert("L")
        scale = min(height / gray.height, width / gray.width)
        fitted = max(1, round(gray.width * scale)), max(1, round(gray.height * scale))
        resized = gray.resize(fitted, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (width, height), "white")
    x = width - fitted[0] if direction == "rtl" else 0
    canvas.paste(resized, (x, (height - fitted[1]) // 2))
    luminance = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).reshape(1, height, width)
    return 1 - luminance.float() / 255


class TrainLines:
    def __init__(self, manifest, sha256, shape):
        self.shape = shape
        self.rows = []
        self.groups = defaultdict(list)
        self.writer_groups = defaultdict(list)
        ids = set()
        root = manifest.resolve().parent
        for raw in pinned_bytes(manifest, sha256).decode("utf-8").splitlines():
            row = json.loads(raw)
            if row["split"] != "train" or row["id"] in ids:
                raise ValueError("A TRAIN manifest must contain unique IDs and only TRAIN rows")
            image = (root / row["image"]).resolve(strict=True)
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError("Image path must resolve inside the staged TRAIN archive")
            text = normalize(row["text"])
            if not text or not row["source"]:
                raise ValueError("Every line needs text and a source ID")
            ids.add(row["id"])
            index = len(self.rows)
            self.rows.append({**row, "image": image, "text": text})
            if row.get("writer_id"):
                self.writer_groups[(row["source"], row["writer_id"])].append(index)
            style = row.get("style_id") or row.get("writer_id")
            if style:
                self.groups[(row["source"], style)].append(index)
        if not self.rows:
            raise ValueError("TRAIN manifest is empty")
        self.writer_roster = tuple(sorted(self.writer_groups))
        self.style_group_for_row = {index: group for group in self.groups.values() for index in group}

    def image(self, index):
        row = self.rows[index]
        return ink_tensor(pinned_bytes(row["image"], row["image_sha256"]), self.shape, text_direction(row["text"]))

    def random_batch(self, size, rng):
        return rng.choices(range(len(self.rows)), k=size)

    def writer_batch(self, size, rng):
        eligible = [(label, self.writer_groups[key]) for label, key in enumerate(self.writer_roster)
                    if len(self.writer_groups[key]) >= 2]
        if len(eligible) < 2 or size < 4 or size % 2:
            raise ValueError("Style training needs at least two writers with two rows each and an even batch of at least four")
        count = min(len(eligible), size // 2)
        labels, indices = [], []
        for label, pair in rng.sample(eligible, count):
            labels.extend((label, label))
            indices.extend(rng.sample(pair, 2))
        return indices, labels

    def references(self, index, rng: random.Random, maximum=3):
        group = self.style_group_for_row.get(index, ())
        choices = [candidate for candidate in group if candidate != index]
        return rng.sample(choices, min(maximum, len(choices)))


def token_batch(texts, alphabet, device):
    tokens = [[alphabet[char] for char in text] for text in texts]
    maximum = max(map(len, tokens))
    if maximum > 256 or min(map(len, tokens)) == 0:
        raise ValueError("Target text length must be between 1 and 256 normalized characters")
    return torch.tensor([line + [0] * (maximum - len(line)) for line in tokens], device=device)
