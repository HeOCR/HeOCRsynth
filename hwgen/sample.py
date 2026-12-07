"""Generate review candidates from pinned own weights and pre-screened targets."""

import argparse
import json
from pathlib import Path
import re

from PIL import Image
import torch
from torch.nn import functional as F

from .data import TrainLines, normalize, pinned_bytes, token_batch
from .models import InkVAE, LineDenoiser, WriterEncoder, noise_schedule, sample_latents
from .train import image_batch, load_checkpoint


ID = re.compile(r"[a-zA-Z0-9_-]{1,80}")


@torch.inference_mode()
def generate(args):
    generator = load_checkpoint(args.generator, args.generator_sha256, "generator", args.device)
    vae_checkpoint = load_checkpoint(args.vae, generator["vae_sha256"], "vae", args.device)
    style_checkpoint = load_checkpoint(args.style, generator["style_sha256"], "style", args.device)
    alphabet = generator["alphabet"]
    shape = generator["height"], generator["width"]
    refs = TrainLines(args.references, args.references_sha256, shape)
    lookup = {row["id"]: index for index, row in enumerate(refs.rows)}
    targets = [json.loads(row) for row in pinned_bytes(args.targets, args.targets_sha256).splitlines()]
    ids = set()
    for target in targets:
        item_id = target["id"]
        text = normalize(target["text"])
        ref_ids = target["reference_ids"]
        if not isinstance(item_id, str) or not ID.fullmatch(item_id) or item_id in ids:
            raise ValueError("Target IDs must be unique, path-safe tokens")
        if not text or len(text) > 256 or set(text) - alphabet.keys():
            raise ValueError(f"Target {item_id} is empty, too long, or outside the training alphabet")
        if not isinstance(ref_ids, list) or not 1 <= len(ref_ids) <= 5 or set(ref_ids) - lookup.keys() or len(set(ref_ids)) != len(ref_ids):
            raise ValueError(f"Target {item_id} must name one to five distinct approved references")
        ids.add(item_id)
    if not ids:
        raise ValueError("Target manifest is empty")

    denoiser = LineDenoiser(len(alphabet) + 1).to(args.device).eval()
    denoiser.load_state_dict(generator["state"])
    vae = InkVAE().to(args.device).eval()
    vae.load_state_dict(vae_checkpoint["state"])
    encoder = WriterEncoder(style_checkpoint["writer_classes"]).to(args.device).eval()
    encoder.load_state_dict(style_checkpoint["state"])
    schedule = noise_schedule(generator["diffusion_steps"], args.device)
    if args.steps > len(schedule):
        raise ValueError("Sampling steps exceed the checkpoint schedule")
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    output_images = args.output / "images"
    output_images.mkdir(parents=True, exist_ok=False)
    rows = []
    for target in targets:
        item_id = target["id"]
        images = image_batch(refs, [lookup[key] for key in target["reference_ids"]], args.device)
        style = F.normalize(encoder(images)[0].mean(0, keepdim=True), dim=-1)
        text = token_batch([normalize(target["text"])], alphabet, args.device)
        noise = torch.randn((1, 8, shape[0] // 4, shape[1] // 4), device=args.device, generator=rng)
        latent = sample_latents(denoiser, noise, text, style, schedule, args.steps)
        ink = vae.decode(latent / generator["latent_scale"])[0, 0]
        pixels = ((1 - ink) * 255).round().to(torch.uint8).cpu().contiguous().numpy().tobytes()
        image_path = output_images / f"{item_id}.png"
        Image.frombytes("L", (shape[1], shape[0]), pixels).save(image_path)
        rows.append({"id": item_id, "text": target["text"], "image": f"images/{item_id}.png",
                     "reference_ids": target["reference_ids"]})
    provenance = {"generator_sha256": args.generator_sha256, "vae_sha256": generator["vae_sha256"],
                  "style_sha256": generator["style_sha256"], "targets_sha256": args.targets_sha256,
                  "references_sha256": args.references_sha256, "seed": args.seed, "steps": args.steps}
    document = {"id": args.round, "provenance": provenance, "items": rows}
    (args.output / "candidates.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("generator", "vae", "style", "references", "targets", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("generator", "references", "targets"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--round", required=True)
    parser.add_argument("--device", type=torch.device, default="cuda")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not ID.fullmatch(args.round) or args.steps < 1 or args.output.exists() or args.output.is_symlink():
        parser.error("Use a valid round ID, positive sample steps and a new output directory")
    generate(args)


if __name__ == "__main__":
    main()
