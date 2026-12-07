"""Train one generator component using an exact, screened TRAIN manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F

from .data import TrainLines, token_batch
from .models import InkVAE, LineDenoiser, WriterEncoder, diffusion_loss, noise_schedule, vae_loss, writer_loss


def load_checkpoint(path, sha256, stage, device):
    if path is None or sha256 is None:
        raise ValueError(f"Pass the exact {stage} parent checkpoint and SHA-256")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != sha256:
            raise ValueError(f"{stage} checkpoint digest mismatch")
        handle.seek(0)
        checkpoint = torch.load(handle, map_location=device, weights_only=True)
    if checkpoint["stage"] != stage:
        raise ValueError(f"Expected a {stage} checkpoint")
    return checkpoint


def image_batch(rows, indices, device):
    return torch.stack([rows.image(index) for index in indices]).to(device)


def generator_step(model, rows, indices, args, rng, vae, encoder, alphabet, schedule, latent_scale):
    batch = image_batch(rows, indices, args.device)
    tokens = token_batch([rows.rows[index]["text"] for index in indices], alphabet, args.device)
    with torch.no_grad():
        latent = vae.encode(batch)[0] * latent_scale
        styles = []
        for index in indices:
            refs = rows.references(index, rng)
            if refs:
                references = image_batch(rows, refs, args.device)
                styles.append(F.normalize(encoder(references)[0].mean(0), dim=0))
            else:
                styles.append(batch.new_zeros(128))
    return diffusion_loss(model, latent, tokens, torch.stack(styles), schedule)


def save_checkpoint(output, config, model, step):
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".hwgen-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save({**config, "completed_steps": step, "state": model.state_dict()}, handle)
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def fit(args):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    rows = TrainLines(args.manifest, args.manifest_sha256, (args.height, args.width))
    config = {"stage": args.stage, "manifest_sha256": args.manifest_sha256,
              "height": args.height, "width": args.width, "seed": args.seed, "steps": args.steps,
              "learning_rate": args.learning_rate, "batch_size": args.batch_size, "torch": str(torch.__version__)}
    if args.stage == "vae":
        model = InkVAE()
    elif args.stage == "style":
        model = WriterEncoder(len(rows.writer_roster))
        config["writer_classes"] = len(rows.writer_roster)
    else:
        if any(len(row["text"]) > 256 for row in rows.rows):
            raise ValueError("Generator TRAIN targets must fit within 256 normalized characters")
        vae_parent = load_checkpoint(args.vae, args.vae_sha256, "vae", args.device)
        style_parent = load_checkpoint(args.style, args.style_sha256, "style", args.device)
        vae = InkVAE().to(args.device).eval().requires_grad_(False)
        vae.load_state_dict(vae_parent["state"])
        encoder = WriterEncoder(style_parent["writer_classes"]).to(args.device).eval().requires_grad_(False)
        encoder.load_state_dict(style_parent["state"])
        alphabet = {char: i + 1 for i, char in enumerate(sorted({char for row in rows.rows for char in row["text"]}))}
        model = LineDenoiser(len(alphabet) + 1)
        schedule = noise_schedule(args.diffusion_steps, args.device)
        with torch.no_grad():
            stats = vae.encode(image_batch(rows, rows.random_batch(args.batch_size, rng), args.device))[0]
            latent_scale = 1 / max(0.05, stats.std().item())
        config.update(alphabet=alphabet, diffusion_steps=args.diffusion_steps, latent_scale=latent_scale,
                      vae_sha256=args.vae_sha256, style_sha256=args.style_sha256)
    model = model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    amp = args.device.type == "cuda" and torch.cuda.is_bf16_supported()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args.device.type, dtype=torch.bfloat16, enabled=amp):
            if args.stage == "style":
                indices, labels = rows.writer_batch(args.batch_size, rng)
                embedding, logits = model(image_batch(rows, indices, args.device))
                loss = writer_loss(embedding, logits, torch.tensor(labels, device=args.device))
            elif args.stage == "vae":
                batch = image_batch(rows, rows.random_batch(args.batch_size, rng), args.device)
                loss = vae_loss(batch, *model(batch))
            else:
                indices = rows.random_batch(args.batch_size, rng)
                loss = generator_step(model, rows, indices, args, rng, vae, encoder, alphabet, schedule, latent_scale)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.report_every == 0 or step == args.steps:
            print(json.dumps({"stage": args.stage, "step": step, "loss": loss.item()}), flush=True)
        if step == args.steps or step % args.checkpoint_every == 0:
            save_checkpoint(args.output, config, model, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("vae", "style", "generator"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--device", default="cuda", type=torch.device)
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--height", default=64, type=int)
    parser.add_argument("--width", default=384, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--report-every", default=100, type=int)
    parser.add_argument("--checkpoint-every", default=1000, type=int)
    parser.add_argument("--learning-rate", default=0.0003, type=float)
    parser.add_argument("--diffusion-steps", default=1000, type=int)
    for parent in ("vae", "style"):
        parser.add_argument(f"--{parent}", type=Path)
        parser.add_argument(f"--{parent}-sha256")
    args = parser.parse_args()
    if min(args.steps, args.report_every, args.checkpoint_every, args.batch_size) < 1 or args.diffusion_steps < 2:
        parser.error("Use positive batch, training and reporting parameters and at least two diffusion steps")
    if min(args.height, args.width) < 8 or args.height % 8 or args.width % 8:
        parser.error("Image height and width must be positive multiples of eight")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("Choose a new output path inside an existing directory")
    fit(args)


if __name__ == "__main__":
    main()
