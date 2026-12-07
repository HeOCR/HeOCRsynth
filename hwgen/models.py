"""Small models with random initialization and no external weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, image):
        return image + self.layers(image)


class InkVAE(nn.Module):
    """Fourfold spatial compression for grayscale ink on a white background."""

    def __init__(self, latent_channels=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), Residual(32),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), Residual(64),
            nn.Conv2d(64, 2 * latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 64, 3, padding=1), Residual(64),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(64, 32, 3, padding=1), Residual(32),
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(32, 1, 3, padding=1),
        )

    def encode(self, ink):
        mean, log_variance = self.encoder(ink).float().chunk(2, dim=1)
        return mean, log_variance.clamp(-12, 6)

    def decode(self, latent):
        return self.decoder(latent).float().sigmoid()

    def forward(self, ink):
        mean, log_variance = self.encode(ink)
        latent = mean + (0.5 * log_variance).exp() * torch.randn_like(mean)
        return self.decode(latent), mean, log_variance


def vae_loss(ink, reconstructed, mean, log_variance):
    # More weight on faint and thin strokes than white padding.
    coverage = 1 + 4 * ink
    reconstruction = ((reconstructed - ink).abs() * coverage).mean()
    divergence = 0.5 * (mean.square() + log_variance.exp() - log_variance - 1).mean()
    return reconstruction + 0.001 * divergence


class WriterEncoder(nn.Module):
    def __init__(self, classes, dimensions=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), Residual(32),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), Residual(64),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), Residual(128),
        )
        self.embedding = nn.Linear(128, dimensions)
        self.classifier = nn.Linear(dimensions, classes)

    def forward(self, ink):
        features = self.features(ink)
        # Ignore white padding when pooling, using the same ink extent at all widths.
        spatial_weight = F.max_pool2d(ink, kernel_size=8, stride=8).clamp_min(0)
        pooled = (features.float() * spatial_weight).sum(dim=(2, 3)) / spatial_weight.sum(dim=(2, 3)).clamp_min(1)
        embedding = F.normalize(self.embedding(pooled).float(), dim=-1)
        return embedding, self.classifier(embedding)


def writer_loss(embedding, logits, writers):
    similarity = embedding @ embedding.T / 0.12
    diagonal = torch.eye(len(writers), dtype=torch.bool, device=writers.device)
    same = writers[:, None].eq(writers[None, :]) & ~diagonal
    nonself = similarity.masked_fill(diagonal, torch.finfo(similarity.dtype).min)
    log_likelihood = nonself - nonself.logsumexp(dim=1, keepdim=True)
    positive_count = same.sum(dim=1)
    positive = (log_likelihood.masked_fill(~same, 0).sum(dim=1) / positive_count.clamp_min(1))
    contrastive = -positive.sum() / positive_count.gt(0).sum().clamp_min(1)
    return F.cross_entropy(logits.float(), writers) + contrastive


def sinusoidal(positions, channels):
    frequency = torch.exp(-math.log(10_000) * torch.arange(channels // 2, device=positions.device) / (channels // 2))
    phase = positions.float()[..., None] * frequency
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


class LineDenoiser(nn.Module):
    """Conditional latent denoiser with positional text cross-attention."""

    def __init__(self, alphabet_size, channels=64, latent_channels=8, style_dimensions=128):
        super().__init__()
        self.channels = channels
        self.symbols = nn.Embedding(alphabet_size, channels, padding_idx=0)
        self.text = nn.TransformerEncoderLayer(channels, 4, 2 * channels, dropout=0, batch_first=True)
        self.condition = nn.Sequential(nn.Linear(channels + style_dimensions, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.stem = nn.Sequential(nn.Conv2d(latent_channels, channels, 3, padding=1), Residual(channels))
        self.down = nn.Conv2d(channels, channels, 4, stride=2, padding=1)
        self.cross_attention = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.middle = nn.Sequential(Residual(channels), Residual(channels))
        self.up = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1), Residual(channels))
        self.output = nn.Conv2d(channels, latent_channels, 3, padding=1)

    def forward(self, latent, timestep, text, style):
        conditioning = self.condition(torch.cat((sinusoidal(timestep, self.channels), style), dim=-1))
        conditioned_image = self.stem(latent) + conditioning[:, :, None, None]
        low = self.down(conditioned_image)
        batch, channels, height, width = low.shape
        spatial = torch.arange(width, device=low.device).repeat(height)
        query = low.flatten(2).transpose(1, 2) + sinusoidal(spatial, channels)
        positions = torch.arange(text.shape[1], device=text.device)
        encoded = self.text(self.symbols(text) + sinusoidal(positions, channels), src_key_padding_mask=text.eq(0))
        attended, _ = self.cross_attention(query, encoded, encoded, key_padding_mask=text.eq(0), need_weights=False)
        middle = self.middle(low + attended.transpose(1, 2).reshape(batch, channels, height, width))
        up = F.interpolate(middle, size=conditioned_image.shape[-2:], mode="nearest")
        return self.output(self.up(torch.cat((conditioned_image, up), dim=1))).float()


def noise_schedule(steps, device):
    points = torch.arange(steps + 1, device=device, dtype=torch.float32) / steps
    cumulative = torch.cos((points + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(0.0001, 0.999)
    return (1 - beta).cumprod(dim=0)


def diffusion_loss(model, latent, text, style, schedule):
    step = torch.randint(len(schedule), (len(latent),), device=latent.device)
    alpha = schedule[step].view(-1, 1, 1, 1)
    noise = torch.randn_like(latent)
    noised = alpha.sqrt() * latent + (1 - alpha).sqrt() * noise
    return F.mse_loss(model(noised, step, text, style), noise)


@torch.inference_mode()
def sample_latents(model, noise, text, style, schedule, steps):
    if not 1 <= steps <= len(schedule):
        raise ValueError("Sampling steps must be within the diffusion schedule")
    indices = torch.linspace(len(schedule) - 1, 0, steps, device=noise.device).long()
    for index, current in enumerate(indices):
        alpha = schedule[current]
        predicted_noise = model(noise, current.expand(len(noise)), text, style)
        clean = (noise - (1 - alpha).sqrt() * predicted_noise) / alpha.sqrt()
        if index + 1 == len(indices):
            return clean
        next_alpha = schedule[indices[index + 1]]
        noise = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * predicted_noise
