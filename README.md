# HeOCRsynth

## Handwriting review

Use the private review page to rate a batch of generated Hebrew or Yiddish lines. It displays each image beside its target text. The reviewer answers Yes or No for correctness and assigns realism from 1 to 5. The local server saves each change to disk with the round ID, manifest SHA-256 and sample ID.

To prepare a private round, select and shuffle cleared generated images. Use anonymous item IDs and check that both targets and images are free of personal data. Put the images and an input manifest in the same private directory. Each image path is relative to the manifest. The array order is the review order.

```json
{
  "id": "round-01",
  "items": [
    {"id": "line-001", "text": "שורת דוגמה", "image": "images/line-001.png"}
  ]
}
```

Build the bundle and serve it over loopback. Keep the bundle and the ratings outside the repository. The ratings destination must be an existing directory outside the served bundle. Use a new round number or a separate ratings directory for each different manifest.

```sh
python3 scripts/build_review_round.py /private/inputs/manifest.json /private/round-01
python3 scripts/serve_private.py /private/round-01 /private/round-01.port 8765 --ratings-dir /private/ratings
```

Open `http://127.0.0.1:8765` to rate. Use **Y** or **N**, a number from **1** to **5**, and the left or right arrow to move between lines. The server writes `ratings-round-01.json` and restores partial answers and progress on reload. Earlier browser-only ratings are imported when the reviewer revisits the same round at the same address in the original browser profile.

## GPU environment probe

Run `python3 scripts/profile_cuda.py` in a CUDA-enabled PyTorch environment to check bfloat16 convolution and repeated forward and backward execution. The probe constructs its input tensors in memory and prints a compact timing and memory record. RunPod's `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` image provides PyTorch 2.8 and CUDA 12.8. See [the PyTorch licence](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE).

## Train a handwriting pilot

The pilot includes a grayscale line VAE, a writer encoder with classification and contrastive objectives, and a text and style conditioned latent diffusion model. Models initialize within this project and use no published pretrained weights. Train on RunPod with data staged from an exact, screened R2 TRAIN archive. Pin PyTorch, Pillow and NumPy in the job environment. Keep private data manifests, screenings, checkpoints and render artifacts outside this repository.

The staged input manifest is UTF-8 JSONL. Each row has a stable `id`, relative `image` path, image `image_sha256`, transcribed `text`, original `source` identifier and `split` equal to `train`. Style training also requires a source-scoped `writer_id` with multiple distinct images. An optional `style_id` groups generator references that have an evidenced common style. The writer objective only uses writer IDs. The job operator supplies the manifest SHA-256 and selects batch size, image geometry and step limits based on the pilot profile. Images retain their aspect ratio within the selected canvas.

Train each stage with `python3 -m hwgen.train {vae,style,generator} --help`. Start with VAE and style on their respective eligible manifests. Then pass the exact two checkpoint digests into generator training. Intermediate checkpoints are atomically refreshed at `--checkpoint-every`; `completed_steps` records the checkpoint's training step. Each checkpoint also records its input manifest and parent digests where applicable.

Use `python3 -m hwgen.sample --help` to sample with the generator and both parent checkpoints. Its pinned target JSONL contains `id`, `text`, and a list of `reference_ids` from the approved style reference manifest. This produces a candidate manifest and PNGs. Run the OCR and diversity filters before building the private review bundle from the selected rows.

`python3 -m hwgen.filter image-list --help` writes the image-only JSONL roster for the pinned HeOCR line reader. Keep the roster digest with the reader model and its predictions. `python3 -m hwgen.filter select --help` matches the resulting `{id, text}` predictions to the exact images and applies mark-sensitive CER, file deduplication and caps per target and reference group. It writes a private audit of each decision and a manifest the review bundle builder accepts. Perceptual similarity and nearest-neighbor review remain separate checks before production generation.

## Synthetic form emblem

`hwgen.form_emblem.draw_almond_branch` draws the apps-x CC0 vector on a ReportLab canvas. Pass the lower-left corner of the square in PDF points, its size, and the caller's ink colour.

```python
from hwgen.form_emblem import draw_almond_branch

draw_almond_branch(canvas, 40, 750, size=37, color=ink)
```
