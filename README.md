# HeOCRsynth

## Handwriting review

Use the static review page to rate a batch of generated Hebrew or Yiddish lines. It displays each image beside its target text. The reviewer answers Yes or No for correctness and assigns realism from 1 to 5. Choices are saved in the same browser. The export contains the round ID, manifest SHA-256 and ratings keyed by item ID.

To prepare a private round, select and shuffle about 100 cleared generated images. Use anonymous item IDs and check that both targets and images are free of personal data. Put the images and an input manifest in the same private directory. Each image path is relative to the manifest. The array order is the review order.

```json
{
  "id": "round-01",
  "items": [
    {"id": "line-001", "text": "שורת דוגמה", "image": "images/line-001.png"}
  ]
}
```

Build a standalone bundle and serve it over loopback, or deploy the bundle behind private HTTPS access. Keep the bundle and the exported ratings outside the public repository. A new manifest keeps its ratings separate from other revisions of the round.

```sh
python3 scripts/build_review_round.py /private/inputs/manifest.json /private/round-01
python3 -m http.server 8765 --bind 127.0.0.1 --directory /private/round-01
```

Open `http://127.0.0.1:8765` to rate. Use **Y** or **N**, a number from **1** to **5**, and the left or right arrow to move between lines. Use **Export ratings** to download completed ratings. The page uses only the local bundle and browser storage.

## GPU environment probe

Run `python3 scripts/profile_cuda.py` in a CUDA-enabled PyTorch environment to check bfloat16 convolution and repeated forward and backward execution. The probe constructs its input tensors in memory and prints a compact timing and memory record. RunPod's `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` image provides PyTorch 2.8 and CUDA 12.8. See [the PyTorch licence](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE).
