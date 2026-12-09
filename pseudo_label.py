"""Pseudo-label a folder of CAPTCHA images using several models.

An image is kept only when every model produces the same 6-character answer.
Agreement between independently trained models is a strong purity filter, so
these labels can be used as extra training data without human review.

    .venv/bin/python pseudo_label.py --weights best_captcha_ddddocr.pt best_synth.pt best_mixed.pt
"""

import argparse
import csv
import glob
import os

import numpy as np
import torch

from decoder import decode_prediction
from train_ctc import CRNN, preprocess_image

BATCH = 32


def load_models(paths, device):
    models = []
    for path in paths:
        model = CRNN().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models.append(model)
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data/raw")
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--out", default="data/pseudo.csv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    files = sorted(glob.glob(os.path.join(args.dir, "*.png")))
    if not files:
        raise SystemExit(f"no PNGs in {args.dir}")
    models = load_models(args.weights, device)
    print(f"{len(files)} images, {len(models)} models, device {device}", flush=True)

    kept, dropped = [], 0
    for start in range(0, len(files), BATCH):
        chunk = files[start:start + BATCH]
        batch = torch.from_numpy(np.stack([preprocess_image(f) for f in chunk])).to(device)
        votes = [[] for _ in chunk]
        with torch.no_grad():
            for model in models:
                logits = model(batch).cpu()
                for i in range(len(chunk)):
                    text, conf, _ = decode_prediction(logits[:, i:i + 1, :])
                    votes[i].append((text, conf))

        for path, answers in zip(chunk, votes):
            texts = {text for text, _ in answers}
            if len(texts) == 1:
                kept.append((os.path.basename(path), texts.pop(),
                             round(float(np.mean([conf for _, conf in answers])), 4)))
            else:
                dropped += 1
        done = min(start + BATCH, len(files))
        if done % 500 < BATCH:
            print(f"  {done}/{len(files)}  kept {len(kept)}  dropped {dropped}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "text", "confidence"])
        writer.writerows(kept)

    print(f"kept {len(kept)} ({len(kept) / len(files) * 100:.1f}%), dropped {dropped}")
    print(f"labels written to {args.out}")


if __name__ == "__main__":
    main()
