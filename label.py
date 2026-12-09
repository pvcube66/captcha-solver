"""Auto-label harvested CAPTCHA images without human effort.

Runs the model on several slightly shifted/rotated copies of each image and
keeps only images where every copy produces the same answer. Agreement across
views is a much better error signal than the model's own confidence.

    python3 label.py --dir data/raw --out data/labels.csv
"""

import argparse
import collections
import csv
import glob
import os

import cv2
import numpy as np
import torch

from decoder import decode_prediction
from server import model as default_model
from train_ctc import CRNN, preprocess_image

BATCH = 16
model = default_model


def shift(img, dx):
    out = np.zeros_like(img)
    if dx > 0:
        out[:, :, dx:] = img[:, :, :-dx]
    elif dx < 0:
        out[:, :, :dx] = img[:, :, -dx:]
    else:
        out[:] = img
    return out


def rotate(img, angle):
    plane = img[0]
    matrix = cv2.getRotationMatrix2D((plane.shape[1] / 2, plane.shape[0] / 2), angle, 1.0)
    rotated = cv2.warpAffine(plane, matrix, (plane.shape[1], plane.shape[0]),
                             flags=cv2.INTER_LINEAR, borderValue=0)
    return rotated[np.newaxis]


VIEWS = [
    lambda a: a,
    lambda a: shift(a, 2),
    lambda a: shift(a, -2),
    lambda a: rotate(a, -2),
    lambda a: rotate(a, 2),
]


def predict_views(images):
    """Returns list of (text, confidence) lists, one per image."""
    results = [[] for _ in images]
    with torch.no_grad():
        for view in VIEWS:
            for start in range(0, len(images), BATCH):
                chunk = images[start:start + BATCH]
                batch = np.stack([view(img) for img in chunk])
                logits = model(torch.from_numpy(batch))
                for i in range(logits.shape[1]):
                    text, conf, _ = decode_prediction(logits[:, i:i + 1, :])
                    results[start + i].append((text, conf))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="data/raw")
    parser.add_argument("--out", default="data/labels.csv")
    parser.add_argument("--weights", default="", help="optional model file to use instead of the server model")
    args = parser.parse_args()

    global model
    if args.weights:
        model = CRNN()
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
        model.eval()

    files = sorted(glob.glob(os.path.join(args.dir, "*.png")))
    if not files:
        raise SystemExit(f"no PNGs in {args.dir}")

    torch.set_num_threads(os.cpu_count() or 4)
    images = [preprocess_image(f) for f in files]
    results = predict_views(images)

    kept, dropped = [], []
    for path, views in zip(files, results):
        texts = [text for text, _ in views]
        winner, votes = collections.Counter(texts).most_common(1)[0]
        if votes == len(VIEWS):
            confidence = float(np.mean([conf for _, conf in views]))
            kept.append((os.path.basename(path), winner, votes, round(confidence, 4)))
        else:
            dropped.append((os.path.basename(path), winner, votes))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "text", "votes", "confidence"])
        writer.writerows(kept)

    total = len(files)
    print(f"images     {total}")
    print(f"unanimous  {len(kept)} = {len(kept) / total * 100:.1f}%")
    print(f"discarded  {len(dropped)}")
    print(f"labels     {args.out}")
    if kept:
        lengths = collections.Counter(len(text) for _, text, _, _ in kept)
        print(f"lengths    {dict(lengths)}")
    if dropped:
        print("sample disagreements (file, majority, votes):")
        for row in dropped[:10]:
            print("  ", row)


if __name__ == "__main__":
    main()
