"""Measure exact-match accuracy on a folder of labeled CAPTCHA images.

Image filenames are the ground truth (e.g. 12JP1f.png -> "12JP1f").

    python3 eval.py --dir /path/to/labeled --min 0.90
"""

import argparse
import collections
import glob
import os
import sys

import numpy as np
import torch

from server import decode_prediction, model
from train_ctc import preprocess_image

CODE_LENGTH = 6


def evaluate(folder, batch_size=16):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        sys.exit(f"No PNG files in {folder}")

    truths = [os.path.splitext(os.path.basename(f))[0] for f in files]
    preds, confs, length_ok = [], [], []

    torch.set_num_threads(os.cpu_count() or 4)
    with torch.no_grad():
        for start in range(0, len(files), batch_size):
            batch = files[start:start + batch_size]
            tensor = torch.from_numpy(
                np.stack([preprocess_image(f) for f in batch])
            )
            logits = model(tensor)
            for i in range(logits.shape[1]):
                text, conf, ok = decode_prediction(logits[:, i:i + 1, :])
                preds.append(text)
                confs.append(conf)
                length_ok.append(ok)

    return truths, preds, confs, length_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="folder of labeled CAPTCHA images (filename = ground truth)")
    parser.add_argument("--min", type=float, default=0.0,
                        help="exit non-zero when exact match falls below this")
    args = parser.parse_args()

    truths, preds, confs, length_ok = evaluate(args.dir)
    total = len(truths)
    exact = sum(p == t for p, t in zip(preds, truths))
    caseless = sum(p.lower() == t.lower() for p, t in zip(preds, truths))
    wrong_len = sum(len(p) != CODE_LENGTH for p in preds)

    print(f"images             {total}")
    print(f"exact match        {exact}/{total} = {exact / total * 100:.1f}%")
    print(f"case-insensitive   {caseless}/{total} = {caseless / total * 100:.1f}%")
    print(f"wrong length       {wrong_len}  (no 6-char hypothesis: {length_ok.count(False)})")

    ok_conf = [c for c, p, t in zip(confs, preds, truths) if p == t]
    bad_conf = [c for c, p, t in zip(confs, preds, truths) if p != t]
    if ok_conf and bad_conf:
        print(f"confidence correct {np.median(ok_conf) * 100:.1f}%  wrong {np.median(bad_conf) * 100:.1f}%")
        threshold = 0.95
        flagged = sum(c < threshold for c in bad_conf)
        print(f"wrong below {threshold:.0%} conf {flagged}/{len(bad_conf)}")

    print("\nper-position character accuracy:")
    for pos in range(CODE_LENGTH):
        hits = sum(
            1 for p, t in zip(preds, truths)
            if len(p) == CODE_LENGTH and len(t) == CODE_LENGTH and p[pos] == t[pos]
        )
        print(f"  pos{pos}: {hits}/{total} = {hits / total * 100:.1f}%")

    confusion = collections.Counter()
    for p, t in zip(preds, truths):
        if len(p) == len(t):
            confusion.update((a, b) for a, b in zip(t, p) if a != b)
    if confusion:
        print("\ntop confusions (true -> predicted):")
        for (a, b), n in confusion.most_common(10):
            print(f"  {a} -> {b}: {n}")

    print("\nfirst failures:")
    shown = 0
    for p, t, c in zip(preds, truths, confs):
        if p != t:
            print(f"  {t} -> {p}  ({c * 100:.1f}%)")
            shown += 1
            if shown == 15:
                break

    if args.min and exact / total < args.min:
        sys.exit(f"\nFAIL: {exact / total * 100:.1f}% below required {args.min * 100:.1f}%")


if __name__ == "__main__":
    main()
