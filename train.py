"""Train the CAPTCHA CRNN on synthetic images and check it on real ones.

    .venv/bin/python train.py --samples 12000 --epochs 20
    .venv/bin/python train.py --real-dir /path/to/labeled --real-repeat 10

The important experiment is synthetic-only training validated on the 296 real
images: if the synthetic renderer is faithful, accuracy there tells us whether
this route can beat the current model.
"""

import argparse
import glob
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from decoder import decode_prediction
from synth import render
from train_ctc import CHARSET, CHAR_TO_IDX, CRNN, IMG_HEIGHT, IMG_WIDTH, preprocess_image

CODE_LENGTH = 6


def to_input(rgba):
    gray = cv2.resize(rgba[:, :, 3], (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return (binary.astype(np.float32) / 255.0)[np.newaxis]


def augment(img, rng):
    plane = img[0]
    height, width = plane.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-6, 6), rng.uniform(0.9, 1.1))
    matrix[0, 2] += rng.uniform(-4, 4)
    matrix[1, 2] += rng.uniform(-2, 2)
    plane = cv2.warpAffine(plane, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
    roll = rng.random()
    if roll < 0.15:
        plane = cv2.erode(plane, np.ones((2, 2), np.uint8))
    elif roll < 0.30:
        plane = cv2.dilate(plane, np.ones((2, 2), np.uint8))
    for _ in range(rng.randint(0, 6)):
        x, y = rng.randrange(width), rng.randrange(height)
        plane[y:y + rng.choice([1, 2]), x:x + rng.choice([1, 2])] = 1.0
    return (plane > 0.5).astype(np.float32)[np.newaxis]


class SyntheticDataset(Dataset):
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        rng = random.Random(f"{self.seed}-{self.epoch}-{index}")
        code = "".join(rng.choice(CHARSET) for _ in range(CODE_LENGTH))
        img = augment(to_input(render(code, rng)), rng)
        target = torch.tensor([CHAR_TO_IDX[c] for c in code], dtype=torch.long)
        return torch.from_numpy(img), target


class RealDataset(Dataset):
    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "*.png")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        code = os.path.splitext(os.path.basename(path))[0]
        img = preprocess_image(path)
        target = torch.tensor([CHAR_TO_IDX[c] for c in code], dtype=torch.long)
        return torch.from_numpy(img), target


def evaluate(model, files, device, limit=None):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(files), 16):
            chunk = files[start:start + 16]
            batch = torch.from_numpy(np.stack([preprocess_image(f) for f in chunk])).to(device)
            logits = model(batch).cpu()
            for i, path in enumerate(chunk):
                truth = os.path.splitext(os.path.basename(path))[0]
                text, _, _ = decode_prediction(logits[:, i:i + 1, :])
                correct += text == truth
                total += 1
            if limit and total >= limit:
                break
    model.train()
    return correct / max(total, 1), total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=12000, help="synthetic images per epoch")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-dir", required=True, help="folder of labeled images for validation")
    parser.add_argument("--real-dir", default="", help="optional: mix real labeled images into training")
    parser.add_argument("--real-repeat", type=int, default=10)
    parser.add_argument("--init", default="", help="optional weights to start from instead of scratch")
    parser.add_argument("--out", default="best_synth.pt")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: no GPU, this will be very slow")

    synthetic = SyntheticDataset(args.samples, args.seed)
    train_sets = [synthetic]
    if args.real_dir:
        real = RealDataset(args.real_dir)
        train_sets.append(torch.utils.data.ConcatDataset([real] * args.real_repeat))
        print(f"mixed in {len(real)} real images x{args.real_repeat}")
    train_set = ConcatDataset(train_sets)

    loader = DataLoader(train_set, batch_size=args.batch, num_workers=args.workers,
                        pin_memory=device.type == "cuda", drop_last=True)
    val_files = sorted(glob.glob(os.path.join(args.val_dir, "*.png")))

    model = CRNN().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print(f"starting from {args.init}")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, len(loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best = 0.0
    for epoch in range(args.epochs):
        synthetic.epoch = epoch
        started = time.time()
        running = 0.0
        model.train()
        for step, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)  # [T, B, C]
                loss = criterion(
                    torch.log_softmax(logits, dim=2),
                    targets,
                    torch.full((images.shape[0],), logits.shape[0], dtype=torch.long),
                    torch.full((images.shape[0],), CODE_LENGTH, dtype=torch.long),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item()
            if (step + 1) % 50 == 0:
                print(f"  epoch {epoch + 1}/{args.epochs} step {step + 1}/{len(loader)} "
                      f"loss {running / (step + 1):.3f}", flush=True)

        success, total = evaluate(model, val_files, device)
        print(f"epoch {epoch + 1}/{args.epochs}: loss {running / max(len(loader), 1):.3f} "
              f"real exact {success * 100:.1f}% ({int(success * total)}/{total}) "
              f"{time.time() - started:.0f}s", flush=True)

        if success > best:
            best = success
            torch.save(model.state_dict(), args.out)
            print(f"  saved {args.out} at {best * 100:.1f}%", flush=True)

    print(f"best real exact match: {best * 100:.1f}%")


if __name__ == "__main__":
    main()
