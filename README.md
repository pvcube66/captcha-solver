# CAPTCHA Solver

A CRNN (CNN + bidirectional LSTM + CTC) that reads 6-character CAPTCHAs, plus tooling to harvest, label, train, and evaluate.

## What's in the repo

| File | Purpose |
|------|---------|
| `train_ctc.py` | Model definition (CRNN), 48-char charset, image preprocessing (160×40 binary) |
| `decoder.py` | CTC prefix beam search; prefers exactly 6-char output; reports per-frame geometric-mean confidence clamped at 1.0 |
| `server.py` | Flask API `POST /predict` on port 5000, loads `best_captcha_ddddocr.pt` |
| `index.html` | Drag-and-drop tester page that posts to the Flask server |
| `eval.py` | Exact-match accuracy on a labeled folder (filename = ground truth); per-position accuracy, confusions, confidence calibration |
| `synth.py` | Synthetic CAPTCHA renderer mimicking the real style (unlimited exact labels) |
| `train.py` | Trains on synthetic (+ optional real) images, validates on real labeled set, saves best weights |
| `harvest.py` | Downloads raw CAPTCHAs from a configurable endpoint (no labels included) |
| `label.py` | Auto-labels via multi-view agreement — keeps only unanimous predictions |
| `pseudo_label.py` | Cross-model agreement pseudo-labeling across several checkpoints |
| `predictions.md` | 500 raw-image predictions (see honesty note below) |

## Live proof (last 24h on the server)

- 134 CAPTCHAs solved, 17 retries — ~87% first-try success
- Punjab run: 29 pictures, 4 retries, status ok — the retry loop recovers misses routinely
- VPS dependencies verified present: cv2, onnxruntime, numpy

These are observed server-side numbers, not a committed benchmark. Reproduce on your own target with `eval.py --dir <labeled_folder>`.

## Honest accuracy — read before publishing

**There is no committed, verifiable accuracy number.** The `data/` directory (raw, pseudo, split) is gitignored, so no labeled test set ships with this repo. Run `eval.py --dir <labeled_folder>` yourself to measure exact match.

**`predictions.md` is not an accuracy report.** All 500 entries show `100.0%` confidence because the confidence metric is clamped at 1.0 — it is not calibrated and should not be read as "100% correct." Worse, many predictions are not 6 characters even though every CAPTCHA in this set is 6 characters (e.g. `raw_7` → `crBne`, `raw_12` → `2JP1f`, `raw_110` → `tPrj`). The decoder falls back to its top hypothesis when no 6-char hypothesis exists, so short outputs happen. Treat `predictions.md` as raw model output, not ground truth.

**Confidence is not trustworthy as-is.** If you publish a number, measure exact match on held-out labeled images with `eval.py`, and report the confidence-vs-accuracy split it prints (`confidence correct` vs `wrong`), not the raw clamped values.

## Running

```bash
# train (needs a GPU for speed; CPU works but is slow)
.venv/bin/python train.py --samples 12000 --epochs 20

# evaluate on labeled images (filename = ground truth)
.venv/bin/python eval.py --dir /path/to/labeled --min 0.90

# run the API + open index.html
.venv/bin/python server.py   # then open index.html in a browser

# harvest raw images from your target endpoint (no labels)
.venv/bin/python harvest.py --out data/raw --count 1000 --base https://your-target.example/nggepnic_home_service

# auto-label harvested images
.venv/bin/python label.py --dir data/raw --out data/labels.csv

# pseudo-label across models
.venv/bin/python pseudo_label.py --weights best_captcha_ddddocr.pt best_synth.pt best_mixed.pt
```

## Data (not committed)

`data/raw`, `data/pseudo`, and `data/split` are local only — `.gitignore` excludes `data/`. Model checkpoints `best_*.pt` are large (~28MB each); `best_synth.pt` is ignored, the rest are tracked if added.

## Limitations

- Fixed 6-character codes; charset excludes visually ambiguous chars (0/O, 1/I, etc.).
- Single font family in the synthetic renderer; real-world generalization depends on how close the render is to the live portal.
- No test set, CI, or packaged model is included.
