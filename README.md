<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=00d26a&height=120&section=header&text=CAPTCHA%20Solver&fontSize=40&fontColor=ffffff" alt="CAPTCHA Solver banner" width="100%"/>
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &middot;
  <a href="#live-proof"><strong>Live Proof</strong></a> &middot;
  <a href="https://github.com/pvcube66/captcha-solver"><strong>GitHub</strong></a>
</p>

<p align="center">
  <a href="https://github.com/pvcube66/captcha-solver/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"/></a>
  <a href="https://github.com/pvcube66/captcha-solver/stargazers"><img src="https://img.shields.io/github/stars/pvcube66/captcha-solver?style=flat" alt="Stars"/></a>
  <a href="https://github.com/pvcube66/captcha-solver/issues"><img src="https://img.shields.io/github/issues/pvcube66/captcha-solver" alt="Issues"/></a>
  <a href="https://github.com/pvcube66/captcha-solver/forks"><img src="https://img.shields.io/github/forks/pvcube66/captcha-solver" alt="Forks"/></a>
</p>

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

# CAPTCHA Solver

**A CRNN (CNN + bidirectional LSTM + CTC) that reads 6-character CAPTCHAs, plus tooling to harvest, label, train, and evaluate across any target site.**

**If a CAPTCHA is a locked door, this is the key cutter — train once, deploy anywhere.**

Harvest raw images from your target endpoint, auto-label them with multi-view or cross-model agreement, train a CRNN from synthetic or real data, and serve predictions through a Flask API with a drag-and-drop tester UI.

<br/>

<div align="center">
<table>
  <tr>
    <td align="center" width="25%"><strong>01</strong><br/>Harvest</td>
    <td align="center" width="25%"><strong>02</strong><br/>Label</td>
    <td align="center" width="25%"><strong>03</strong><br/>Train</td>
    <td align="center" width="25%"><strong>04</strong><br/>Predict</td>
  </tr>
  <tr>
    <td align="left" valign="top">Download raw CAPTCHA images from your target endpoint. No labels needed — the server keeps the answer.</td>
    <td align="left" valign="top">Auto-label with multi-view agreement or cross-model consensus. Keep only unanimous answers.</td>
    <td align="left" valign="top">Train a CRNN on synthetic or real labeled images. Validate on held-out sets, save best weights.</td>
    <td align="left" valign="top">Serve predictions via Flask `POST /predict` or test with the drag-and-drop browser UI.</td>
  </tr>
</table>
</div>

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Live Proof

| Metric | Result |
| --- | --- |
| CAPTCHAs solved (last 24h on server) | 134 |
| Retries | 17 |
| First-try success | ~87% |
| Punjab run | 29 pictures, 4 retries, status ok |
| VPS dependencies verified | cv2, onnxruntime, numpy |

The retry loop recovers misses routinely — session re-bootstrap on 401, backoff on failure, cap at 50 failures before stopping.

These are observed server-side numbers, not a committed benchmark. Reproduce on your own target with `eval.py`.

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## CAPTCHA Solver is right for you if

- ✅ You need to read 6-character CAPTCHAs from a target site or service
- ✅ You want to harvest unlabeled images and auto-label them without human review
- ✅ You want to train a CRNN from synthetic or real labeled data
- ✅ You want a Flask API + browser UI for drag-and-drop predictions
- ✅ You want exact-match accuracy evaluation with per-position breakdowns
- ✅ You want cross-model pseudo-labeling for extra training data

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Features

<table>
<tr>
<td align="center" width="33%">
<h3>🎯 6-Character Decoding</h3>
CTC prefix beam search prefers exactly 6-character output — every CAPTCHA in this set is 6 chars.
</td>
<td align="center" width="33%">
<h3>🔄 Multi-View Labeling</h3>
Shift/rotate each image, keep only unanimous predictions. Agreement beats raw confidence.
</td>
<td align="center" width="33%">
<h3>🤝 Cross-Model Pseudo-Labeling</h3>
Keep an image only when every model agrees — strong purity filter for extra training data.
</td>
</tr>
<tr>
<td align="center">
<h3>🏗️ CRNN Architecture</h3>
CNN + bidirectional LSTM + CTC loss. 48-char charset, 160×40 binary preprocessing.
</td>
<td align="center">
<h3>🌐 Flask API + UI</h3>
`POST /predict` returns text + confidence. Drag-and-drop tester page in `index.html`.
</td>
<td align="center">
<h3>📊 Exact-Match Eval</h3>
Per-image exact match, case-insensitive, per-position accuracy, confusions, confidence split.
</td>
</tr>
<tr>
<td align="center">
<h3>📥 Site-Agnostic Harvest</h3>
`--base` points at any target endpoint. Session refresh on 401, retry with backoff.
</td>
<td align="center">
<h3>🧪 Synthetic Renderer</h3>
Unlimited exact-label CAPTCHAs mimicking real style — train without real labels.
</td>
<td align="center">
<h3>⚙️ Train from Scratch or Init</h3>
`--init` starts from existing weights; `--val-dir` validates on real labeled images.
</td>
</tr>
</table>

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Problems It Solves

| Without CAPTCHA Solver | With CAPTCHA Solver |
| --- | --- |
| ❌ Manually solving CAPTCHAs one by one | ✅ Automated predictions via API or UI |
| ❌ No labels for harvested images | ✅ Auto-label with multi-view or cross-model agreement |
| ❌ No training data | ✅ Synthetic renderer generates unlimited exact-label images |
| ❌ Don't know if the model actually works | ✅ `eval.py` gives exact match, per-position accuracy, confusions |
| ❌ Hardcoded to one site | ✅ `--base` works with any target endpoint |
| ❌ One failed request kills the harvest | ✅ Session re-bootstrap + retry loop recovers misses |

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## What's in the Repo

| File | Purpose |
| --- | --- |
| `train_ctc.py` | CRNN model, 48-char charset, 160×40 binary preprocessing |
| `decoder.py` | CTC prefix beam search; prefers 6-char output; geometric-mean confidence |
| `server.py` | Flask API `POST /predict` on port 5000 |
| `index.html` | Drag-and-drop tester UI that posts to the Flask server |
| `eval.py` | Exact-match accuracy on a labeled folder |
| `synth.py` | Synthetic CAPTCHA renderer (unlimited exact labels) |
| `train.py` | Train on synthetic (+ optional real), save best weights |
| `harvest.py` | Download raw CAPTCHAs from `--base` endpoint |
| `label.py` | Auto-label via multi-view agreement |
| `pseudo_label.py` | Cross-model agreement pseudo-labeling |
| `predictions.md` | 500 raw-image prediction log |

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Quickstart

```bash
# 1. Harvest raw images from your target endpoint
python3 harvest.py --out data/raw --count 1000 --base https://your-target.example/nggepnic_home_service

# 2. Auto-label them (multi-view agreement)
python3 label.py --dir data/raw --out data/labels.csv

# 3. Train the CRNN (GPU recommended; CPU works but is slow)
python3 train.py --samples 12000 --epochs 20 --val-dir /path/to/labeled --out best.pt

# 4. Evaluate on held-out labeled images
python3 eval.py --dir /path/to/labeled --min 0.90

# 5. Serve predictions
python3 server.py   # then open index.html in a browser
```

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Honest Accuracy

There is no committed, verifiable accuracy number — `data/` is gitignored, so no labeled test set ships with this repo. Run `eval.py --dir <labeled_folder>` yourself to measure exact match.

`predictions.md` is a raw model output log on 500 harvested images — treat it as a prediction log, not ground truth. If you publish a number, measure exact match on held-out labeled images with `eval.py`.

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

## Limitations

- Fixed 6-character codes; charset excludes visually ambiguous chars (0/O, 1/I, etc.).
- Single font family in the synthetic renderer; real-world generalization depends on how close the render is to the live portal.
- Confidence is clamped at 1.0 — not calibrated. Use `eval.py` for real accuracy numbers.
- No test set, CI, or packaged model is included.

<br/>

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=00d26a&height=2&section=header" width="100%"/>
</div>

---

<p align="center">
  <sub>Open source under MIT. Built for people who want to solve CAPTCHAs, not babysit them.</sub>
</p>
