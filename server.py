from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import os
import tempfile

from train_ctc import CRNN, IDX_TO_CHAR, preprocess_image

app = Flask(__name__)
CORS(app)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_captcha_ddddocr.pt")
CODE_LENGTH = 6
device = torch.device("cpu")


def load_model():
    m = CRNN().to(device)
    if os.path.exists(WEIGHTS):
        m.load_state_dict(torch.load(WEIGHTS, map_location=device))
        print(f"Model loaded successfully from {WEIGHTS}!")
    else:
        print(f"WARNING: {WEIGHTS} not found. Using untrained model.")
    m.eval()
    return m


def decode_prediction(logits, beam_width=25, top_k=10):
    """CTC prefix beam search over softmaxed logits.

    Returns (text, confidence, length_ok). Prefers the best hypothesis with
    exactly 6 characters because every CAPTCHA in this set is 6 characters;
    confidence is the per-frame geometric mean probability of the chosen
    sequence, which is comparable across images.
    """
    logp = torch.log_softmax(logits[:, 0, :], dim=1).numpy()  # [T, C]
    beams = {(): (0.0, -np.inf)}  # prefix -> (log p ending blank, log p ending char)

    for t in range(logp.shape[0]):
        row = logp[t]
        top = np.argsort(row)[-top_k:]
        nxt = {}

        def get(prefix):
            return nxt.get(prefix, (-np.inf, -np.inf))

        for prefix, (p_blank, p_char) in beams.items():
            total = np.logaddexp(p_blank, p_char)
            p_b, p_c = get(prefix)
            nxt[prefix] = (np.logaddexp(p_b, total + row[0]), p_c)
            for cls in top:
                if cls == 0:
                    continue
                ch = IDX_TO_CHAR[int(cls)]
                if prefix and prefix[-1] == ch:
                    # repeat needs a blank in between; without one it collapses
                    p_b, p_c = get(prefix)
                    nxt[prefix] = (p_b, np.logaddexp(p_c, p_char + row[cls]))
                    longer = prefix + (ch,)
                    p_b, p_c = get(longer)
                    nxt[longer] = (p_b, np.logaddexp(p_c, p_blank + row[cls]))
                else:
                    longer = prefix + (ch,)
                    p_b, p_c = get(longer)
                    nxt[longer] = (p_b, np.logaddexp(p_c, total + row[cls]))

        beams = dict(
            sorted(nxt.items(), key=lambda kv: -np.logaddexp(kv[1][0], kv[1][1]))[:beam_width]
        )

    ranked = sorted(
        ((np.logaddexp(pb, pc), prefix) for prefix, (pb, pc) in beams.items()),
        reverse=True,
    )
    six = [prefix for _, prefix in ranked if len(prefix) == CODE_LENGTH]
    best = six[0] if six else ranked[0][1]
    score = next(score for score, prefix in ranked if prefix == best)
    confidence = float(np.exp(score / logp.shape[0]))
    return "".join(best), min(confidence, 1.0), bool(six)


model = load_model()


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    fd, temp_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    file.save(temp_path)

    try:
        img_array = preprocess_image(temp_path)
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            text, conf, length_ok = decode_prediction(logits)

        return jsonify({
            "text": text,
            "confidence": round(conf * 100, 2),
            "length_ok": length_ok,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == '__main__':
    app.run(port=5000)
