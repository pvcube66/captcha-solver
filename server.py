from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import tempfile

import torch

from train_ctc import CRNN, preprocess_image
from decoder import decode_prediction

app = Flask(__name__)
CORS(app)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_captcha_ddddocr.pt")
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
