from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import os

from train_ctc import CRNN, IDX_TO_CHAR, preprocess_image, IMG_WIDTH, IMG_HEIGHT

app = Flask(__name__)
CORS(app)

device = torch.device("cpu")
model = CRNN().to(device)
WEIGHTS = "best_captcha_ddddocr.pt"
if os.path.exists(WEIGHTS):
    model.load_state_dict(torch.load(WEIGHTS, map_location=device))
    print(f"Model loaded successfully from {WEIGHTS}!")
else:
    print(f"WARNING: {WEIGHTS} not found. Using untrained model.")
model.eval()


def decode_prediction(log_probs):
    # log_probs: [T, B, C]
    preds = torch.argmax(log_probs, dim=2).permute(1, 0)[0]  # [T]
    decoded = []
    prev = -1
    confidence = 1.0

    for t, idx in enumerate(preds):
        if len(decoded) >= 6:
            break
        idx_val = idx.item()
        if idx_val != 0 and idx_val != prev:
            decoded.append(IDX_TO_CHAR[idx_val])
            prob = torch.exp(log_probs[t, 0, idx_val]).item()
            confidence = min(confidence, prob)
        prev = idx_val

    return "".join(decoded), confidence


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    temp_path = "temp_upload.png"
    file.save(temp_path)

    try:
        img_array = preprocess_image(temp_path)
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).to(device)

        with torch.no_grad():
            log_probs = model(img_tensor)
            text, conf = decode_prediction(log_probs)

        return jsonify({
            "text": text,
            "confidence": round(conf * 100, 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == '__main__':
    app.run(port=5000)
