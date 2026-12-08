import os
import cv2
import numpy as np
import torch
import torch.nn as nn

CHARSET = "12345678ABCDEFHJKLNPRSTUVXYZabcdefhijknprstuvxyz"
NUM_CLASSES = len(CHARSET)          # 54 real chars
IMG_WIDTH = 160
IMG_HEIGHT = 40

CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARSET)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(CHARSET)}
IDX_TO_CHAR[0] = ""                                            # CTC blank

DEVICE = torch.device("cpu")


def preprocess_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {image_path}")
    if img.ndim == 3 and img.shape[2] == 4:
        gray = img[:, :, 3]
    elif img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = cv2.resize(gray, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    if img.ndim == 3 and img.shape[2] == 4:
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    return (binary.astype(np.float32) / 255.0)[np.newaxis, :, :]  # 1 x H x W


class CRNN(nn.Module):
    def __init__(self, num_classes: int = len(CHARSET) + 1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, padding=0), nn.ReLU(True),
        )
        self.rnn_lstm = nn.LSTM(512, 256, bidirectional=True, batch_first=True)
        self.rnn_fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)                                        # B x 512 x 1 x W'
        x = x.squeeze(2)                                       # B x 512 x W'
        x = x.transpose(1, 2)                                  # B x W' x 512
        x, _ = self.rnn_lstm(x)                                # B x W' x 512
        x = self.rnn_fc(x)                                     # B x W' x num_classes
        x = x.transpose(0, 1)                                  # W' x B x num_classes (CTC layout)
        return x
