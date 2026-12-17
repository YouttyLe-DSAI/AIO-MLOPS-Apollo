"""Ask the running Triton what is in a picture: python3 predict.py picture.png [--url localhost:8000]"""

import argparse

import numpy as np
import tritonclient.http as triton
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN, STD = np.array([0.4914, 0.4822, 0.4465]), np.array([0.2470, 0.2435, 0.2616])  # same as in training

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("image")
ap.add_argument("--url", default="localhost:8000")
args = ap.parse_args()

picture = np.asarray(Image.open(args.image).convert("RGB").resize((32, 32)), dtype=np.float32) / 255
x = ((picture - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)  # [1, 3, 32, 32]
tensor = triton.InferInput("input", list(x.shape), "FP32")
tensor.set_data_from_numpy(x)
logits = triton.InferenceServerClient(url=args.url).infer("cifar10_classifier", [tensor]).as_numpy("logits")[0]
p = np.exp(logits - logits.max())
p /= p.sum()
for i in p.argsort()[::-1][:3]:
    print(f"{CLASSES[i]:11} {p[i]:6.1%}")
