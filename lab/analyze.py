"""Run from the repository root with Python and NumPy."""
import json
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
x = np.load("my_array.npy")
labels = np.load("my_labels.npy")
x = x / np.linalg.norm(x, axis=1, keepdims=True)
x.astype("<f4").tofile(out / "vectors.bin")
(out / "labels.json").write_text(json.dumps(labels.tolist()))

similarity = x @ x.T
np.fill_diagonal(similarity, -np.inf)
nearest = similarity.argmax(axis=1)
distances = 1 - similarity.max(axis=1)
matrix = np.bincount(2 * labels + labels[nearest], minlength=4).reshape(2, 2)
print("Rows: actual, columns: predicted (real, mask)")
print(matrix)
print("Near matches:", (distances < 1e-6).sum())
print("Median distance:", np.median(distances))
counts, edges = np.histogram(distances.clip(min=0), bins=20, range=(0, 0.05))
(out / "histogram.json").write_text(json.dumps(counts.tolist()))
