# evaluation/benchmark.py

import numpy as np

from metrics import classification_metrics

y_true = np.array([0, 1, 1, 0])

y_pred = np.array([0, 1, 0, 0])

accuracy, f1 = classification_metrics(
    y_true,
    y_pred
)

print("Accuracy:", accuracy)

print("F1 Score:", f1)