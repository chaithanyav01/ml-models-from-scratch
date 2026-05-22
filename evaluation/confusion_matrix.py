# evaluation/confusion_matrix.py

from sklearn.metrics import confusion_matrix

def generate_confusion_matrix(
    y_true,
    y_pred
):

    return confusion_matrix(
        y_true,
        y_pred
    )