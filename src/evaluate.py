import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def evaluate_classification(y_true, y_pred, average='weighted'):
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average=average)

    metrics = {
        "Accuracy": accuracy,
        "F1_Score": f1
    }

    return metrics
