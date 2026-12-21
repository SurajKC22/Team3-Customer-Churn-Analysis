"""
Team 3 - Customer Churn Analysis | Stage 3 Predictive Modelling
Re-trains the ANN exactly as in ANN_Churn_Model.ipynb (same data, settings and seed)
and saves the trained model so it can be loaded and reused without retraining.

Run from the Predictive_Modelling folder:  python train_and_save_ann.py
Output: ann_churn_model.pkl  (trained MLPClassifier + chosen decision cut-off)

Load it later:
    import joblib
    saved = joblib.load("ann_churn_model.pkl")
    model, cutoff = saved["model"], saved["threshold"]
    churn_prob = model.predict_proba(X_new)[:, 1]
    will_churn = (churn_prob >= cutoff).astype(int)
"""
import os, copy, warnings, json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, log_loss, confusion_matrix)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
np.random.seed(SEED)
FILES = ["X_train_scaled_v2.csv", "X_test_scaled_v2.csv", "y_train_v2.csv", "y_test_v2.csv"]
candidates = ["../Data_Preparation/Final_Files_Both_version", "."]
DATA_DIR = next(d for d in candidates if all(os.path.exists(os.path.join(d, f)) for f in FILES))

X_train_full = pd.read_csv(os.path.join(DATA_DIR, "X_train_scaled_v2.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test_scaled_v2.csv"))
y_train_full = pd.read_csv(os.path.join(DATA_DIR, "y_train_v2.csv"))["Churn"]
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test_v2.csv"))["Churn"]

# Validation set for early stopping and the cut-off (the test set is never used for decisions)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=SEED, stratify=y_train_full)

# ANN: 10 inputs -> 16 ReLU -> 8 ReLU -> 1 sigmoid output (churn probability), Adam optimiser
ann = MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", alpha=0.001,
                    learning_rate_init=0.001, batch_size=64,
                    max_iter=1, warm_start=True, random_state=SEED)
best_loss, best_model, best_epoch, patience, wait = np.inf, None, 0, 15, 0
for epoch in range(1, 201):
    ann.fit(X_tr, y_tr)
    v = log_loss(y_val, ann.predict_proba(X_val)[:, 1])
    if v < best_loss - 1e-4:
        best_loss, best_model, best_epoch, wait = v, copy.deepcopy(ann), epoch, 0
    else:
        wait += 1
        if wait >= patience:
            break
ann = best_model

# Decision cut-off that maximises F1 on the validation set
probs_val = ann.predict_proba(X_val)[:, 1]
grid = np.arange(0.10, 0.91, 0.01)
thr = float(grid[int(np.argmax([f1_score(y_val, (probs_val >= t).astype(int)) for t in grid]))])

p = ann.predict_proba(X_test)[:, 1]
yhat = (p >= thr).astype(int)
metrics = {"best_epoch": best_epoch, "best_val_loss": round(best_loss, 4), "threshold": round(thr, 2),
           "accuracy": round(accuracy_score(y_test, yhat), 3), "precision": round(precision_score(y_test, yhat), 3),
           "recall": round(recall_score(y_test, yhat), 3), "f1": round(f1_score(y_test, yhat), 3),
           "roc_auc": round(roc_auc_score(y_test, p), 3),
           "confusion_matrix": confusion_matrix(y_test, yhat).tolist()}
print(json.dumps(metrics, indent=2))

joblib.dump({"model": ann, "threshold": thr, "features": list(X_train_full.columns),
             "test_metrics": metrics}, "ann_churn_model.pkl")
print("Saved ann_churn_model.pkl")
