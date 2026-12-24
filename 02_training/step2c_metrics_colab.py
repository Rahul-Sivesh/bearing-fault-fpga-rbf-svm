# =============================================================================
# STEP 2c - Full metrics for the locked step 2 model (paste as ONE Colab cell)
#   Training / validation / test accuracy, precision, recall, F1, Jaccard, Youden's J
#   per class + macro + weighted, for the RBF-SVM and the dense NN baseline,
#   plus the same metrics for UNKNOWN detection on the 24 unseen recordings.
# Needs: features.npz (step 1) and unknown_features.npz (step 2b) in MyDrive/bearing_svm
# Output: MyDrive/bearing_svm/step2/metrics_*.csv and metrics_report.txt
# =============================================================================
import os, numpy as np, pandas as pd, warnings
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, jaccard_score,
                             confusion_matrix, balanced_accuracy_score, roc_auc_score)
warnings.filterwarnings("ignore")

try:
    from google.colab import drive; drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/bearing_svm"
except ImportError:
    BASE = os.environ.get("BEARING_BASE", ".")
OUT = os.path.join(BASE, "step2"); os.makedirs(OUT, exist_ok=True)
CLS = ["Normal", "Inner", "Outer", "Ball"]

# ---- locked step 2 setup: log1p on 8..15, hardware z-scores, C=256, gamma=1/64
d = np.load(os.path.join(BASE, "features.npz"))
F, y, load = d["F"][:, :16].copy(), d["y"], d["load"]
F[:, 8:16] = np.log1p(F[:, 8:16])
TR, VA, TE = load <= 1, load == 2, load == 3
MU, SD = np.round(F[TR].mean(0) * 256) / 256, np.round(F[TR].std(0) * 256) / 256
zq = lambda A: np.clip(np.floor((A - MU) / (SD + 1 / 256) * 256 + 0.5), -32768, 32767) / 256
Z = zq(F)

svm = SVC(kernel="rbf", C=256, gamma=1 / 64).fit(Z[TR], y[TR])
nn = MLPClassifier((64, 32), activation="relu", max_iter=800, random_state=0).fit(Z[TR], y[TR])
SPLITS = {"Training (0+1 hp)": TR, "Validation (2 hp)": VA, "Test (3 hp)": TE}


def youden_per_class(cm):
    """Youden's J = sensitivity + specificity - 1, one-vs-rest for each class."""
    out = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = cm.sum() - tp - fn - fp
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        out.append(sens + spec - 1)
    return np.array(out)


def metrics(yt, yp):
    cm = confusion_matrix(yt, yp, labels=range(4))
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=range(4), zero_division=0)
    j = jaccard_score(yt, yp, labels=range(4), average=None, zero_division=0)
    yj = youden_per_class(cm)
    w = s / s.sum()
    per_class = pd.DataFrame({"Precision": p, "Recall": r, "F1": f, "Jaccard": j, "Youden J": yj, "Support": s}, index=CLS)
    summary = {"Accuracy": accuracy_score(yt, yp), "Balanced acc": balanced_accuracy_score(yt, yp),
               "Precision (macro)": p.mean(), "Recall (macro)": r.mean(), "F1 (macro)": f.mean(),
               "Jaccard (macro)": j.mean(), "Youden J (macro)": yj.mean(),
               "Precision (weighted)": (p * w).sum(), "Recall (weighted)": (r * w).sum(),
               "F1 (weighted)": (f * w).sum(), "Jaccard (weighted)": (j * w).sum(), "Youden J (weighted)": (yj * w).sum()}
    return summary, per_class, cm


lines = []
def say(s=""): print(s); lines.append(str(s))
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

rows = []
for mname, model in [("RBF-SVM", svm), ("Dense NN 16-64-32-4", nn)]:
    for sname, m in SPLITS.items():
        summ, per, cm = metrics(y[m], model.predict(Z[m]))
        rows.append({"Model": mname, "Split": sname, **summ})
        if sname.startswith("Test") or (mname == "RBF-SVM"):
            say(f"\n=== {mname} - {sname} ===")
            say(per.to_string())
            say("confusion matrix (rows = true, cols = predicted; N/I/O/B):")
            say(cm)
            per.to_csv(os.path.join(OUT, f"metrics_perclass_{mname.split()[0]}_{sname.split()[0]}.csv"))

summary = pd.DataFrame(rows).set_index(["Model", "Split"])
say("\n=== SUMMARY (all values 0-1) ===")
say(summary.T.to_string())
summary.to_csv(os.path.join(OUT, "metrics_summary.csv"))

# ---- UNKNOWN detection on the 24 unseen recordings (binary: unknown = positive)
up = os.path.join(OUT, "unknown_features.npz")
if os.path.exists(up):
    U = np.load(up); FU = U["F"].copy(); FU[:, 8:16] = np.log1p(FU[:, 8:16]); ZU = zq(FU)

    def max_k(X):
        sv = svm.support_vectors_
        d2 = (X ** 2).sum(1)[:, None] + (sv ** 2).sum(1)[None, :] - 2 * X @ sv.T
        return np.exp(-svm.gamma * np.maximum(d2, 0)).max(1)

    thr_svm = np.quantile(max_k(Z[VA]), 0.05)
    thr_nn = np.quantile(nn.predict_proba(Z[VA]).max(1), 0.05)
    truth = np.r_[np.zeros(TE.sum(), int), np.ones(len(ZU), int)]          # known 3 hp test vs unseen
    rows_u = []
    for name, score, thr in [("RBF-SVM max-K", np.r_[max_k(Z[TE]), max_k(ZU)], thr_svm),
                             ("Dense NN softmax", np.r_[nn.predict_proba(Z[TE]).max(1), nn.predict_proba(ZU).max(1)], thr_nn)]:
        pred = (score < thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        sens, spec = tp / (tp + fn), tn / (tn + fp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rows_u.append({"Detector": name, "Accuracy": (tp + tn) / len(truth), "Precision": prec, "Recall (unknown caught)": sens,
                       "Specificity (known kept)": spec, "F1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0,
                       "Jaccard": tp / (tp + fp + fn), "Youden J": sens + spec - 1, "AUROC": roc_auc_score(truth, -score),
                       "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    U_df = pd.DataFrame(rows_u).set_index("Detector")
    say("\n=== UNKNOWN DETECTION: known 3 hp test windows vs 24 unseen recordings ===")
    say(U_df.T.to_string())
    U_df.to_csv(os.path.join(OUT, "metrics_unknown.csv"))
else:
    say("\n(unknown_features.npz not found - run step 2b first for the unknown-detection metrics)")

open(os.path.join(OUT, "metrics_report.txt"), "w").write("\n".join(lines) + "\n")
print("\nsaved metrics_summary.csv, metrics_unknown.csv, per-class CSVs and metrics_report.txt to", OUT)
