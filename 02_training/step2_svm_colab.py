# =============================================================================
# STEP 2 - RBF-SVM training and evaluation (Google Colab)
# Input : /content/drive/MyDrive/bearing_svm/features.npz   (from step 1)
# Output: /content/drive/MyDrive/bearing_svm/step2/
#           step2_results.txt          everything printed below
#           step2_choice.json          chosen settings, used by step 4
#           bearing_feat_norm_new_q24_8.h   new normalization constants for the HLS IP
#
# Protocol (same split as the paper, so results compare with 96.15 %):
#   train = 0 hp + 1 hp recordings, validation = 2 hp, test = 3 hp
#   C and gamma: 10-fold cross-validation GROUPED BY RECORDING on the training set
#                (stratified; normal recordings split into 4 contiguous blocks)
#   reject threshold: 5 % of KNOWN validation (2 hp) windows rejected
#   z-scores: computed exactly as the hardware does (Q24.8 constants, Q8.8 output)
#
# Run each "# %%" block as one Colab cell, top to bottom.
# =============================================================================

# %% [1] Settings
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")

try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/bearing_svm"
except ImportError:                       # running outside Colab
    BASE = os.environ.get("BEARING_BASE", ".")
OUT = os.path.join(BASE, "step2"); os.makedirs(OUT, exist_ok=True)

USE_LOG = True          # True: log(1+x) on the 8 spectral features 8..15 (better unknown-fault detection,
                        #       needs one log unit in HLS); False: features exactly as the hardware has them now
N_FEAT = 16             # 16 = current hardware features; 18 adds the BPFI +/- f_r sidebands (step 2 said: drop)
C_GRID = [16, 64, 256]                          # C <= 256 keeps alpha inside int16 in hardware
G_GRID = [2.0 ** -k for k in (7, 6, 5, 4)]      # powers of two only: gamma*d2 becomes a shift in RTL
REJECT_Q = 0.05                                 # fraction of known validation windows the threshold rejects
SEEDS = [0, 1, 2, 3, 4]
CLS = ["Normal", "Inner", "Outer", "Ball"]

log_lines = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log_lines.append(s)

# %% [2] Load features and build hardware-exact z-scores
d = np.load(os.path.join(BASE, "features.npz"))
F, y, rec, load, size, widx = d["F"][:, :N_FEAT].copy(), d["y"], d["rec"], d["load"], d["size"], d["widx"]
names = [str(n) for n in d["feat_names"][:N_FEAT]]
if USE_LOG:
    F[:, 8:16] = np.log1p(F[:, 8:16])
    names = names[:8] + [f"log1p({n})" for n in names[8:16]] + names[16:]

TR, VA, TE = load <= 1, load == 2, load == 3

def norm_consts(Ftrain):
    """Q24.8 integers, exactly what goes into the HLS ROM."""
    return np.round(Ftrain.mean(0) * 256).astype(np.int64), np.round(Ftrain.std(0) * 256).astype(np.int64)

def zq(Fm, mu_q, sd_q):
    """HLS NORM_LOOP: (f - mu) / (sd + 2^-8), round half up to Q8.8, saturate."""
    z = (Fm - mu_q / 256.0) / (sd_q / 256.0 + 1 / 256)
    return np.clip(np.floor(z * 256 + 0.5), -32768, 32767) / 256.0

# CV groups: one group per recording. Normal recordings are 2-4x longer and there are
# only 2 of them in the training set, so each is split into 4 contiguous blocks
# (otherwise a fold can hold out every normal recording and train with no normal data).
groups = rec * 10
for r in np.unique(rec[y == 0]):
    m = rec == r
    groups[m] = r * 10 + np.minimum(widx[m] * 4 // (widx[m].max() + 1), 3)

MU_Q, SD_Q = norm_consts(F[TR])
Z = zq(F, MU_Q, SD_Q)
say(f"features: {N_FEAT}, log on spectral: {USE_LOG}")
say(f"windows: train {TR.sum()}  val {VA.sum()}  test {TE.sum()}   z range {Z.min():.2f}..{Z.max():.2f}")

# %% [3] Tune C and gamma: 10-fold CV grouped by recording (training set only)
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV

gs = GridSearchCV(SVC(kernel="rbf"), {"C": C_GRID, "gamma": G_GRID},
                  cv=StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0),
                  scoring="accuracy", n_jobs=-1)
gs.fit(Z[TR], y[TR], groups=groups[TR])
rows = []
for p, s, sdv in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"], gs.cv_results_["std_test_score"]):
    nsv = SVC(kernel="rbf", **p).fit(Z[TR], y[TR]).n_support_.sum()
    rows.append((p["C"], p["gamma"], s, sdv, nsv))
say("\nGrouped 10-fold CV (train = 0/1 hp):   C    gamma     CV acc        nSV")
for C, g, s, sdv, nsv in rows:
    say(f"                                    {C:>4}  1/{int(1/g):<4}  {100*s:6.2f} +/- {100*sdv:4.2f} %  {nsv:>4}")
best = max(r[2] for r in rows)
C_BEST, G_BEST, CV_BEST, _, NSV_BEST = min((r for r in rows if r[2] >= best - 0.005), key=lambda r: r[4])
say(f"chosen (fewest SVs within 0.5 % of best CV): C={C_BEST}, gamma=1/{int(1/G_BEST)}, CV {100*CV_BEST:.2f} %, nSV {NSV_BEST}")

# %% [4] Main result on 3 hp: RBF-SVM vs dense NN (same features, same split)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
from scipy.stats import binomtest

svm = SVC(kernel="rbf", C=C_BEST, gamma=G_BEST).fit(Z[TR], y[TR])
ps = svm.predict(Z[TE])

def summary(tag, yt, yp):
    cm = confusion_matrix(yt, yp, labels=range(4)); r = cm.diagonal() / cm.sum(1)
    say(f"{tag}: acc {100*np.mean(yt==yp):.2f} %  balanced {100*balanced_accuracy_score(yt, yp):.2f} %  "
        f"recall N/I/O/B {' / '.join(f'{v:.3f}' for v in r)}  faulty->normal {cm[1:,0].sum()}")
    return cm

say("\n=== 3 hp test ===")
say(str(summary("RBF-SVM", y[TE], ps)))
nn_acc, nn_pred = [], []
for s in SEEDS:
    p = MLPClassifier((64, 32), activation="relu", max_iter=800, random_state=s).fit(Z[TR], y[TR]).predict(Z[TE])
    nn_acc.append(np.mean(p == y[TE])); nn_pred.append(p)
say(f"Dense NN 16-64-32-4 (float, 5 seeds): {100*np.mean(nn_acc):.2f} +/- {100*np.std(nn_acc):.2f} %")
pm = nn_pred[int(np.argsort(nn_acc)[2])]
summary("Dense NN (median seed)", y[TE], pm)
a_ok, b_ok = ps == y[TE], pm == y[TE]
n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
say(f"McNemar SVM vs NN: SVM-only correct {n01}, NN-only correct {n10}, "
    f"p = {binomtest(min(n01, n10), n01 + n10).pvalue if n01 + n10 else 1:.3g}")

say("\nPer-recording SVM accuracy (3 hp):")
for r in np.unique(rec[TE]):
    m = rec[TE] == r
    say(f"  {r:>4} {CLS[y[TE][m][0]]:<6} {size[TE][m][0]:>2} mil: {100*np.mean(ps[m]==y[TE][m]):6.1f} %")

# %% [5] Leave-one-load-out (train on 3 loads, test on the 4th; same C, gamma)
say("\n=== Leave-one-load-out ===")
lolo = []
for L in range(4):
    tr = load != L
    mq, sq = norm_consts(F[tr]); ZL = zq(F, mq, sq)
    a = np.mean(SVC(kernel="rbf", C=C_BEST, gamma=G_BEST).fit(ZL[tr], y[tr]).predict(ZL[load == L]) == y[load == L])
    lolo.append(a); say(f"  test {L} hp: {100*a:.2f} %")
say(f"  mean {100*np.mean(lolo):.2f} +/- {100*np.std(lolo):.2f} %")

# %% [6] Unknown-fault test (the novelty): leave one class out
from sklearn.metrics import roc_auc_score

def max_k(model, X):
    sv = model.support_vectors_
    d2 = (X ** 2).sum(1)[:, None] + (sv ** 2).sum(1)[None, :] - 2 * X @ sv.T
    return np.exp(-model.gamma * np.maximum(d2, 0)).max(1)

say("\n=== Unknown-fault test: train 0/1 hp without class u, threshold on 2 hp, test 3 hp ===")
say("AUROC: 1.0 = unknown windows perfectly separated from known ones, 0.5 = chance")
open_set = {}
for u in range(4):
    kn = y != u
    tr, va = TR & kn, VA & kn
    mq, sq = norm_consts(F[tr]); Zu = zq(F, mq, sq)
    m = SVC(kernel="rbf", C=C_BEST, gamma=G_BEST).fit(Zu[tr], y[tr])
    thr = np.quantile(max_k(m, Zu[va]), REJECT_Q)
    k, p = max_k(m, Zu[TE]), m.predict(Zu[TE])
    unk = y[TE] == u; rej = k < thr
    nn = MLPClassifier((64, 32), max_iter=800, random_state=0).fit(Zu[tr], y[tr])
    auc_nn = roc_auc_score(unk, -nn.predict_proba(Zu[TE]).max(1))
    r = dict(auc=roc_auc_score(unk, -k), auc_nn_softmax=auc_nn, unknown_rejected=rej[unk].mean(),
             known_rejected=rej[~unk].mean(), known_acc=np.mean(p[~unk & ~rej] == y[TE][~unk & ~rej]))
    open_set[CLS[u]] = r
    say(f"  unknown={CLS[u]:<6} AUROC max-K {r['auc']:.3f} (NN softmax {auc_nn:.3f})  unknown rejected {100*r['unknown_rejected']:5.1f} %  "
        f"known rejected {100*r['known_rejected']:4.1f} %  known acc {100*r['known_acc']:.2f} %")

# %% [7] Save results, the chosen settings and the new HLS normalization header
open(os.path.join(OUT, "step2_results.txt"), "w").write("\n".join(log_lines) + "\n")
json.dump(dict(use_log=USE_LOG, n_feat=N_FEAT, C=C_BEST, gamma=G_BEST, gamma_shift=int(round(-np.log2(G_BEST))),
               cv=CV_BEST, nsv=int(NSV_BEST), test_acc=float(np.mean(ps == y[TE])),
               nn_acc_mean=float(np.mean(nn_acc)), lolo=[float(v) for v in lolo], open_set=open_set,
               mu_q248=MU_Q.tolist(), sd_q248=SD_Q.tolist(), feat_names=names),
          open(os.path.join(OUT, "step2_choice.json"), "w"), indent=1, default=float)
with open(os.path.join(OUT, "bearing_feat_norm_new_q24_8.h"), "w") as f:
    f.write("// Feature normalization (Q24.8) from the training set (0/1 hp) - generated by step 2\n")
    f.write(f"// log1p applied to features 8..15 before normalization: {USE_LOG}\n")
    f.write("#pragma once\n#include <ap_int.h>\n")
    f.write("static const ap_int<32> feat_mean_wide_q248[%d] = {%s};\n" % (N_FEAT, ", ".join(map(str, MU_Q))))
    f.write("static const ap_int<32> feat_std_wide_q248[%d] = {%s};\n" % (N_FEAT, ", ".join(map(str, SD_Q))))
say(f"\nsaved to {OUT}")
