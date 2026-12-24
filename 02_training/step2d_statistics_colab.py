# =============================================================================
# STEP 2d - Statistical tests (paste as ONE Colab cell)
# Needs features.npz (step 1) and step2/unknown_features.npz (step 2b) in MyDrive/bearing_svm
# Output: MyDrive/bearing_svm/step2/statistics_report.txt (+ CSV tables)
#
# Windows from one recording overlap by 50 % and are NOT independent, so every test
# that assumes independent samples uses recordings or CV folds as the unit.
#   1 Shapiro-Wilk        normality of fold accuracies (why non-parametric tests)
#   2 Friedman + Nemenyi  5 classifiers over the same 10 grouped CV folds (critical difference)
#   3 Wilcoxon + Holm     RBF-SVM vs each other classifier, paired by fold
#   4 McNemar (exact)     RBF-SVM vs dense NN on the same 3 hp test windows
#   5 Cochran's Q         all 5 classifiers on the same 3 hp test windows
#   6 Mann-Whitney U      max-K (SVM) / softmax (NN): known vs unseen faults, per recording and per window
#   7 Kruskal-Wallis      each feature across the 4 classes, per recording (epsilon^2 effect size)
#   8 Bootstrap CIs       accuracy, F1, AUROCs and AUROC difference, resampling RECORDINGS
# =============================================================================
import os, numpy as np, pandas as pd, warnings
from scipy import stats
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
warnings.filterwarnings("ignore")

try:
    from google.colab import drive; drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/bearing_svm"
except ImportError:
    BASE = os.environ.get("BEARING_BASE", ".")
OUT = os.path.join(BASE, "step2"); os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05
lines = []
def say(s=""): print(s); lines.append(str(s))
def fmt_p(p): return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"

# ---- data, locked preprocessing (log1p on 8..15, hardware z-scores fitted on the training part)
d = np.load(os.path.join(BASE, "features.npz"))
F, y, rec, load, widx = d["F"][:, :16].copy(), d["y"], d["rec"], d["load"], d["widx"]
names = [str(n) for n in d["feat_names"][:16]]
F[:, 8:16] = np.log1p(F[:, 8:16])
TR, VA, TE = load <= 1, load == 2, load == 3

def zfit(mask):
    mu, sd = np.round(F[mask].mean(0) * 256) / 256, np.round(F[mask].std(0) * 256) / 256
    return lambda A: np.clip(np.floor((A - mu) / (sd + 1 / 256) * 256 + 0.5), -32768, 32767) / 256

MODELS = {
    "RBF-SVM":       lambda: SVC(kernel="rbf", C=256, gamma=1 / 64),
    "Linear SVM":    lambda: SVC(kernel="linear", C=1),
    "Dense NN":      lambda: MLPClassifier((64, 32), max_iter=800, random_state=0),
    "kNN (k=5)":     lambda: KNeighborsClassifier(5),
    "Random Forest": lambda: RandomForestClassifier(200, random_state=0, n_jobs=-1),
}
K = len(MODELS)

# ---- grouped CV folds over ALL 40 recordings (normal recordings split into 4 contiguous blocks)
groups = rec * 10
for r in np.unique(rec[y == 0]):
    m = rec == r
    groups[m] = r * 10 + np.minimum(widx[m] * 4 // (widx[m].max() + 1), 3)
folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(F, y, groups))

say("=" * 90); say("TESTS 1-3: classifier comparison over 10 grouped CV folds (all loads)"); say("=" * 90)
acc = np.zeros((len(folds), K))
for i, (a, b) in enumerate(folds):
    tr = np.zeros(len(y), bool); tr[a] = True
    zq = zfit(tr); Z = zq(F)
    for j, mk in enumerate(MODELS.values()):
        acc[i, j] = accuracy_score(y[b], mk().fit(Z[a], y[a]).predict(Z[b]))
fold_df = pd.DataFrame(acc, columns=MODELS.keys()); fold_df.index.name = "fold"
fold_df.to_csv(os.path.join(OUT, "stats_fold_accuracies.csv"))
say(fold_df.describe().loc[["mean", "std", "min", "max"]].to_string(float_format=lambda v: f"{v:.4f}"))

say("\n[1] Shapiro-Wilk normality of fold accuracies (p < 0.05 -> not normal -> non-parametric tests)")
for j, n in enumerate(MODELS):
    v = acc[:, j]
    if np.ptp(v) == 0: say(f"    {n:<14} all folds equal - normality test not applicable"); continue
    w, p = stats.shapiro(v); say(f"    {n:<14} W = {w:.3f}  p = {fmt_p(p)}  {'NOT normal' if p < ALPHA else 'normal'}")

say("\n[2] Friedman test (H0: all classifiers perform the same)")
chi, p = stats.friedmanchisquare(*[acc[:, j] for j in range(K)])
ranks = np.array([stats.rankdata(-row) for row in acc])           # rank 1 = best in that fold
mean_rank = ranks.mean(0)
say(f"    chi^2 = {chi:.3f}, df = {K-1}, p = {fmt_p(p)}  -> {'differences exist' if p < ALPHA else 'no significant difference'}")
for n, r in sorted(zip(MODELS, mean_rank), key=lambda t: t[1]): say(f"    mean rank {r:.2f}  {n}")
q_alpha = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}[K]       # Nemenyi, alpha 0.05 (Demsar 2006)
CD = q_alpha * np.sqrt(K * (K + 1) / (6 * len(folds)))
say(f"    Nemenyi critical difference CD = {CD:.3f}  (two models differ if their mean ranks differ by more)")
names_m = list(MODELS)
for i in range(K):
    for j in range(i + 1, K):
        dr = abs(mean_rank[i] - mean_rank[j])
        if dr > CD: say(f"      significant: {names_m[i]} vs {names_m[j]} (rank diff {dr:.2f})")

say("\n[3] Wilcoxon signed-rank, RBF-SVM vs each classifier (paired by fold), Holm-corrected")
pv, res = [], []
for j, n in enumerate(names_m[1:], start=1):
    diff = acc[:, 0] - acc[:, j]
    if np.all(diff == 0): res.append((n, np.nan, 1.0, 0.0)); pv.append(1.0); continue
    w, p = stats.wilcoxon(acc[:, 0], acc[:, j], zero_method="zsplit")
    res.append((n, w, p, np.median(diff))); pv.append(p)
order = np.argsort(pv); holm = np.empty(len(pv)); run = 0
for rank, idx in enumerate(order):
    run = max(run, min(1.0, pv[idx] * (len(pv) - rank))); holm[idx] = run
for (n, w, p, md), ph in zip(res, holm):
    say(f"    vs {n:<14} W = {w if not np.isnan(w) else '-'}  p = {fmt_p(p)}  Holm p = {fmt_p(ph)}  "
        f"median diff {100*md:+.2f} pts  {'significant' if ph < ALPHA else 'n.s.'}")

say("\n" + "=" * 90); say("TESTS 4-5: paired comparison on the 3 hp test windows (train 0/1 hp)"); say("=" * 90)
zq = zfit(TR); Z = zq(F)
pred = {n: mk().fit(Z[TR], y[TR]).predict(Z[TE]) for n, mk in MODELS.items()}
correct = np.column_stack([pred[n] == y[TE] for n in names_m]).astype(int)
for n in names_m: say(f"    {n:<14} test accuracy {100*correct[:, names_m.index(n)].mean():.2f} %")

say("\n[4] McNemar exact test, RBF-SVM vs Dense NN")
a, b = correct[:, 0], correct[:, names_m.index("Dense NN")]
n01, n10 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
say(f"    SVM right & NN wrong: {n01}   NN right & SVM wrong: {n10}   p = {fmt_p(p)}  {'significant' if p < ALPHA else 'n.s.'}")

say("\n[5] Cochran's Q, all 5 classifiers on the same windows (H0: same error rate)")
k_, n_ = correct.shape[1], correct.shape[0]
Gj, Li = correct.sum(0), correct.sum(1)
Q = (k_ - 1) * (k_ * np.sum(Gj ** 2) - Gj.sum() ** 2) / (k_ * Li.sum() - np.sum(Li ** 2))
pq = stats.chi2.sf(Q, k_ - 1)
say(f"    Q = {Q:.2f}, df = {k_-1}, p = {fmt_p(pq)}  {'differences exist' if pq < ALPHA else 'no significant difference'}")
say("    (windows overlap, so treat this p-value as optimistic; tests 2-3 are the reliable comparison)")

say("\n" + "=" * 90); say("TEST 6: unknown-fault scores, known 3 hp test vs 24 unseen recordings"); say("=" * 90)
svm = SVC(kernel="rbf", C=256, gamma=1 / 64).fit(Z[TR], y[TR])
nn = MLPClassifier((64, 32), max_iter=800, random_state=0).fit(Z[TR], y[TR])
def max_k(X):
    sv = svm.support_vectors_
    d2 = (X ** 2).sum(1)[:, None] + (sv ** 2).sum(1)[None, :] - 2 * X @ sv.T
    return np.exp(-svm.gamma * np.maximum(d2, 0)).max(1)
up = os.path.join(OUT, "unknown_features.npz")
have_unknown = os.path.exists(up)
if have_unknown:
    U = np.load(up); FU = U["F"].copy(); FU[:, 8:16] = np.log1p(FU[:, 8:16]); ZU = zq(FU)
    scores = {"RBF-SVM max-K": (max_k(Z[TE]), max_k(ZU)),
              "Dense NN softmax": (nn.predict_proba(Z[TE]).max(1), nn.predict_proba(ZU).max(1))}
    for name, (sk, su) in scores.items():
        # per recording (independent units): median score of each recording
        rk = np.array([np.median(sk[rec[TE] == r]) for r in np.unique(rec[TE])])
        ru = np.array([np.median(su[U["rec"] == r]) for r in np.unique(U["rec"])])
        u1, p1 = stats.mannwhitneyu(rk, ru, alternative="greater")
        rb1 = 2 * u1 / (len(rk) * len(ru)) - 1                     # rank-biserial effect size
        u2, p2 = stats.mannwhitneyu(sk, su, alternative="greater")
        rb2 = 2 * u2 / (len(sk) * len(su)) - 1
        say(f"[6] {name}: H1 = known windows score HIGHER than unseen")
        say(f"    per recording (10 known vs 24 unseen): U = {u1:.0f}, p = {fmt_p(p1)}, rank-biserial r = {rb1:.3f}")
        say(f"    per window  ({len(sk)} vs {len(su)}): U = {u2:.0f}, p = {fmt_p(p2)}, r = {rb2:.3f}  (= 2*AUROC - 1; p optimistic)")
else:
    say("    unknown_features.npz not found - run step 2b first")

say("\n" + "=" * 90); say("TEST 7: Kruskal-Wallis, each feature across the 4 classes (40 recordings, median per recording)"); say("=" * 90)
recs = np.unique(rec)
med = np.array([np.median(F[rec == r], 0) for r in recs]); lab = np.array([y[rec == r][0] for r in recs])
kw = []
for j, n in enumerate(names):
    h, p = stats.kruskal(*[med[lab == c, j] for c in range(4)])
    eps2 = (h - 4 + 1) / (len(recs) - 4)                           # epsilon^2 effect size
    kw.append((n, h, p, eps2))
kw_df = pd.DataFrame(kw, columns=["feature", "H", "p", "epsilon2"]).sort_values("H", ascending=False)
kw_df.to_csv(os.path.join(OUT, "stats_kruskal_features.csv"), index=False)
for n, h, p, e in kw_df.itertuples(index=False):
    say(f"    {n:<22} H = {h:6.2f}  p = {fmt_p(p)}  eps^2 = {e:.3f}  {'*' if p < ALPHA else ''}")

say("\n" + "=" * 90); say("TEST 8: bootstrap 95 % confidence intervals (2,000 resamples of RECORDINGS, stratified by class)"); say("=" * 90)
rng = np.random.default_rng(0)
te_recs = np.unique(rec[TE]); ps = pred["RBF-SVM"]; pn = pred["Dense NN"]
B = 2000; boot = {"SVM acc": [], "SVM F1": [], "NN acc": [], "SVM-NN acc": []}
if have_unknown:
    boot.update({"AUROC SVM": [], "AUROC NN": [], "AUROC SVM-NN": []})
    un_recs = np.unique(U["rec"]); (sk, su), (nk, nu) = scores["RBF-SVM max-K"], scores["Dense NN softmax"]
for _ in range(B):
    # stratified: resample recordings WITHIN each class, so every resample keeps all 4 classes
    rs = np.concatenate([rng.choice(te_recs[np.isin(te_recs, rec[TE][y[TE] == c])],
                                    np.isin(te_recs, rec[TE][y[TE] == c]).sum(), replace=True) for c in range(4)])
    idx = np.concatenate([np.where(rec[TE] == r)[0] for r in rs])
    yt = y[TE][idx]
    boot["SVM acc"].append(np.mean(ps[idx] == yt)); boot["NN acc"].append(np.mean(pn[idx] == yt))
    boot["SVM F1"].append(f1_score(yt, ps[idx], labels=range(4), average="macro", zero_division=0))
    boot["SVM-NN acc"].append(boot["SVM acc"][-1] - boot["NN acc"][-1])
    if have_unknown:
        ru = rng.choice(un_recs, len(un_recs), replace=True)
        iu = np.concatenate([np.where(U["rec"] == r)[0] for r in ru])
        t = np.r_[np.zeros(len(idx)), np.ones(len(iu))]
        a1 = roc_auc_score(t, -np.r_[sk[idx], su[iu]]); a2 = roc_auc_score(t, -np.r_[nk[idx], nu[iu]])
        boot["AUROC SVM"].append(a1); boot["AUROC NN"].append(a2); boot["AUROC SVM-NN"].append(a1 - a2)
ci = []
for k_, v in boot.items():
    v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5])
    note = ""
    if "-" in k_: note = "significant (CI excludes 0)" if lo > 0 or hi < 0 else "n.s. (CI includes 0)"
    say(f"    {k_:<14} mean {v.mean():.4f}   95 % CI [{lo:.4f}, {hi:.4f}]  {note}")
    ci.append((k_, v.mean(), lo, hi))
pd.DataFrame(ci, columns=["metric", "mean", "ci_low", "ci_high"]).to_csv(os.path.join(OUT, "stats_bootstrap_ci.csv"), index=False)

open(os.path.join(OUT, "statistics_report.txt"), "w").write("\n".join(lines) + "\n")
print("\nsaved statistics_report.txt and CSV tables to", OUT)
