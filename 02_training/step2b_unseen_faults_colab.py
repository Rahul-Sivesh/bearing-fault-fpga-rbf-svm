# =============================================================================
# STEP 2b - Truly unseen fault conditions -> does the trained 4-class SVM say "Unknown"?
# Paste this as ONE new Colab cell (it is self-contained) and run it.
#
# Nothing here is used for training. The model is the locked step 2 model:
#   train 0/1 hp, 4 classes, log1p on features 8..15, C=256, gamma=1/64,
#   hardware z-scores, reject threshold = 5 % of KNOWN 2 hp windows.
# New recordings (12 kHz drive end), none of them in features.npz:
#   outer race @3:00 and @12:00 (training has only @6:00), 0.028" inner and ball
#   (training has 0.007/0.014/0.021"). Files from the CWRU 12k drive-end table.
#
# Reading the result: for these recordings TWO outputs are acceptable
#   - "Unknown"                 (flagged as not matching anything trained)
#   - the right fault LOCATION  (e.g. outer @3:00 called "Outer")
# Wrong = any other class, above all "Normal" (a missed fault).
# Output: MyDrive/bearing_svm/step2/unseen_faults_results.txt and unknown_features.npz
# =============================================================================
import os, urllib.request, numpy as np, scipy.io as sio
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

try:
    from google.colab import drive; drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/bearing_svm"
except ImportError:
    BASE = os.environ.get("BEARING_BASE", ".")
RAW = os.path.join(BASE, "cwru_raw"); OUT = os.path.join(BASE, "step2")
os.makedirs(RAW, exist_ok=True); os.makedirs(OUT, exist_ok=True)

# ---- new recordings: file -> (true fault location 1 inner / 2 outer / 3 ball, description, load hp)
NEW = {}
for f, l in zip([144, 145, 146, 147], range(4)): NEW[f] = (2, 'OR @3:00 0.007"', l)
for f, l in zip([246, 247, 248, 249], range(4)): NEW[f] = (2, 'OR @3:00 0.021"', l)
for f, l in zip([156, 158, 159, 160], range(4)): NEW[f] = (2, 'OR @12:00 0.007"', l)
for f, l in zip([258, 259, 260, 261], range(4)): NEW[f] = (2, 'OR @12:00 0.021"', l)
for f, l in zip([3001, 3002, 3003, 3004], range(4)): NEW[f] = (1, 'Inner 0.028"', l)
for f, l in zip([3005, 3006, 3007, 3008], range(4)): NEW[f] = (3, 'Ball 0.028"', l)
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
CLS = ["Normal", "Inner", "Outer", "Ball", "UNKNOWN"]

# ---- same feature definitions as step 1 (= hardware), first 16 features
FS, N, HOP = 12000.0, 2048, 1024
DF = FS / N; EPS = 1 / 256; EPS_M = 2.0 ** -24
FREQS = np.arange(N // 2 + 1) * DF
H = np.zeros(N); H[0] = H[N // 2] = 1.0; H[1:N // 2] = 2.0

def band(mag, fc):
    return mag[(FREQS >= fc - 8.0) & (FREQS <= fc + 8.0)].sum()

def extract16(x, rpm):
    w = np.asarray(x, float); mean = w.mean(); msq = np.mean(w * w)
    a = np.abs(w); mabs, mxa = a.mean(), a.max()
    rms = np.sqrt(msq); var = msq - mean * mean
    d = w - mean; d2 = d * d; m3, m4 = np.mean(d2 * d), np.mean(d2 * d2)
    X = np.fft.fft(w); mag = np.abs(X[:N // 2 + 1])
    env = np.abs(np.fft.ifft(X * H)); emag = np.abs(np.fft.fft(env - env.mean())[:N // 2 + 1])
    fr = rpm / 60.0
    return np.array([rms, np.sqrt(var), m4 / (var * var + EPS_M) - 3.0, m3 / (var * np.sqrt(var) + EPS_M),
                     w.max() - w.min(), mxa / (rms + EPS), rms / (mabs + EPS), mxa / (mabs + EPS),
                     band(emag, 3.585 * fr), band(emag, 5.415 * fr), band(emag, 4.714 * fr),
                     band(emag, 7.170 * fr), band(emag, 10.830 * fr), band(emag, 9.428 * fr),
                     np.sum(FREQS * mag) / (mag.sum() + EPS), np.sum(mag * mag)])

def load_mat(num):
    p = os.path.join(RAW, f"{num}.mat")
    if not os.path.exists(p) or os.path.getsize(p) < 100_000:
        print(f"  downloading {num}.mat"); urllib.request.urlretrieve(f"https://engineering.case.edu/sites/default/files/{num}.mat", p)
    m = sio.loadmat(p)
    keys = [k for k in m if k.endswith("DE_time")]
    want = f"X{num:03d}_DE_time"
    key = want if want in m else keys[0]
    if key != want: print(f"  note: {num}.mat DE keys {keys}, using {key}")
    rk = [k for k in m if k.endswith("RPM")]
    rpm = int(round(float(np.squeeze(m[rk[0]])))) if rk else NOMINAL_RPM[NEW[num][2]]
    return m[key].squeeze().astype(float), rpm, bool(rk)

# ---- features of the new recordings
rows = {"F": [], "loc": [], "rec": [], "load": []}
for num, (loc, desc, ld) in NEW.items():
    sig, rpm, has = load_mat(num)
    n = (len(sig) - N) // HOP + 1
    for i in range(n):
        q = np.clip(np.round(sig[i * HOP: i * HOP + N] * 256), -32768, 32767) / 256.0   # Q8.8, as the board
        rows["F"].append(extract16(q, rpm)); rows["loc"].append(loc); rows["rec"].append(num); rows["load"].append(ld)
    print(f"  {num:>5} {desc:<17} {ld} hp  rpm {rpm}{'' if has else ' (nominal)'}  {n} windows")
U = {k: np.array(v) for k, v in rows.items()}
np.savez_compressed(os.path.join(OUT, "unknown_features.npz"), **U)

# ---- the locked step 2 model (rebuilt exactly)
d = np.load(os.path.join(BASE, "features.npz"))
F, y, load = d["F"][:, :16].copy(), d["y"], d["load"]
def logf(A):
    A = A.copy(); A[:, 8:16] = np.log1p(A[:, 8:16]); return A
F, FU = logf(F), logf(U["F"])
TR, VA, TE = load <= 1, load == 2, load == 3
MU, SD = np.round(F[TR].mean(0) * 256) / 256, np.round(F[TR].std(0) * 256) / 256
zq = lambda A: np.clip(np.floor((A - MU) / (SD + 1 / 256) * 256 + 0.5), -32768, 32767) / 256
Z, ZU = zq(F), zq(FU)
svm = SVC(kernel="rbf", C=256, gamma=1 / 64).fit(Z[TR], y[TR])

def max_k(X):
    sv = svm.support_vectors_
    d2 = (X ** 2).sum(1)[:, None] + (sv ** 2).sum(1)[None, :] - 2 * X @ sv.T
    return np.exp(-svm.gamma * np.maximum(d2, 0)).max(1)

thr = np.quantile(max_k(Z[VA]), 0.05)
def decide(X):
    k = max_k(X); c = svm.predict(X)
    return np.where(k < thr, 4, c), k

out_k, k_known = decide(Z[TE])
out_u, k_unk = decide(ZU)

lines = []
def say(s=""): print(s); lines.append(s)
say("\n=== Truly unseen fault conditions vs the trained 4-class model ===")
say(f"model: nSV {svm.n_support_.sum()}, threshold max-K < {thr:.4f}")
say(f"known 3 hp test windows: flagged UNKNOWN {100*np.mean(out_k==4):.1f} %  (false alarms)  "
    f"accuracy of the rest {100*np.mean(out_k[out_k!=4]==y[TE][out_k!=4]):.2f} %")
say(f"AUROC known (3 hp) vs unseen: {roc_auc_score(np.r_[np.zeros(len(k_known)), np.ones(len(k_unk))], -np.r_[k_known, k_unk]):.3f}")
say(f"\n{'recording':<18}{'windows':>8}{'UNKNOWN':>9}{'right location':>16}{'wrong class':>13}{'called Normal':>15}")
groups = {}
for num, (loc, desc, ld) in NEW.items(): groups.setdefault(desc, []).append(num)
for desc, nums in groups.items():
    m = np.isin(U["rec"], nums); o = out_u[m]; loc = U["loc"][m][0]
    say(f"{desc:<18}{m.sum():>8}{100*np.mean(o==4):>8.1f}%{100*np.mean(o==loc):>15.1f}%"
        f"{100*np.mean((o!=4)&(o!=loc)):>12.1f}%{100*np.mean(o==0):>14.1f}%")
o = out_u
say(f"{'ALL unseen':<18}{len(o):>8}{100*np.mean(o==4):>8.1f}%{100*np.mean(o==U['loc']):>15.1f}%"
    f"{100*np.mean((o!=4)&(o!=U['loc'])):>12.1f}%{100*np.mean(o==0):>14.1f}%")
say("\nacceptable = UNKNOWN + right location;  wrong class = a confident wrong answer")
open(os.path.join(OUT, "unseen_faults_results.txt"), "w").write("\n".join(lines) + "\n")
print("\nsaved", os.path.join(OUT, "unseen_faults_results.txt"))
