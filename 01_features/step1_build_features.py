# =============================================================================
# STEP 1 - Build the CWRU dataset and the 18 hardware features (Google Colab)
# Bearing fault FPGA accelerator + RBF-SVM
#
# Output: /content/drive/MyDrive/bearing_svm/features.npz
#   X_q88   (N, 2048) int16   windows on the Q8.8 grid (exactly what the board receives)
#   F       (N, 18)   float64 features (definitions = final HLS code + 2 sidebands)
#   y       (N,)      int     0 normal, 1 inner, 2 outer, 3 ball
#   rec     (N,)      int     CWRU file number  (group for cross-validation)
#   load    (N,)      int     motor load, hp (0..3)
#   size    (N,)      int     fault size in mils (0 normal, 7, 14, 21)
#   rpm     (N,)      int     shaft speed of the recording
#   widx    (N,)      int     window index inside its recording
#   feat_names (18,)  str
#
# Run each "# %%" block as one Colab cell, top to bottom.
# =============================================================================

# %% [1] Mount Drive and set folders
from google.colab import drive
drive.mount("/content/drive")

import os
OUT_DIR = "/content/drive/MyDrive/bearing_svm"      # results go here
RAW_DIR = os.path.join(OUT_DIR, "cwru_raw")         # .mat files are cached here
os.makedirs(RAW_DIR, exist_ok=True)

# Your existing dataset in Drive: Normal/ Inner/ Outer/ Ball/ subfolders.
# Any of the 40 files not found there is downloaded from the CWRU website
# into RAW_DIR (once; later runs reuse the cached copy).
EXISTING_DATASET_DIR = "/content/drive/MyDrive/Dataset"
assert os.path.isdir(EXISTING_DATASET_DIR), f"not found: {EXISTING_DATASET_DIR}"

# %% [2] File map: 12 kHz drive-end data, 4 classes x 4 loads (40 recordings)
# (class, fault size in mils, motor load in hp) for every CWRU file number.
FILES = {
    # Normal baseline
    97: ("Normal", 0, 0), 98: ("Normal", 0, 1), 99: ("Normal", 0, 2), 100: ("Normal", 0, 3),
    # Inner race
    105: ("Inner", 7, 0), 106: ("Inner", 7, 1), 107: ("Inner", 7, 2), 108: ("Inner", 7, 3),
    169: ("Inner", 14, 0), 170: ("Inner", 14, 1), 171: ("Inner", 14, 2), 172: ("Inner", 14, 3),
    209: ("Inner", 21, 0), 210: ("Inner", 21, 1), 211: ("Inner", 21, 2), 212: ("Inner", 21, 3),
    # Outer race, centred @6:00
    130: ("Outer", 7, 0), 131: ("Outer", 7, 1), 132: ("Outer", 7, 2), 133: ("Outer", 7, 3),
    197: ("Outer", 14, 0), 198: ("Outer", 14, 1), 199: ("Outer", 14, 2), 200: ("Outer", 14, 3),
    234: ("Outer", 21, 0), 235: ("Outer", 21, 1), 236: ("Outer", 21, 2), 237: ("Outer", 21, 3),
    # Ball
    118: ("Ball", 7, 0), 119: ("Ball", 7, 1), 120: ("Ball", 7, 2), 121: ("Ball", 7, 3),
    185: ("Ball", 14, 0), 186: ("Ball", 14, 1), 187: ("Ball", 14, 2), 188: ("Ball", 14, 3),
    222: ("Ball", 21, 0), 223: ("Ball", 21, 1), 224: ("Ball", 21, 2), 225: ("Ball", 21, 3),
}
CLASS_ID = {"Normal": 0, "Inner": 1, "Outer": 2, "Ball": 3}
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}   # used only if a file has no RPM entry
assert len(FILES) == 40

# %% [3] Get the .mat files (Drive copy first, else download, cached in RAW_DIR)
import urllib.request

URL = "https://engineering.case.edu/sites/default/files/{}.mat"

found_in_drive, downloaded, failed = [], [], []

def mat_path(num):
    cls = FILES[num][0]
    if EXISTING_DATASET_DIR:
        p = os.path.join(EXISTING_DATASET_DIR, cls, f"{num}.mat")
        if os.path.exists(p):
            found_in_drive.append(num)
            return p
    p = os.path.join(RAW_DIR, f"{num}.mat")
    if os.path.exists(p) and os.path.getsize(p) > 100_000:
        downloaded.append(num)          # cached from an earlier run
        return p
    try:
        print(f"  {num}.mat not in {EXISTING_DATASET_DIR}/{cls} - downloading ...")
        urllib.request.urlretrieve(URL.format(num), p)
        if os.path.getsize(p) < 100_000:
            raise IOError("file too small, probably an error page")
        downloaded.append(num)
        return p
    except Exception as e:
        failed.append(num)
        print(f"  FAILED {num}.mat: {e}")
        return None

paths = {num: mat_path(num) for num in FILES}
print(f"\nfound in Drive: {len(found_in_drive)}   downloaded/cached: {len(downloaded)}   missing: {len(failed)}")
if failed:
    raise SystemExit(
        "Missing files: " + ", ".join(f"{n}.mat ({FILES[n][0]})" for n in failed) +
        f"\nDownload them by hand from the CWRU Bearing Data Center (12k Drive End + Normal Baseline)"
        f"\nand put each in {EXISTING_DATASET_DIR}/<Normal|Inner|Outer|Ball>/, then re-run this cell.")
print("all 40 files available")

# %% [4] Hardware feature definitions (= board/features_ref.py) + 2 new sidebands
import numpy as np
import scipy.io as sio

FS, N, HOP = 12000.0, 2048, 1024
DF = FS / N                     # 5.859375 Hz per bin
EPS = 1.0 / 256.0               # divide-by-zero guard of the HLS code
EPS_MOMENT = 2.0 ** -24
K_BPFO, K_BPFI, K_FB = 3.585, 5.415, 4.714    # x shaft frequency, SKF 6205-2RS
BAND_HZ = 8.0
FREQS = np.arange(N // 2 + 1) * DF
H = np.zeros(N); H[0] = H[N // 2] = 1.0; H[1:N // 2] = 2.0     # Hilbert mask

FEAT_NAMES = ["rms", "std", "kurtosis_excess", "skewness", "peak_to_peak",
              "crest", "shape", "impulse",
              "E_BPFO", "E_BPFI", "E_fB", "E_2BPFO", "E_2BPFI", "E_2fB",
              "spectral_centroid", "spectral_energy",
              "E_BPFI_minus_fr", "E_BPFI_plus_fr"]          # 16, 17 are NEW

def band(mag, fc):
    """Sum of |E[k]| over every bin within fc +/- 8 Hz (ends included), as in HLS."""
    sel = (FREQS >= fc - BAND_HZ) & (FREQS <= fc + BAND_HZ)
    return mag[sel].sum()

def extract18(x, rpm):
    w = np.asarray(x, dtype=np.float64)
    mean = w.mean(); msq = np.mean(w * w)
    a = np.abs(w); mabs = a.mean(); mxa = a.max()
    rms = np.sqrt(msq); var = msq - mean * mean; std = np.sqrt(var)
    d = w - mean; d2 = d * d
    m3 = np.mean(d2 * d); m4 = np.mean(d2 * d2)

    X = np.fft.fft(w)                                 # raw window, no mean removal
    mag = np.abs(X[:N // 2 + 1])
    env = np.abs(np.fft.ifft(X * H))                  # Hilbert envelope
    E = np.fft.fft(env - env.mean())                  # envelope spectrum
    emag = np.abs(E[:N // 2 + 1])
    fr = rpm / 60.0

    return np.array([
        rms, std,
        m4 / (var * var + EPS_MOMENT) - 3.0,
        m3 / (var * np.sqrt(var) + EPS_MOMENT),
        w.max() - w.min(),
        mxa / (rms + EPS), rms / (mabs + EPS), mxa / (mabs + EPS),
        band(emag, K_BPFO * fr), band(emag, K_BPFI * fr), band(emag, K_FB * fr),
        band(emag, 2 * K_BPFO * fr), band(emag, 2 * K_BPFI * fr), band(emag, 2 * K_FB * fr),
        np.sum(FREQS * mag) / (mag.sum() + EPS),
        np.sum(mag * mag),
        band(emag, K_BPFI * fr - fr),                 # NEW: inner-race lower sideband
        band(emag, K_BPFI * fr + fr),                 # NEW: inner-race upper sideband
    ])

def to_q88(x):
    """Round to the Q8.8 grid and saturate, exactly as the PYNQ driver sends it."""
    return np.clip(np.round(np.asarray(x) * 256.0), -32768, 32767).astype(np.int16)

# %% [5] Load each recording, check sampling rate, window, compute features
def load_recording(num):
    m = sio.loadmat(paths[num])
    # Some CWRU files hold two recordings (e.g. 99.mat): use the key of THIS file.
    want = f"X{num:03d}_DE_time"
    de_keys = [k for k in m if k.endswith("DE_time")]
    key = want if want in m else de_keys[0]
    if key != want:
        print(f"  note: {num}.mat has {de_keys}; using {key}")
    rpm_key = f"X{num:03d}RPM"
    rpm_keys = [k for k in m if k.endswith("RPM")]
    if rpm_key in m:
        rpm = int(round(float(np.squeeze(m[rpm_key]))))
    elif rpm_keys:
        rpm = int(round(float(np.squeeze(m[rpm_keys[0]]))))
    else:
        rpm = NOMINAL_RPM[FILES[num][2]]
        print(f"  note: {num}.mat has no RPM; using nominal {rpm}")
    return m[key].squeeze().astype(np.float64), rpm

def shaft_peak_check(sig, rpm):
    """The 1x shaft line must sit at rpm/60 Hz if the file really is 12 kHz.
    If the strongest low-frequency line sits at (rpm/60)/4 instead, the file
    was sampled at 48 kHz and must be decimated by 4."""
    seg = sig[: 2 ** 16] - sig[: 2 ** 16].mean()
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / FS)
    fr = rpm / 60.0
    def peak(fc):
        s = (f > fc * 0.93) & (f < fc * 1.07)
        return spec[s].max()
    return peak(fr), peak(fr / 4)

rows = {k: [] for k in ["X_q88", "F", "y", "rec", "load", "size", "rpm", "widx"]}
summary = []
for num, (cls, size, load) in FILES.items():
    sig, rpm = load_recording(num)
    p1, p4 = shaft_peak_check(sig, rpm)
    n_win = (len(sig) - N) // HOP + 1
    for i in range(n_win):
        q = to_q88(sig[i * HOP: i * HOP + N])
        rows["X_q88"].append(q)
        rows["F"].append(extract18(q / 256.0, rpm))   # features of the Q8.8 window
        rows["y"].append(CLASS_ID[cls]); rows["rec"].append(num)
        rows["load"].append(load); rows["size"].append(size)
        rows["rpm"].append(rpm); rows["widx"].append(i)
    summary.append((num, cls, size, load, rpm, len(sig), n_win, p1 / (p4 + 1e-12)))

data = {k: np.array(v) for k, v in rows.items()}
print(f"\n{'file':>5} {'class':<7}{'size':>5}{'load':>5}{'rpm':>6}{'samples':>9}{'windows':>8}{'1x/(1x/4)':>11}")
for s in summary:
    flag = "   <-- check sampling rate" if s[7] < 1.0 else ""
    print(f"{s[0]:>5} {s[1]:<7}{s[2]:>5}{s[3]:>5}{s[4]:>6}{s[5]:>9}{s[6]:>8}{s[7]:>11.2f}{flag}")

# %% [6] Sanity checks
import pandas as pd

y, load = data["y"], data["load"]
tab = pd.crosstab(pd.Series(load, name="load hp"),
                  pd.Series(y, name="class").map({0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"}))
print(tab, "\n")

test = load == 3
print("3 hp test windows per class:", np.bincount(y[test], minlength=4).tolist(),
      " (paper: [473, 354, 354, 353])")
assert np.all(np.isfinite(data["F"])), "non-finite feature value"

# Class means of the features (a quick look that the physics shows up)
means = pd.DataFrame(data["F"], columns=FEAT_NAMES).groupby(
    pd.Series(y).map({0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"})).mean().T
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
print(means)

# Q8.8 headroom check on the raw input
peak = np.abs(data["X_q88"]).max() / 256.0
print(f"\nlargest |sample| = {peak:.3f}  (Q8.8 range is +/-128)")

# %% [7] Save
out_path = os.path.join(OUT_DIR, "features.npz")
np.savez_compressed(out_path, **data, feat_names=np.array(FEAT_NAMES))
print("saved", out_path, "-", len(y), "windows x", data["F"].shape[1], "features")
