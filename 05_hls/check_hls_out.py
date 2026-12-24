"""
STEP 6 check: run the step 4 integer SVM golden model on the z-scores produced by the HLS C-simulation.
Usage: python3 check_hls_out.py hls_out.txt svm_model.npz [features.npz]
  - hls_out.txt   written by bearing_fault_hls_tb.cpp (csim)
  - svm_model.npz from step4_package/pynq/
  - features.npz  (optional) Python features from step 1 -> z-score difference report
Pass: SVM accuracy on the 3 hp test windows within ~1 point of step 4 (98.11 %) and UNKNOWN
false alarms around 2 %.
"""
import sys
import numpy as np

out = np.loadtxt(sys.argv[1], comments="#")
m = np.load(sys.argv[2])
label, rec, load, nn = out[:, 1].astype(int), out[:, 2].astype(int), out[:, 3].astype(int), out[:, 5].astype(int)
ZH = out[:, 6:22].astype(np.int64)                    # HLS z-scores, int16 Q8.8
FH = out[:, 22:38]                                     # HLS raw features

SV, AL, BI = m["sv"].astype(np.int64), m["alpha"].astype(np.int64), m["bias"].astype(np.int64)
K_THR, EXP_HI, EXP_LO = int(m["k_thr"]), m["exp_hi"].astype(np.int64), m["exp_lo"].astype(np.int64)
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def golden(zq):
    diff = zq[:, None, :] - SV[None]
    d2 = (diff * diff).sum(2)
    t = np.minimum(d2 >> 10, 65535)
    K = (EXP_HI[t >> 6] * EXP_LO[t & 63]) >> 16
    dec = K @ AL + BI
    votes = np.zeros((len(zq), 4), dtype=np.int64)
    for p, (a, b) in enumerate(PAIRS):
        votes[np.arange(len(zq)), np.where(dec[:, p] > 0, a, b)] += 1
    cls = votes.argmax(1)
    maxk = K.max(1)
    return cls, maxk, np.where(maxk < K_THR, 4, cls)


te = load == 3
cls, maxk, outc = golden(ZH)
print("=== RBF-SVM on HLS z-scores (3 hp test, %d windows) ===" % te.sum())
print(f"SVM class accuracy            {100*np.mean(cls[te] == label[te]):.2f} %   (step 4 on Python z: 98.11 %)")
print(f"flagged UNKNOWN (false alarm) {100*np.mean(outc[te] == 4):.2f} %   (step 4: 1.89 %)")
acc_rest = np.mean(outc[te][outc[te] != 4] == label[te][outc[te] != 4])
print(f"accuracy of non-UNKNOWN       {100*acc_rest:.2f} %")
print(f"faulty windows called Normal  {int(np.sum((label[te] > 0) & (outc[te] == 0)))}")
print(f"dense NN accuracy (unchanged) {100*np.mean(nn[te] == label[te]):.2f} %   (board result: 95.57 %)")
print(f"SVM and NN agree              {100*np.mean(cls[te] == nn[te]):.2f} %")

if len(sys.argv) > 3:
    d = np.load(sys.argv[3])
    F = d["F"][:, :16].copy(); F[:, 8:16] = np.log1p(F[:, 8:16])
    mu, sd = m["mu_q248"], m["sd_q248"]
    ZP = np.clip(np.floor((F - mu / 256) / (sd / 256 + 1 / 256) * 256 + 0.5), -32768, 32767).astype(np.int64)
    dz = np.abs(ZH - ZP)
    names = [str(n) for n in d["feat_names"][:16]]
    print("\n=== HLS z vs Python z (Q8.8 LSB = 1/256) ===")
    print(f"{'feature':<20}{'median':>8}{'p95':>8}{'max':>8}   (LSB)")
    for j in range(16):
        print(f"{names[j]:<20}{np.median(dz[:, j]):>8.0f}{np.percentile(dz[:, j], 95):>8.0f}{dz[:, j].max():>8.0f}")
    pc, _, po = golden(ZP[te])
    print(f"\nsame SVM class as on Python z: {100*np.mean(pc == cls[te]):.2f} %   same output incl. UNKNOWN: {100*np.mean(po == outc[te]):.2f} %")
