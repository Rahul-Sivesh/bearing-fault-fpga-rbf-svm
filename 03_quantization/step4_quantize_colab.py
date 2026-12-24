# =============================================================================
# STEP 4 - Quantize the locked step 2 model for hardware (Google Colab)
#
# Input : MyDrive/bearing_svm/features.npz            (step 1)
#         MyDrive/bearing_svm/step2/unknown_features.npz  (step 2b)
# Output: MyDrive/bearing_svm/step4/   (zip it and keep it - steps 5, 6 and 8 use it)
#   rtl/svm_params.vh         Verilog parameters
#   rtl/exp_hi.mem exp_lo.mem two exp(-t) lookup tables (hex, one value per line)
#   rtl/sv.mem alpha.mem bias.mem   model memories (NSV_MAX slots, unused = 0)
#   rtl/tv_test_z.mem   + tv_test_expected.txt      1,534 known 3 hp test windows
#   rtl/tv_unseen_z.mem + tv_unseen_expected.txt    2,817 unseen-fault windows
#   hls/bearing_feat_norm_log_q24_8.h   new normalization constants for the HLS IP
#   pynq/svm_model.npz        integer model for loading from Python on the board
#   step4_report.txt          checks: golden model == float SVM, accuracy, unknown metrics
#
# LOCKED SETTINGS (step 2): 16 features, log1p on features 8..15, z-scores from
# 0/1 hp training windows, RBF-SVM C = 256, gamma = 2^-6, reject threshold =
# 5th percentile of max-K on the KNOWN 2 hp validation windows.
#
# HARDWARE ARITHMETIC (the RTL must implement exactly this; the golden model below does):
#   z[j]     int16 Q8.8   from the HLS IP (round half up, saturate)
#   s[i][j]  int16 Q8.8   support vectors (= training windows, already on the Q8.8 grid)
#   diff     int17        z[j] - s[i][j]
#   d2       uint40       sum over j of diff^2                    (real value d2 / 2^16)
#   t        uint16 Q4.12 min(d2 >> T_SHIFT, 65535)               gamma * d2, T_SHIFT = 10
#   K        uint16 Q0.16 (EXP_HI[t >> 6] * EXP_LO[t & 63]) >> 16 exp(-t) = exp(-t_hi) * exp(-t_lo)
#   acc[p]   int48        sum over i of alpha[i][p] * K_i          alpha int16 = round(64 * coef)
#   dec[p]   int48        acc[p] + bias[p]                         bias = round(2^22 * intercept)
#   pairs p: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3); dec > 0 -> vote first class, else second
#   class    argmax of votes, lowest index wins a tie
#   max_k    max over i of K_i
#   out      4 (UNKNOWN) if max_k < K_THR, else class
#
# Run each "# %%" block as one Colab cell, top to bottom.
# =============================================================================

# %% [1] Settings and folders
import os, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
try:
    from google.colab import drive; drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/bearing_svm"
except ImportError:
    BASE = os.environ.get("BEARING_BASE", ".")
OUT = os.path.join(BASE, "step4")
for sub in ("rtl", "hls", "pynq"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

NF, NSV_MAX, NPAIR, NCLS = 16, 128, 6, 4
C_SVM, GAMMA_SHIFT = 256, 6                 # locked in step 2
T_FRAC, HI_BITS, LO_BITS = 12, 10, 6
T_SHIFT = 16 - T_FRAC + GAMMA_SHIFT         # = 10
ALPHA_FRAC, BIAS_FRAC = 6, 6 + 16
REJECT_Q = 0.05
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
CLS = ["Normal", "Inner", "Outer", "Ball", "UNKNOWN"]
lines = []
def say(s=""): print(s); lines.append(str(s))

# %% [2] Features -> log1p -> hardware z-scores (Q24.8 constants, Q8.8 output)
d = np.load(os.path.join(BASE, "features.npz"))
F, y, rec, load = d["F"][:, :NF].copy(), d["y"], d["rec"], d["load"]
names = [str(n) for n in d["feat_names"][:NF]]
F[:, 8:16] = np.log1p(F[:, 8:16])
TR, VA, TE = load <= 1, load == 2, load == 3

MU_Q = np.round(F[TR].mean(0) * 256).astype(np.int64)      # Q24.8 integers -> HLS ROM
SD_Q = np.round(F[TR].std(0) * 256).astype(np.int64)

def z_int(Fm):
    """Bit-faithful to the HLS NORM_LOOP: (f - mu) / (sd + 2^-8), round half up, saturate to Q8.8."""
    z = (Fm - MU_Q / 256.0) / (SD_Q / 256.0 + 1 / 256)
    return np.clip(np.floor(z * 256 + 0.5), -32768, 32767).astype(np.int64)

ZQ = z_int(F); Z = ZQ / 256.0
U = np.load(os.path.join(BASE, "step2", "unknown_features.npz"))
FU = U["F"][:, :NF].copy(); FU[:, 8:16] = np.log1p(FU[:, 8:16])
ZQU = z_int(FU); ZU = ZQU / 256.0
say(f"z range: known {ZQ.min()/256:.2f}..{ZQ.max()/256:.2f}   unseen {ZQU.min()/256:.2f}..{ZQU.max()/256:.2f}   "
    f"saturated values: {int((np.abs(np.r_[ZQ.ravel(), ZQU.ravel()]) >= 32767).sum())}")
assert MU_Q.max() < 2 ** 31 and SD_Q.min() > 0

# %% [3] Train the locked SVM and export it to integers
from sklearn.svm import SVC
svm = SVC(kernel="rbf", C=C_SVM, gamma=2.0 ** -GAMMA_SHIFT).fit(Z[TR], y[TR])

def export(m):
    sv_q = np.round(m.support_vectors_ * 256).astype(np.int64)
    assert np.allclose(sv_q / 256, m.support_vectors_), "support vectors are not on the Q8.8 grid"
    nsv = len(sv_q); assert nsv <= NSV_MAX
    sv_cls = np.repeat(m.classes_, m.n_support_)
    cidx = {c: k for k, c in enumerate(m.classes_)}
    alpha, bias, k = np.zeros((nsv, NPAIR)), np.zeros(NPAIR), 0
    for p, (a, b) in enumerate(PAIRS):            # libsvm one-vs-one coefficient layout
        ia, ib = cidx[a], cidx[b]
        for i in range(nsv):
            if sv_cls[i] == a: alpha[i, p] = m.dual_coef_[ib - 1, i]
            elif sv_cls[i] == b: alpha[i, p] = m.dual_coef_[ia, i]
        bias[p] = m.intercept_[k]; k += 1
    a_q = np.round(alpha * 2 ** ALPHA_FRAC).astype(np.int64)
    assert np.abs(a_q).max() < 2 ** 15, "alpha overflows int16"
    return dict(nsv=nsv, sv=sv_q, sv_cls=sv_cls, alpha=a_q, alpha_f=alpha, bias_f=bias,
                bias=np.round(bias * 2 ** BIAS_FRAC).astype(np.int64))

Q = export(svm)
say(f"model: C={C_SVM}, gamma=2^-{GAMMA_SHIFT}, support vectors {Q['nsv']} per class {svm.n_support_.tolist()}")
say(f"alpha int16 range {Q['alpha'].min()}..{Q['alpha'].max()}   bias range {Q['bias'].min()}..{Q['bias'].max()}")

# %% [4] Integer golden model (= what the RTL must reproduce bit for bit)
EXP_HI = np.round(65535 * np.exp(-np.arange(2 ** HI_BITS) / 2 ** (T_FRAC - LO_BITS))).astype(np.int64)
EXP_LO = np.round(65535 * np.exp(-(np.arange(2 ** LO_BITS) + 0.5) / 2 ** T_FRAC)).astype(np.int64)

def golden(zq, k_thr=None):
    diff = zq[:, None, :] - Q["sv"][None, :, :]
    d2 = (diff * diff).sum(2)
    t = np.minimum(d2 >> T_SHIFT, 2 ** 16 - 1)
    K = (EXP_HI[t >> LO_BITS] * EXP_LO[t & (2 ** LO_BITS - 1)]) >> 16
    dec = K @ Q["alpha"] + Q["bias"]
    votes = np.zeros((len(zq), NCLS), dtype=np.int64)
    for p, (a, b) in enumerate(PAIRS):
        votes[np.arange(len(zq)), np.where(dec[:, p] > 0, a, b)] += 1
    cls = votes.argmax(1)
    maxk = K.max(1)
    out = cls if k_thr is None else np.where(maxk < k_thr, 4, cls)
    return dict(cls=cls, maxk=maxk, out=out, votes=votes, dec=dec, d2max=int(d2.max()))

def float_rule(zf):           # exported float coefficients, same voting -> checks the export itself
    d2 = ((zf[:, None, :] - Q["sv"][None] / 256.0) ** 2).sum(2)
    dec = np.exp(-svm.gamma * d2) @ Q["alpha_f"] + Q["bias_f"]
    votes = np.zeros((len(zf), NCLS))
    for p, (a, b) in enumerate(PAIRS):
        votes[np.arange(len(zf)), np.where(dec[:, p] > 0, a, b)] += 1
    return votes.argmax(1)

assert np.array_equal(float_rule(Z[TE]), svm.predict(Z[TE])), "export check failed"
K_THR = int(np.quantile(golden(ZQ[VA])["maxk"], REJECT_Q))      # threshold from KNOWN 2 hp windows
say(f"K_THR = {K_THR}  ({K_THR/65536:.4f})  from 5 % of known 2 hp validation windows")

# %% [5] Checks: golden model vs float SVM, accuracy, unknown detection
from sklearn.metrics import roc_auc_score
gt, gu = golden(ZQ[TE], K_THR), golden(ZQU, K_THR)
fp = svm.predict(Z[TE])
say("\n=== 3 hp test (1,534 known windows) ===")
say(f"float SVM accuracy           {100*np.mean(fp == y[TE]):.2f} %")
say(f"integer golden accuracy      {100*np.mean(gt['cls'] == y[TE]):.2f} %   same class as float on "
    f"{int(np.sum(gt['cls'] == fp))}/{TE.sum()} windows")
say(f"flagged UNKNOWN (false alarm) {100*np.mean(gt['out'] == 4):.2f} %   accuracy of the rest "
    f"{100*np.mean(gt['out'][gt['out'] != 4] == y[TE][gt['out'] != 4]):.2f} %")
say("\n=== 24 unseen recordings (2,817 windows) ===")
say(f"flagged UNKNOWN {100*np.mean(gu['out'] == 4):.2f} %   called Normal {100*np.mean(gu['out'] == 0):.2f} %")
truth = np.r_[np.zeros(TE.sum()), np.ones(len(ZQU))]
say(f"AUROC known vs unseen (integer max-K) {roc_auc_score(truth, -np.r_[gt['maxk'], gu['maxk']].astype(float)):.4f}")
for r_desc, nums in [('OR @3:00 0.007"', [144, 145, 146, 147]), ('OR @3:00 0.021"', [246, 247, 248, 249]),
                     ('OR @12:00 0.007"', [156, 158, 159, 160]), ('OR @12:00 0.021"', [258, 259, 260, 261]),
                     ('Inner 0.028"', [3001, 3002, 3003, 3004]), ('Ball 0.028"', [3005, 3006, 3007, 3008])]:
    m = np.isin(U["rec"], nums)
    say(f"   {r_desc:<18} UNKNOWN {100*np.mean(gu['out'][m] == 4):6.1f} %")
say(f"\nlargest d2 = {max(gt['d2max'], gu['d2max'])}  (accumulator is 40 bits: < {2**40})")
say(f"cycles (1 MAC/cycle): {Q['nsv']} SVs x {NF} features = {Q['nsv']*NF}  + pipeline  ->  about {Q['nsv']*NF/50:.0f} us at 50 MHz")

# %% [6] Write the RTL, HLS and PYNQ files
def write_mem(path, vals, width):
    digits, mask = (width + 3) // 4, (1 << width) - 1
    with open(path, "w") as f:
        for v in vals: f.write(f"{int(v) & mask:0{digits}x}\n")

R = os.path.join(OUT, "rtl")
sv = np.zeros((NSV_MAX, NF), np.int64); sv[:Q["nsv"]] = Q["sv"]
al = np.zeros((NSV_MAX, NPAIR), np.int64); al[:Q["nsv"]] = Q["alpha"]
write_mem(os.path.join(R, "sv.mem"), sv.ravel(), 16)          # NSV_MAX*16 lines, SV-major
write_mem(os.path.join(R, "alpha.mem"), al.ravel(), 16)       # NSV_MAX*6 lines
write_mem(os.path.join(R, "bias.mem"), Q["bias"], 48)         # 6 lines
write_mem(os.path.join(R, "exp_hi.mem"), EXP_HI, 16)          # 1024 lines
write_mem(os.path.join(R, "exp_lo.mem"), EXP_LO, 16)          # 64 lines
with open(os.path.join(R, "svm_params.vh"), "w") as f:
    f.write(f"""// generated by step4_quantize_colab.py - do not edit by hand
`define SVM_NF         {NF}
`define SVM_NSV_MAX    {NSV_MAX}
`define SVM_NSV        {Q['nsv']}
`define SVM_NPAIR      {NPAIR}
`define SVM_T_SHIFT    {T_SHIFT}      // t (Q4.12) = d2 >> T_SHIFT  (gamma = 2^-{GAMMA_SHIFT})
`define SVM_HI_BITS    {HI_BITS}
`define SVM_LO_BITS    {LO_BITS}
`define SVM_K_THR      16'd{K_THR}  // reject when max_k < K_THR
`define SVM_UNKNOWN    3'd4
""")
for tag, zq, g, lab in [("test", ZQ[TE], gt, y[TE]), ("unseen", ZQU, gu, np.full(len(ZQU), 4))]:
    write_mem(os.path.join(R, f"tv_{tag}_z.mem"), zq.ravel(), 16)
    with open(os.path.join(R, f"tv_{tag}_expected.txt"), "w") as f:
        f.write("# idx label out class max_k votes0..3 dec0..5\n")
        for i in range(len(zq)):
            f.write(" ".join(map(str, [i, lab[i], g["out"][i], g["cls"][i], g["maxk"][i], *g["votes"][i], *g["dec"][i]])) + "\n")

with open(os.path.join(OUT, "hls", "bearing_feat_norm_log_q24_8.h"), "w") as f:
    f.write("// Feature normalization, Q24.8, from the 0/1 hp training windows (generated by step 4)\n")
    f.write("// Features 8..15 are log1p(x) BEFORE normalization (HLS must apply log1p to them).\n")
    f.write("#pragma once\n#include <ap_int.h>\n")
    f.write("static const ap_int<32> feat_mean_wide_q248[16] = {%s};\n" % ", ".join(map(str, MU_Q)))
    f.write("static const ap_int<32> feat_std_wide_q248[16]  = {%s};\n" % ", ".join(map(str, SD_Q)))
np.savez(os.path.join(OUT, "pynq", "svm_model.npz"), sv=Q["sv"], alpha=Q["alpha"], bias=Q["bias"],
         nsv=Q["nsv"], k_thr=K_THR, exp_hi=EXP_HI, exp_lo=EXP_LO, mu_q248=MU_Q, sd_q248=SD_Q)
json.dump(dict(nsv=int(Q["nsv"]), C=C_SVM, gamma_shift=GAMMA_SHIFT, k_thr=K_THR, t_shift=T_SHIFT,
               alpha_frac=ALPHA_FRAC, bias_frac=BIAS_FRAC, features=names, log_features=list(range(8, 16))),
          open(os.path.join(OUT, "step4_model.json"), "w"), indent=1)
open(os.path.join(OUT, "step4_report.txt"), "w").write("\n".join(lines) + "\n")

# %% [7] Zip everything for steps 5-8
import shutil
zip_path = shutil.make_archive(os.path.join(BASE, "step4_package"), "zip", OUT)
print("saved", zip_path)
