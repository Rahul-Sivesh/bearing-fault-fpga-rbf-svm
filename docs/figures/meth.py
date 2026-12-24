import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16, 13.5))
ax.set_xlim(0, 16); ax.set_ylim(0, 13.5); ax.axis("off")
NEWC = "#c0392b"

def box(cx, top, w, h, title, header, bullets, fc, new=False, upd=False, fs=11):
    x = cx - w/2; y = top - h
    ec = NEWC if (new or upd) else "#2c3e50"
    lw = 2.6 if (new or upd) else 1.6
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, ls="-" if not upd else (0,(5,2))))
    if title:
        ax.text(cx, top + 0.22, title, ha="center", va="bottom", fontsize=13.5, color="#222")
    ax.text(x + 0.18, top - 0.2, header, ha="left", va="top", fontsize=fs+1, color="#111")
    yy = top - 0.62
    for b in bullets:
        ax.text(x + 0.32, yy, "•", ha="left", va="top", fontsize=fs, color="#111")
        ax.text(x + 0.55, yy, b, ha="left", va="top", fontsize=fs, color="#111")
        yy -= 0.4 * (b.count("\n") + 1)
    if new or upd:
        tag = "NEW" if new else "UPDATED"
        ax.text(x + w - 0.12, top - 0.12, tag, ha="right", va="top", fontsize=9.5,
                color="white", weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc=NEWC, ec=NEWC))
    return (x, y, w, h)

def arrow(p, q, color="#2c3e50"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=2.0, color=color))

def poly(pts, color="#2c3e50"):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=2.0)
    arrow(pts[-2], pts[-1], color)

ax.text(8, 13.25, "III.  PROPOSED METHODOLOGY", ha="center", va="center",
        fontsize=21, family="serif")

W = 4.6; C1, C2, C3 = 2.6, 8.0, 13.4
# Row 1
r1 = 12.1; h1 = 2.05
b1 = box(C1, r1, W, h1, "Data Acquisition", "CWRU Dataset",
         ["Bearing vibration signals, 12 kHz", "4 classes: Normal, Inner Race,\nOuter Race, Ball Fault",
          "Split by load: 0/1 hp train,\n2 hp val, 3 hp test"], "#b3ecf2")
b2 = box(C2, r1, W, h1, "Preprocessing", "Windowing",
         ["Window size: 2048 samples", "Overlap: 50%", "Generates fixed-length samples"], "#fbd7a6")
b3 = box(C3, r1, W, h1, "Feature Extraction", "Time + Envelope Features (16)",
         ["8 time-domain: RMS, Kurtosis,\nSkewness, Crest, ...", "FFT → Hilbert → Envelope FFT",
          "6 band energies + centroid\n+ spectral energy"], "#c5e8b0")
arrow((C1 + W/2, r1 - h1/2), (C2 - W/2, r1 - h1/2))
arrow((C2 + W/2, r1 - h1/2), (C3 - W/2, r1 - h1/2))

# Row 2
r2 = 9.0
b4 = box(C3, r2 - 0.55, W, 1.55, "Normalisation", "Feature Normalization",
         ["Z-score (training mean / std)", "Common scale for both classifiers"], "#e3cff2")
arrow((C3, r1 - h1), (C3, r2 - 0.55 + 0.5))
# middle: two classifiers
ax.text(C2, r2 + 0.22, "Classifier Training", ha="center", va="bottom", fontsize=13.5)
q = box(C2, r2, W, 1.55, None, "Quantized Neural Network",
        ["Dense 16 → 64 → 32 → 4", "Quantization-Aware Training (Q8.8)"], "#f4b6b6", fs=10.5)
s = box(C2, r2 - 1.85, W, 1.95, None, "RBF-Kernel SVM",
        ["K(z,sᵢ) = exp(−γ‖z − sᵢ‖²)", "One-vs-one, 4 classes (6 pairs)",
         "C, γ tuned on 2 hp validation", "Max-margin boundary + score"], "#ffe08a", new=True, fs=10.5)
nx = C3 - W/2; ny = r2 - 0.55 - 0.775
poly([(nx, ny), (nx - 0.35, ny), (nx - 0.35, r2 - 0.775), (C2 + W/2, r2 - 0.775)])
poly([(nx, ny), (nx - 0.35, ny), (nx - 0.35, r2 - 1.85 - 0.975), (C2 + W/2, r2 - 1.85 - 0.975)], NEWC)
b6 = box(C1, r2 - 0.4, W, 2.25, "Model Export", "Parameter Export (Q8.8 headers)",
         ["NN weights and biases", "SVM support vectors sᵢ, dual\ncoefficients αᵢ, biases",
          "exp(−t) look-up table (ROM)"], "#b8e9f5", upd=True, fs=10.5)
ex = C1 + W/2
poly([(C2 - W/2, r2 - 0.775), (ex + 0.35, r2 - 0.775), (ex + 0.35, r2 - 1.4), (ex, r2 - 1.4)])
poly([(C2 - W/2, r2 - 2.825), (ex + 0.35, r2 - 2.825), (ex + 0.35, r2 - 1.55), (ex, r2 - 1.55)], NEWC)

# Row 3
r3 = 5.25; h3 = 2.35
b7 = box(C1, r3, W, h3, "HLS Implementation", "Vitis HLS (C++, ap_fixed)",
         ["Feature extractor, shared FFT", "Dense engine (3 DSP)", "RBF kernel engine: distance\nunit + exp LUT + OvO sums",
          "Pipeline (II=1), ALLOCATION"], "#f6c49a", upd=True, fs=10.5)
arrow((C1, r2 - 0.4 - 2.25), (C1, r3 + 0.6))
b8 = box(C2, r3, W, h3, "RTL Generation", "RTL Generation",
         ["Convert HLS code to RTL", "C sim + C/RTL co-sim:", "bit-match vs Python model\n(dense and SVM)"],
         "#dcdcdc", fs=10.5)
b9 = box(C3, r3, W, h3, "Hardware Deployment", "PYNQ-Z2 FPGA Deployment",
         ["Bitstream + .hwh, 50 MHz", "AXI master: window from DDR", "AXI-Lite: rpm in;\nclass, margin, reject out"],
         "#b3ecf2", upd=True, fs=10.5)
arrow((C1 + W/2, r3 - h3/2), (C2 - W/2, r3 - h3/2))
arrow((C2 + W/2, r3 - h3/2), (C3 - W/2, r3 - h3/2))

# Row 4
r4 = 1.95 + 0.25; w4 = 7.2
b10 = box(C2, r4 + 0.05, w4, 2.05, "Decision Fusion and Inference", "Real-Time Bearing Fault Prediction",
          ["SVM one-vs-one vote → class (dense NN as cross-check)",
           "Margin = top score − 2nd score → confidence",
           "Reject flag when margin or max kernel value is low",
           "Output: Normal, Inner, Outer, Ball  /  Reject"], "#c5e8b0", new=True, fs=10.5)
poly([(C3, r3 - h3), (C3, r4 + 0.05 - 1.0), (C2 + w4/2, r4 + 0.05 - 1.0)])

# legend
ax.add_patch(FancyBboxPatch((0.35, 0.12), 0.5, 0.28, boxstyle="round,pad=0.02", fc="#ffe08a", ec=NEWC, lw=2.4))
ax.text(1.0, 0.26, "new / updated for RBF-SVM", va="center", fontsize=11)
ax.plot([4.1, 4.8], [0.26, 0.26], color=NEWC, lw=2.2); ax.text(4.95, 0.26, "SVM data path", va="center", fontsize=11)
plt.savefig("Proposed_Methodology_RBF_SVM.png", dpi=200, bbox_inches="tight", facecolor="white")
