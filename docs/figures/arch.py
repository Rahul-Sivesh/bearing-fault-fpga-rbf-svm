import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

fig, ax = plt.subplots(figsize=(20, 16))
ax.set_xlim(0, 20); ax.set_ylim(-5.1, 12.6); ax.axis("off")
RED = "#c0392b"; DK = "#2c3e50"

def box(x0, y0, x1, y1, title, lines=(), fc="#ffffff", new=False, fs=9.6, tfs=11, ec=None, lw=None, ls="-", tc="#111"):
    ec = ec or (RED if new else DK); lw = lw or (2.4 if new else 1.4)
    ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x0+0.12, y1-0.1, title, ha="left", va="top", fontsize=tfs, weight="bold", color=tc)
    y = y1 - 0.48
    for l in lines:
        ax.text(x0+0.14, y, l, ha="left", va="top", fontsize=fs, color="#222")
        y -= 0.3
    if new:
        ax.text(x1-0.06, y1-0.06, "NEW", ha="right", va="top", fontsize=8, weight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc=RED, ec=RED))

def arr(p, q, c=DK, lw=1.8, txt=None, tpos=0.5, toff=(0, 0.12), ha="center", fs=8.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=lw, color=c))
    if txt:
        x = p[0] + (q[0]-p[0])*tpos + toff[0]; y = p[1] + (q[1]-p[1])*tpos + toff[1]
        ax.text(x, y, txt, ha=ha, va="bottom", fontsize=fs, color=c)

def path(pts, c=DK, lw=1.8):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=lw)
    arr(pts[-2], pts[-1], c, lw)

ax.text(10, 12.35, "Hardware Architecture of the Proposed Bearing Fault Diagnosis System on the PYNQ-Z2 (Zynq-7000 xc7z020)",
        ha="center", va="center", fontsize=15, weight="bold")

# ---------------- PS ----------------
ax.add_patch(Rectangle((0.2, 0.3), 5.2, 11.5, fc="#eaf4fb", ec=DK, lw=2))
ax.text(2.8, 11.6, "PROCESSING SYSTEM (PS)", ha="center", va="top", fontsize=13, weight="bold", color="#1f4e79")
box(0.45, 7.7, 5.15, 11.05, "ARM Cortex-A9 ×2 (667 MHz)",
    ["PYNQ Linux + Jupyter notebook", "Python driver (Overlay API):",
     "  • pynq.allocate → window buffer", "  • write addr, rpm, reject_thr",
     "  • AP_START, poll AP_DONE", "  • read class, margin, reject, agree",
     "Latency timer (end-to-end, per window)"], "#d6eaf8")
box(0.45, 5.55, 5.15, 7.35, "ARM software baseline",
    ["Same features + classifier in C", "Runs on core 1 (taskset)", "→ speed-up and energy vs FPGA"],
    "#fdebd0", new=True)
box(0.45, 2.5, 5.15, 5.2, "DDR3 512 MB (via DDR controller)",
    ["Window buffers, 2048 × Q8.8 (4 KB)", "Physically contiguous (CMA)",
     "Test set: 1,534 windows + rpm", "Live replay: 12 kHz stream, hop 1024"], "#e8f8f5")
box(0.45, 0.55, 5.15, 2.15, "Clock and reset",
    ["FCLK_CLK0 = 50 MHz (I/O PLL)", "FCLK_RESET0_N"], "#f4f6f7")
# PS ports
for y, lab in [(9.9, "M_AXI_GP0"), (5.0, "S_AXI_HP0")]:
    ax.add_patch(Rectangle((5.25, y-0.28), 0.3, 0.56, fc=DK, ec=DK))
    ax.text(5.7, y+0.35, lab, ha="center", va="bottom", fontsize=8.2, weight="bold", color=DK, rotation=90)

# ---------------- Interconnect ----------------
box(5.85, 9.2, 7.75, 10.6, "AXI Interconnect", ["ps7_0_axi_periph", "AXI4-Lite, 32-bit"], "#fef9e7", fs=8.8, tfs=9.8)
box(5.85, 4.3, 7.75, 5.7, "AXI SmartConnect", ["axi_mem_intercon", "AXI4 burst, 64-bit"], "#fef9e7", fs=8.8, tfs=9.8)
box(5.85, 0.9, 7.75, 2.3, "proc_sys_reset", ["sync reset to", "50 MHz domain"], "#f4f6f7", fs=8.8, tfs=9.8)
arr((5.55, 9.9), (5.85, 9.9))
arr((5.85, 5.0), (5.55, 5.0))
path([(5.4, 1.35), (5.85, 1.35)])
path([(7.75, 1.6), (8.15, 1.6)])

# ---------------- PL ----------------
ax.add_patch(Rectangle((8.15, 0.3), 11.6, 11.5, fc="#fbfcfc", ec=DK, lw=2))
ax.text(13.95, 11.6, "PROGRAMMABLE LOGIC (PL) — HLS IP: bearing_fault_classify (50 MHz)", ha="center", va="top",
        fontsize=13, weight="bold", color="#7b241c")
# PL ports
ax.add_patch(Rectangle((8.05, 4.72), 0.3, 0.56, fc="#7b241c")); ax.text(8.45, 5.12, "m_axi_gmem", fontsize=8.8, weight="bold", color="#7b241c")
ax.add_patch(Rectangle((8.05, 9.62), 0.3, 0.56, fc="#7b241c")); ax.text(8.45, 10.28, "s_axi_control", fontsize=8.8, weight="bold", color="#7b241c")
arr((7.75, 9.9), (8.05, 9.9))
arr((8.05, 5.0), (7.75, 5.0))

# Control register file
box(8.5, 8.3, 10.9, 9.95, "Control regs", ["CTRL, rpm, reject_thr", "addr, class, margin,", "reject, agree"], "#fdf2e9", fs=8.6, tfs=9.8)
arr((8.35, 9.9), (8.5, 9.6))

# Window buffer
box(8.5, 5.9, 10.9, 7.9, "Window buffer", ["BRAM 2048 × Q8.8", "1 burst read / window", "(WIN_BUF_LOOP, II=1)"], "#e8f8f5", fs=8.6, tfs=9.8)
path([(8.35, 4.85), (9.9, 4.85), (9.9, 5.9)], c="#117864")
ax.text(9.98, 5.25, "window", fontsize=8.4, color="#117864")

# Time-domain stats
box(11.3, 9.4, 15.2, 11.05, "Time-domain statistics (8)",
    ["RMS, std, kurtosis, skewness,", "peak-to-peak, crest, shape, impulse",
     "2 passes, running sums (big_acc_t)"], "#d5f5e3", fs=8.8, tfs=10)
path([(10.9, 7.6), (11.05, 7.6), (11.05, 10.2), (11.3, 10.2)])

# Spectral chain
ax.add_patch(FancyBboxPatch((11.25, 6.95), 5.95, 2.15, boxstyle="round,pad=0.02", fc="#fcf3cf", ec="#b7950b", lw=1.3, ls=(0, (4, 2))))
ax.text(11.35, 9.0, "Envelope path — 1 shared radix-2 FFT core, 3 calls (ALLOCATION limit=1)",
        fontsize=8.6, va="top", color="#7d6608", weight="bold")
chain = ["FFT #1\nX[k]", "Hilbert\nmask", "IFFT #2\nz[k]", "|z| − mean\nenvelope", "FFT #3\n|E[k]|"]
xs = [11.4 + i*1.17 for i in range(5)]
for i, (x, t) in enumerate(zip(xs, chain)):
    fc = "#f9e79f" if t.startswith(("FFT", "IFFT")) else "#fef9e7"
    ax.add_patch(FancyBboxPatch((x, 7.1), 0.98, 1.35, boxstyle="round,pad=0.02", fc=fc, ec=DK, lw=1.2))
    ax.text(x+0.49, 7.78, t, ha="center", va="center", fontsize=8.5)
    if i: arr((xs[i-1]+0.98, 7.78), (x, 7.78), lw=1.4)
arr((10.9, 7.3), (11.4, 7.3), lw=1.4)

# Centroid/energy and band energy
box(11.3, 4.75, 13.2, 6.45, "Raw spectrum (2)", ["Spectral centroid", "Total spectral energy"], "#d5f5e3", fs=8.6, tfs=9.6)
arr((11.89, 7.1), (11.89, 6.45), lw=1.4)
box(13.55, 4.75, 17.2, 6.45, "Speed-aware band energy",
    ["f_r = rpm/60 → BPFO, BPFI, f_B, 2×", "+ BPFI ± f_r sidebands  (8 bands)", "±8 Hz, 1 shared unit, 1 bin/cycle"],
    "#d5f5e3", new=True, fs=8.5, tfs=9.6)
arr((16.57, 7.1), (16.57, 6.45), lw=1.4)
path([(10.9, 8.6), (11.1, 8.6), (11.1, 6.75), (13.4, 6.75), (13.4, 5.6), (13.55, 5.6)], c="#a04000", lw=1.3)
ax.text(11.15, 6.8, "rpm", fontsize=8.4, color="#a04000")

# Feature vector bank
box(17.55, 4.75, 19.5, 11.05, "Feature\nvector", ["", "18 features", "", "8 time", "+ 8 envelope", "  bands", "+ 2 spectrum", "", "raw_feat_t", "<48,24>"],
    "#e8daef", fs=8.8, tfs=10)
arr((15.2, 10.2), (17.55, 10.2), lw=1.4)
path([(17.2, 5.6), (17.55, 5.6)], lw=1.4)
path([(12.25, 4.75), (12.25, 4.55), (17.35, 4.55), (17.35, 5.2), (17.55, 5.2)], lw=1.3)

# Z-score
box(17.55, 2.6, 19.5, 4.3, "Z-score", ["(f − μ) / σ", "μ, σ ROM Q24.8", "→ Q8.8"], "#e8daef", fs=8.6, tfs=9.8)
arr((18.5, 4.75), (18.5, 4.3), lw=1.6)

# RBF-SVM engine
box(13.0, 1.85, 17.2, 4.25, "RBF-SVM engine",
    ["SV ROM (BRAM): n_SV × 18 × Q8.8, α, b", "Distance unit: Σ (z_j − s_ij)²   (II=1)",
     "exp(−γ d²) LUT, 1024 × 16-bit", "One-vs-one: 6 accumulators → votes", "Outputs: class scores, max K"],
    "#ffe08a", new=True, fs=8.5, tfs=10)
box(13.0, 0.5, 17.2, 1.55, "Dense NN 18-64-32-4 (QAT, Q8.8)", ["3 DSP, inner-loop pipelined — cross-check"], "#f5b7b1", fs=8.5, tfs=9.4)
path([(17.55, 3.4), (17.38, 3.4), (17.2, 3.4)], c=RED, lw=1.8)
path([(17.55, 2.8), (17.38, 2.8), (17.38, 1.0), (17.2, 1.0)], lw=1.5)

# Decision unit
box(8.5, 0.5, 12.6, 4.25, "Decision & reject unit",
    ["class   = OvO vote winner", "margin  = top − 2nd score",
     "reject  = margin < reject_thr", "          OR max K < τ", "agree   = (SVM class == NN class)",
     "→ Normal / Inner / Outer / Ball", "   or REJECT (unknown fault)", "", "→ written to result registers", "   in s_axi_control"], "#c5e8b0", new=True, fs=8.6, tfs=10)
arr((13.0, 3.0), (12.6, 3.0), c=RED, lw=1.8)
arr((13.0, 1.0), (12.6, 1.0), lw=1.5)


# ---------------- Bottom: external + register map ----------------
box(0.2, -1.6, 3.0, -0.2, "Host PC", ["Ethernet → Jupyter", "Vivado / Vitis HLS 2023.2"], "#f4f6f7", fs=8.6, tfs=9.8)
box(3.2, -1.6, 5.9, -0.2, "USB power meter", ["Board 5 V input:", "idle vs running → mJ/decision"], "#fdebd0", new=True, fs=8.6, tfs=9.8)
box(0.2, -4.4, 5.9, -1.9, "Run sequence (per window)",
    ["1  Python copies window (Q8.8) to DDR buffer", "2  writes addr, rpm, reject_thr; sets AP_START",
     "3  IP burst-reads window over m_axi → HP0", "4  features → z-score → RBF-SVM + NN → decision",
     "5  AP_DONE; Python reads class, margin, reject, agree", "6  compare with label and C-sim; log latency"],
    "#fbfcfc", fs=8.6, tfs=10)

# register table
tx, ty = 6.3, -0.2
ax.text(tx, ty, "s_axi_control register map", fontsize=11, weight="bold", va="top")
rows = [("Register", "Dir", "Format", "Function", "Status"),
        ("CTRL (0x00)", "R/W", "bits", "AP_START / DONE / IDLE / READY", "existing"),
        ("window addr (0x18, 0x1C)", "W", "64-bit", "DDR address of the window", "existing"),
        ("rpm (0x24)", "W", "int32", "Shaft speed → fault frequencies", "existing"),
        ("ap_return (0x10)", "R", "int32", "Class 0–3 (normal, inner, outer, ball)", "existing"),
        ("reject_thr", "W", "Q8.8", "Margin threshold for reject", "NEW"),
        ("margin", "R", "Q8.8", "Top score − 2nd score (confidence)", "NEW"),
        ("reject", "R", "1 bit", "1 = unknown / low-confidence window", "NEW"),
        ("agree", "R", "1 bit", "SVM and NN agree", "NEW")]
cols = [0, 3.4, 4.3, 5.4, 11.0]
for r, row in enumerate(rows):
    y = ty - 0.5 - r*0.42
    if r == 0:
        ax.add_patch(Rectangle((tx-0.05, y-0.3), 13.0, 0.42, fc="#d5d8dc", ec="none"))
    elif r % 2 == 0:
        ax.add_patch(Rectangle((tx-0.05, y-0.3), 13.0, 0.42, fc="#f4f6f7", ec="none"))
    for c, cell in enumerate(row):
        col = RED if (cell == "NEW") else "#111"
        ax.text(tx + cols[c], y - 0.09, cell, fontsize=9, va="center", color=col,
                weight="bold" if (r == 0 or cell == "NEW") else "normal")
ax.text(tx, ty - 0.5 - len(rows)*0.42 - 0.02,
        "New register offsets are assigned by Vitis HLS — read them from xbearing_fault_classify_hw.h after synthesis.",
        fontsize=8.6, style="italic", va="top", color="#555")

# legend
ax.add_patch(FancyBboxPatch((14.4, -4.95), 0.45, 0.25, boxstyle="round,pad=0.02", fc="#ffe08a", ec=RED, lw=2.2))
ax.text(15.0, -4.82, "new for RBF-SVM / reject", fontsize=9.5, va="center")
ax.plot([17.3, 17.9], [-4.82, -4.82], color=RED, lw=2); ax.text(18.0, -4.82, "SVM path", fontsize=9.5, va="center")

plt.savefig("PYNQ_Z2_Architecture_RBF_SVM.png", dpi=180, bbox_inches="tight", facecolor="white")
