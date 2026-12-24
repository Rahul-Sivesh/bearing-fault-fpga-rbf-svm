# Bearing Fault Diagnosis on PYNQ-Z2 with an RTL RBF-SVM and UNKNOWN-Fault Detection

An FPGA bearing-fault classifier for the PYNQ-Z2 (Zynq-7020, `xc7z020clg400-1`) built on CWRU vibration data.
It extends the earlier NN-only accelerator with a **second classifier line**:

- **HLS IP (Vitis HLS):** windowed vibration → FFT → Hilbert transform → envelope FFT → 16 features → dense NN 16-64-32-4 (Q8.8).
  The IP now also streams the 16 SVM z-scores out over AXI-Stream (`z_out`).
- **RTL RBF-SVM engine (Verilog, `svm_top`):** 75 support vectors, γ = 2⁻⁶ (a shift), a two-table exp, 6 one-vs-one decisions.
  It adds a fifth output, **UNKNOWN**, for fault conditions the model was never trained on.

![Block design](06_vivado/block_design.png)

## Status

| Step | Content | Status |
|---|---|---|
| 1 | Feature dataset from CWRU (Colab) | Done |
| 2 | RBF-SVM training, grouped 10-fold CV, unseen-fault test, metrics, statistics | Done |
| 4 | Quantization to an integer golden model + RTL memory files | Done |
| 5 | RTL SVM engine + testbenches (Verilator and Vivado xsim) | Done: 0 mismatches |
| 6 | HLS IP modified to stream z-scores (C-sim + C/RTL co-sim) | Done |
| 7 | Vivado block design, implementation, bitstream | Done: timing met |
| 8 | Board test on the PYNQ-Z2 | **Pending** |
| 9 | Paper | Pending |

Full write-up: [`docs/reports/RBF_SVM_Version_Work_and_Verification_Report.pdf`](docs/reports/RBF_SVM_Version_Work_and_Verification_Report.pdf)

## Key results

**Split:** train on 0+1 hp (2,824 windows), validate on 2 hp (1,529), test on 3 hp (1,534).
**Unseen-fault set:** 24 recordings, 2,817 windows, never used for training.

| | RBF-SVM | Dense NN |
|---|---|---|
| Test accuracy (3 hp) | 98.24 % | 98.04 % |
| Macro F1 | 0.981 | 0.979 |
| Faulty bearing called Normal | 0 | 0 |
| Unseen-fault windows flagged UNKNOWN | 67.6 % | — |
| False UNKNOWN on known test windows | 1.9 % | — |
| Unknown-detection AUROC | **0.960** | 0.726 (softmax) |

- The two classifiers have the same accuracy on the four known classes (McNemar p = 0.607).
- The gain is in unknown detection (bootstrap AUROC difference 0.235, 95 % CI [0.086, 0.402]).

### Hardware (post-implementation, 50 MHz)

| Resource | Previous (NN only) | This design | SVM engine alone |
|---|---|---|---|
| LUT | 26,519 (49.85 %) | 30,292 (56.94 %) | 1,641 |
| FF | 19,436 (18.27 %) | 21,941 (20.62 %) | 1,175 |
| DSP | 121 (55.00 %) | 145 (65.91 %) | 3 |
| BRAM (36 Kb) | 30 (21.43 %) | 31.5 (22.50 %) | 1.5 |

- **Timing:** WNS +3.331 ns, DRC 0 errors.
- **Latency:** 172,935 cycles (3.46 ms) per window. The SVM needs 2,177 cycles (43.5 µs), which run in parallel with the NN.

## Repository layout

```
01_features/       step1_build_features.py: CWRU → windows → 16 (+2) features → features.npz
02_training/       step 2 Colab scripts (SVM + CV, unseen faults, metrics, statistics)
  results/         text and CSV outputs of those scripts
03_quantization/   step4_quantize_colab.py + outputs (RTL .mem files, HLS header, svm_model.npz, report)
04_rtl/            svm_core.v, svm_top.v, testbenches, simulation scripts, test vectors, simulation logs
05_hls/            modified HLS source, testbench, test data, reference C-sim outputs, exported IP (.zip)
06_vivado/         Antigravity prompt used to build the Vivado system, block design image, build results
data/              features.npz (known classes) and unknown_features.npz (24 unseen recordings)
docs/              figures (+ scripts that draw them) and PDF reports
```

## Reproducing

1. **Steps 1–4 (Colab).** Run the scripts in order:
   1. `01_features/step1_build_features.py`
   2. `02_training/step2_svm_colab.py`, then `step2b_…`, `step2c_…`, `step2d_…`
   3. `03_quantization/step4_quantize_colab.py`

   Each script lists the paths it expects at the top. The CWRU `.mat` files are downloaded from the CWRU website if they are missing.
2. **Step 5, RTL simulation.**
   - Verilator: `cd 04_rtl/sim && ./run_verilator.sh`
   - Vivado xsim: `run_xsim.bat` / `run_xsim.sh`

   See `04_rtl/README.md`.
3. **Step 6, HLS.**
   1. Create a Vitis HLS 2023.2 project with `05_hls/src/*` (top: `bearing_fault_classify`, part `xc7z020clg400-1`, 50 MHz).
   2. Add `testbench_data/tb_windows.bin` and `tb_meta.txt` as testbench files.
   3. Run C-sim, then `python3 check_hls_out.py hls_out.txt testbench_data/svm_model.npz`.

   See `05_hls/README.md`.
4. **Step 7, Vivado.** `06_vivado/ANTIGRAVITY_PROMPT_STEP7.md` describes the block design and checks. The bitstream and `.hwh` are not stored here yet.

## Limitations (honest)

- **No board result yet.** Step 8 is pending.
- **Two of six unseen groups are missed:** outer race @3:00 0.021″ and @12:00 0.007″ are classified as Ball/Inner instead of UNKNOWN.
- **The 0.014″ fault-size hold-out is weak** (33.4 %).
- **Single dataset (CWRU).**

## Data

[Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter), 12 kHz drive-end data.
The raw `.mat` files are not included; `data/` holds the extracted features only.
