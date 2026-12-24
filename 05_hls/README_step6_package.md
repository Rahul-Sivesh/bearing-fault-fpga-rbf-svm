# Step 6 — HLS feature extractor + SVM z-score stream

## What changed in the HLS IP (everything else is byte-for-byte your deployed design)
1. `svm_zscores()` — new: log1p on features 8–15, z = (f′ − μ)·(1/(σ + 2⁻⁸)) (multiply, no divider),
   rounded/saturated to Q8.8 exactly like the step 4 golden model, written to …
2. `z_out` — new AXI4-Stream output, 16 beats (one z-score each), TLAST on the 16th → RTL SVM engine.
3. `svm_feat_norm_log.h` — new: the SVM's μ and 1/σ (from step 4). The dense NN keeps its old constants.
4. Top function now `int bearing_fault_classify(fixed_t window[2048], int rpm, hls::stream<axis16_t> &z_out)`.
   Return value is still the dense-NN class.
5. Testbench: original 10-vector regression + all 5,887 windows → `hls_out.txt` (NN class, 16 z, 16 raw features).

`bearing_fault_hls_types.h` and `fft_twiddle_wide.h` were rebuilt from the report (Appendix II, Table 4.1,
Q1.20 twiddles). Proof that they equal the lost originals: compiled with your final `.cpp`, they reproduce
the deployed design's C-simulation features (`csim_features.txt`) with **zero difference on all 160 values**
and 10/10 classes.

## Verified here (g++ with Xilinx's official ap_fixed headers = Vitis C-simulation arithmetic)
| Check | Result |
|---|---|
| Regression on the 10 original vectors (NN) | 10/10 |
| NN on 3 hp test (1,534 windows) | 1,466/1,534 = 95.57 % — identical to the board |
| AXI-Stream framing (beat count, TLAST) | 0 errors |
| HLS z vs Python z | median 0 LSB, max 2 LSB (Q8.8) |
| **RBF-SVM on HLS z (3 hp test)** | **98.17 %**, UNKNOWN false alarms **1.89 %**, faulty→Normal **0** |
| SVM output same as on Python z | 99.93 % of windows |

→ No retraining needed: the RTL engine from step 5 with the step 4 model works on the HLS z-scores.

## Files
```
bearing_fault_hls.cpp / .h            design (STEP 6 changes marked)
bearing_fault_hls_types.h             final types (rebuilt, verified)
fft_twiddle_wide.h                    Q1.20 twiddle ROM (rebuilt, verified)
svm_feat_norm_log.h                   NEW: SVM normalization
bearing_model_weights_q88.h           deployed NN weights (unchanged)
bearing_feat_norm_wide_q24_8.h        deployed NN normalization (unchanged)
hls_test_vectors.h                    original 10 test vectors
bearing_fault_hls_tb.cpp              testbench (argument = max windows, e.g. 20 for co-sim)
tb_windows.bin, tb_meta.txt           all 5,887 windows (Q8.8) + rpm/label/recording/load
make_hls_tb_data.py                   regenerates the two files above from features.npz
check_hls_out.py                      runs the SVM golden model on the HLS z-scores
svm_model.npz                         step 4 model (for check_hls_out.py)
reference_hls_out.txt, reference_csim_log.txt   my run, to compare against yours
ANTIGRAVITY_PROMPT_STEP6.md           the prompt for Vitis HLS synthesis / co-sim / IP export
```

## Note for step 8
The 24 unseen-fault recordings were saved only as features in step 2b, not as raw windows, so they
could not be pushed through the HLS C-simulation here. Step 8 needs their raw windows for the board
test anyway — a one-cell Colab export will be part of step 8.
