# Antigravity prompt — Step 6: Vitis HLS (feature extractor + SVM z-score stream)

Copy everything below the line into Antigravity. Open the unzipped `step6_hls` folder as the workspace first.

---

You are working in a Vitis HLS 2023.2 project folder on Windows (Vivado/Vitis 2023.2 installed under `C:\Xilinx`).
Target board: PYNQ-Z2, part `xc7z020clg400-1`.

## Context
`bearing_fault_hls.cpp` is a verified bearing-fault feature extractor + dense neural network (top function
`bearing_fault_classify`). Step 6 added ONE function, `svm_zscores()`, and ONE output port `z_out`
(AXI4-Stream, 16 beats of int16 Q8.8 z-scores, TLAST on beat 16) that feeds a separate RTL SVM engine.
All source changes are already made and already verified by C simulation outside Vitis. Your job is only to
build, verify and export it with Vitis HLS.

## Strict rules
1. Do NOT change any algorithm, data type, pragma, constant or header content in these files:
   `bearing_fault_hls.cpp`, `bearing_fault_hls.h`, `bearing_fault_hls_types.h`, `fft_twiddle_wide.h`,
   `svm_feat_norm_log.h`, `bearing_model_weights_q88.h`, `bearing_feat_norm_wide_q24_8.h`,
   `hls_test_vectors.h`, `bearing_fault_hls_tb.cpp`.
2. If the tool reports an ERROR that truly needs a source edit (for example an include path), make the
   smallest possible edit, and list every edited line in your final report with the reason. Never edit
   to "improve" anything.
3. Do not delete or regenerate `tb_windows.bin` / `tb_meta.txt`.
4. Do not judge success yourself from "no errors" — use the acceptance criteria below and report the
   exact numbers.

## Tasks
1. Open a terminal with the Xilinx environment: run `C:\Xilinx\Vitis_HLS\2023.2\settings64.bat`
   (adjust the path if Vitis HLS is installed elsewhere; tell me which path you used).
2. Create `run_hls.tcl` in the workspace with exactly this flow, then run `vitis_hls -f run_hls.tcl`
   and save the full console output to `hls_run_log.txt`:
   ```tcl
   open_project -reset bearing_svm_hls
   set_top bearing_fault_classify
   add_files bearing_fault_hls.cpp
   add_files -tb bearing_fault_hls_tb.cpp
   add_files -tb hls_test_vectors.h
   add_files -tb tb_windows.bin
   add_files -tb tb_meta.txt
   open_solution -reset solution1 -flow_target vivado
   set_part xc7z020clg400-1
   create_clock -period 15 -name default
   csim_design
   csynth_design
   cosim_design -argv "20" -trace_level none
   export_design -format ip_catalog -vendor bit.edu -library hls -version 1.1 -display_name "bearing_fault_classify_svm"
   exit
   ```
3. After C simulation, copy `bearing_svm_hls/solution1/csim/build/hls_out.txt` to the workspace root
   and run (Python 3 with numpy):
   `python check_hls_out.py hls_out.txt svm_model.npz features.npz`
   (`svm_model.npz` and `features.npz` are in the workspace; if `features.npz` is missing, run it
   without the last argument.)

## Acceptance criteria (report each value)
| Check | Where | Must be |
|---|---|---|
| Part 1 regression | csim log | `10/10` |
| NN accuracy on 3 hp test | csim log | `1466/1534` |
| AXI-Stream framing errors | csim log | `0` |
| csim result | csim log | `PASS` |
| SVM class accuracy | check_hls_out.py | ≈ 98.17 % (≥ 97.5 %) |
| flagged UNKNOWN (false alarm) | check_hls_out.py | ≈ 1.89 % (1–3 %) |
| faulty windows called Normal | check_hls_out.py | `0` |
| C synthesis | csynth report | no errors; report latency (cycles), estimated clock (ns), LUT / FF / DSP / BRAM_18K |
| C/RTL co-simulation (20 windows) | cosim report | `PASS` |
| IP export | `bearing_svm_hls/solution1/impl/ip/*.zip` | file exists |
| Interfaces of the exported IP | csynth report "Interface" section | `s_axi_control`, `m_axi_gmem`, and an AXI4-Stream `z_out` with TDATA 16 bit and TLAST |

## Final report to give me
1. The table above with the measured value of every row.
2. The csynth "Performance & Resource Estimates" and "Interface" sections, pasted as text.
3. The full path of the exported IP `.zip`.
4. Every source edit you made (file, line, before → after, reason) — or "no source edits".
5. Any WARNING lines from csynth that mention `z_out`, `svm_zscores` or `log`.

Expected run time: C simulation of 5,887 windows takes several minutes; C synthesis 10–30 minutes;
co-simulation of 20 windows 10–30 minutes. Do not interrupt them.
