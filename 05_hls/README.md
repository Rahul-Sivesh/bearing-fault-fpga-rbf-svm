# Step 6: HLS IP with SVM z-score stream

`src/` is the deployed HLS design plus one addition: `svm_zscores()`.
- It applies log1p to features 8–15, then z = (f − μ)·(1/σ), rounded to Q8.8.
- It writes 16 beats to the new AXI-Stream port `z_out`, with TLAST on the 16th beat.
- The NN path and the AXI-Lite register map are unchanged: return at 0x10, window address at 0x18/0x1C, rpm at 0x24.

Details: [`README_step6_package.md`](README_step6_package.md).
The prompt given to Antigravity to run Vitis: [`ANTIGRAVITY_PROMPT_STEP6.md`](ANTIGRAVITY_PROMPT_STEP6.md).

| Folder | Content |
|---|---|
| `src/` | HLS source + testbench (`bearing_fault_hls_tb.cpp`) |
| `testbench_data/` | `tb_windows.bin` (5,887 windows, int16 Q8.8), `tb_meta.txt`, `svm_model.npz` |
| `reference_outputs/` | `hls_out.txt` and C-sim log from the reference run |
| `exported_ip/` | Exported Vivado IP (`bit_edu_hls_bearing_fault_classify_1_1.zip`) |
| `csim_shim/` | Minimal `hls_math.h` / `hls_stream.h` / `ap_axi_sdata.h` for a g++ build outside Vitis (needs Xilinx's `ap_fixed` headers) |

## Verified results

| Check | Result |
|---|---|
| C-sim: NN on 3 hp test | 1,466 / 1,534 = 95.57 % (same as the deployed board) |
| C-sim: z_out framing | 0 errors |
| HLS z vs Python z | median 0, max 2 LSB |
| RBF-SVM on HLS z | 98.17 %, false UNKNOWN 1.89 % |
| C/RTL co-sim | PASS, 172,935–172,950 cycles |
| HLS LUT estimate | 102 % (over-estimate; 57 % after implementation) |
