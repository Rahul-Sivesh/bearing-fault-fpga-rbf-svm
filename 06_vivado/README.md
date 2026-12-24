# Step 7: Vivado system (Vivado 2023.2)

The system was built in batch mode by Antigravity using [`ANTIGRAVITY_PROMPT_STEP7.md`](ANTIGRAVITY_PROMPT_STEP7.md).

## Block design

![Block design](block_design.png)

| Connection | Path |
|---|---|
| Control | Zynq `M_AXI_GP0` → `ps7_0_axi_periph` → M00 HLS `s_axi_control`, M01 `svm_top_0` `s_axi` |
| Data | HLS `m_axi_gmem` → `axi_mem_intercon` → Zynq `S_AXI_HP0` (DDR) |
| Features to SVM | HLS `z_out` → `svm_top_0` `s_axis` |
| Clock / reset | `FCLK_CLK0` 50 MHz everywhere; `rst_ps7_0_50M/peripheral_aresetn` |

## Address map

| IP | Base | Range |
|---|---|---|
| `bearing_fault_classify_0` (HLS) | 0x4000_0000 | 64 KB |
| `svm_top_0` (RTL SVM) | 0x4001_0000 | 64 KB |

## Results (post-implementation)

| Resource | Used | % | of which HLS IP | of which svm_top |
|---|---|---|---|---|
| LUT | 30,292 | 56.94 | 27,935 | 1,641 |
| FF | 21,941 | 20.62 | 19,800 | 1,175 |
| DSP48E1 | 145 | 65.91 | 142 | 3 |
| BRAM (36 Kb) | 31.5 | 22.50 | 30 | 1.5 |

- **Timing at 50 MHz:** WNS +3.331 ns, WHS +0.028 ns, TNS 0. **DRC:** 0 errors.
- **Power:** Vivado vectorless estimate, 1.707 W total (PS7 1.256 W), PL dynamic 0.305 W. Not a measurement.
- **Critical warnings PSU-1…4** (negative DQS delays) come from the PYNQ-Z2 DDR preset and are harmless.
- **Fix applied during the build:** `svm_top` reset association (`ASSOCIATED_RESET rst_n`). Without it, the SVM was optimized away.

The outputs `svm_system.bit` and `svm_system.hwh` (the PYNQ overlay) and `system_bd.tcl` are on the build PC and still need to be added to `overlay/`.
