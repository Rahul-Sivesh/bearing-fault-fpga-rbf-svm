# Antigravity prompt — Step 7: Vivado block design, implementation, bitstream (PYNQ-Z2)

Copy everything below the line into Antigravity. Use `C:\Projects\S5_Project\rbf_svm` as the workspace.

---

You are building a Vivado 2023.2 hardware design for a **PYNQ-Z2 board (Zynq-7020, part xc7z020clg400-1)**,
on Windows, with Vivado installed under `C:\Xilinx\Vivado\2023.2`.
Work only inside `C:\Projects\S5_Project\rbf_svm\vivado` (create it if it does not exist; if it already contains files, do not delete them). Do everything with a Tcl script
(`C:\Projects\S5_Project\rbf_svm\vivado\build_step7.tcl`) run in Vivado batch mode, so the build is reproducible. Save the full console output
to `C:\Projects\S5_Project\rbf_svm\vivado\build_log.txt`.

## Inputs (all already verified — do not modify them)
1. **HLS IP** (feature extractor + dense NN, outputs SVM z-scores on AXI-Stream `z_out`):
   `C:\Projects\S5_Project\rbf_svm\vitis_antigravity\step6_hls\bearing_svm_hls\solution1\impl\ip\bit_edu_hls_bearing_fault_classify_1_1.zip`
   → unzip it into `C:\Projects\S5_Project\rbf_svm\vivado\ip_repo\bearing_fault_classify` and add `C:\Projects\S5_Project\rbf_svm\vivado\ip_repo` as an IP repository.
   Its interfaces: `s_axi_control` (AXI4-Lite slave), `m_axi_gmem` (AXI4 master, 64-bit address),
   `z_out` (AXI4-Stream master, TDATA 16 bit, TLAST, TKEEP, TSTRB), `ap_clk`, `ap_rst_n`, `interrupt`.
2. **RTL SVM engine** (Verilog, verified bit-exact in simulation):
   folder `C:\Projects\S5_Project\rbf_svm\svm_rtl_step5\svm_rtl_step5\`
   - design files: `rtl\svm_core.v`, `rtl\svm_top.v` (top module `svm_top`)
   - memory init files (REQUIRED for synthesis): `sim\sv.mem`, `sim\alpha.mem`, `sim\bias.mem`,
     `sim\exp_hi.mem`, `sim\exp_lo.mem`
   Its ports: `clk`, `rst_n` (active-low, synchronous), AXI4-Stream slave `s_axis_tdata[15:0]`,
   `s_axis_tvalid`, `s_axis_tready`, `s_axis_tlast`; AXI4-Lite slave `s_axi_*` (7-bit address, 32-bit data);
   output `done_irq`.

## Strict rules
1. Do NOT edit `svm_core.v`, `svm_top.v`, any `.mem` file, or anything inside the HLS IP.
2. Do NOT re-run Vitis HLS.
3. The Zynq processing system MUST be configured from the **official PYNQ-Z2 board preset**
   (board part `tul.com.tw:pynq-z2:part0:1.0`). Never type DDR or MIO settings by hand.
   - First check `get_board_parts *pynq-z2*`.
   - If missing, install the PYNQ-Z2 board files: try Vivado's board store
     (`xhub::refresh_catalog [xhub::get_xstores xilinx_board_store]` then
     `xhub::install [xhub::get_xitems *pynq-z2*]`); if that fails, download the official TUL PYNQ-Z2
     board files and copy the `pynq-z2` folder into `C:\Xilinx\Vivado\2023.2\data\boards\board_files\`.
   - If the board part still cannot be found: **STOP and report** — do not continue with a bare part number,
     because a Zynq with wrong DDR settings will not boot.
4. If any step fails, report the exact error; make only the smallest change needed and list it.

## Build steps (in `build_step7.tcl`)
1. `create_project svm_system C:/Projects/S5_Project/rbf_svm/vivado/svm_system -part xc7z020clg400-1 -force`,
   set `board_part` to the PYNQ-Z2 board part, set the IP repo path, `update_ip_catalog`.
2. Add design sources: `svm_core.v`, `svm_top.v`, and the five `.mem` files
   (set their `file_type` to `Memory Initialization Files` if Vivado does not do so automatically).
3. Create block design `system`:
   - `processing_system7_0`: run block automation with `apply_board_preset "1"`, then set
     `CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {50}` and `CONFIG.PCW_USE_S_AXI_HP0 {1}`.
     Keep M_AXI_GP0 enabled.
   - `bearing_fault_classify_0`: the HLS IP from the repo.
   - `svm_top_0`: add the RTL as a **module reference** (`create_bd_cell -type module -reference svm_top svm_top_0`).
     Check that Vivado inferred `s_axi` as AXI4-Lite slave, `s_axis` as AXI4-Stream slave, `clk` as clock and
     `rst_n` as an active-low reset associated with `s_axi` and `s_axis`. If an inference is missing, set it
     with the smallest possible change in the Tcl (interface/port properties), and report it.
   - Connect `bearing_fault_classify_0/z_out` → `svm_top_0/s_axis` with `connect_bd_intf_net`.
     (A HAS_TKEEP/HAS_TSTRB mismatch warning here is expected and acceptable: the SVM ignores TKEEP/TSTRB,
     and every z_out beat carries full 16-bit data. Report it, do not "fix" it.)
   - Run connection automation:
     `bearing_fault_classify_0/s_axi_control` and `svm_top_0/s_axi` → PS `M_AXI_GP0` (AXI-Lite, via
     interconnect/smartconnect), `bearing_fault_classify_0/m_axi_gmem` → PS `S_AXI_HP0`.
     All clocks = `FCLK_CLK0` (50 MHz); resets from one `proc_sys_reset` driven by `FCLK_RESET0_N`.
   - Leave `interrupt` and `done_irq` unconnected (the software polls).
   - `assign_bd_address`; make sure both AXI-Lite slaves get a 64 KB range in the 0x4000_0000 region and
     `m_axi_gmem` sees the full DDR (`processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM`).
   - `validate_bd_design` — must have **0 errors**. Save the design.
4. Export for documentation: `write_bd_tcl -force C:/Projects/S5_Project/rbf_svm/vivado/system_bd.tcl` and
   `write_bd_layout -force -format png C:/Projects/S5_Project/rbf_svm/vivado/system_block_design.png` (if PNG export is unsupported, use PDF).
5. Create the HDL wrapper, set it as top, run `launch_runs synth_1 -jobs 4`, wait, then
   `launch_runs impl_1 -to_step write_bitstream -jobs 4`, wait.
6. After implementation, open the implemented design and write reports into `C:\Projects\S5_Project\rbf_svm\vivado\reports\`:
   `report_utilization -hierarchical` (also the flat summary), `report_timing_summary`, `report_power`,
   `report_drc`.
7. Copy the outputs into `C:\Projects\S5_Project\rbf_svm\vivado\overlay\` with the SAME base name:
   - `C:\Projects\S5_Project\rbf_svm\vivado\svm_system\svm_system.runs\impl_1\system_wrapper.bit` → `overlay\svm_system.bit`
   - `C:\Projects\S5_Project\rbf_svm\vivado\svm_system\svm_system.gen\sources_1\bd\system\hw_handoff\system.hwh` → `overlay\svm_system.hwh`

## Acceptance criteria (report the measured value of every row)
| Check | Where | Must be |
|---|---|---|
| Board part used | build log | `tul.com.tw:pynq-z2:part0:1.0` |
| validate_bd_design | build log | 0 errors (list critical warnings) |
| `$readmemh` in synthesis | synth log (`C:\Projects\S5_Project\rbf_svm\vivado\svm_system\svm_system.runs\synth_1\runme.log`) | **no** "could not open" / "file not found" messages for any `.mem` file |
| SVM memories implemented | hierarchical utilization | `svm_top_0` uses Block RAM (expected ~2–4 BRAM tiles) and ~2–4 DSP |
| Timing | timing summary | WNS ≥ 0, WHS ≥ 0, TNS = 0, at FCLK_CLK0 = 50 MHz (20 ns) |
| Utilization, whole design | utilization report | report LUT / FF / DSP / BRAM with %, must fit (LUT < 85 %); expected ≈ 55–65 % LUT, ≈ 145 DSP |
| Utilization per block | hierarchical report | LUT/FF/DSP/BRAM for `bearing_fault_classify_0` and `svm_top_0` |
| Power | power report | total on-chip power, PS7 power, dynamic power of the PL |
| DRC | DRC report | 0 errors |
| Bitstream | overlay folder | `svm_system.bit` and `svm_system.hwh` exist |

## Final report to give me
1. The acceptance table with measured values.
2. The **address map** (Address Editor): base address and range of `bearing_fault_classify_0/s_axi_control`
   and `svm_top_0/s_axi`, and the DDR mapping of `m_axi_gmem`.
3. The flat utilization summary and the per-block rows for `bearing_fault_classify_0` and `svm_top_0`.
4. The timing summary lines (WNS, TNS, WHS, THS) and the worst setup path (start point, end point, slack).
5. All CRITICAL WARNINGs from validation, synthesis and implementation (verbatim).
6. Every change you made to the plan above (or "none").
7. Paths of: `overlay\svm_system.bit`, `overlay\svm_system.hwh`, `system_bd.tcl`, the block design image,
   and the reports folder.

Expected run time: synthesis 10–25 min, implementation + bitstream 20–45 min. Do not interrupt the runs.
