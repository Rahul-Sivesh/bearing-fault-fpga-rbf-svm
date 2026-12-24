# Step 5 — RBF-SVM + UNKNOWN engine in Verilog

Bit-exact RTL of the step 4 integer golden model (locked model: 16 features, log1p on 8–15,
C = 256, γ = 2⁻⁶, 75 support vectors, K_THR = 61450).

## Verification status (Verilator 5.054)

| Test | Windows | Result |
|---|---|---|
| `tb_svm_core` – 3 hp test set | 1,534 | **0 mismatches** (class, UNKNOWN, max K, votes, 6 decision values) |
| `tb_svm_core` – unseen faults | 2,817 | **0 mismatches** |
| `tb_svm_top` – AXI-Stream + auto start | 1,534 + 2,817 | PASS |
| `tb_svm_top` – Z_WR register input | 50 | PASS |
| `tb_svm_top` – model reload over AXI-Lite (corrupt → detect → rewrite → match) | 50 | PASS |
| `tb_svm_top` – K_THR = 0 → no UNKNOWN | 40 | PASS |
| Checker self-test (wrong expectations / one corrupted LUT entry) | 200 | correctly FAILS |

Outputs on the test set: Normal 473, Inner 333, Outer 330, Ball 369, **UNKNOWN 29 (1.89 %)**.
Outputs on unseen faults: **UNKNOWN 1,905 (67.6 %)**, Normal 0.
Latency: **2,177 cycles = 43.5 µs at 50 MHz** per window (fixed), ≈1.3 % of the 3.46 ms pipeline.

## Files

```
rtl/svm_core.v      engine: distance → t → exp(-t) (2 LUTs + 1 multiply) → 6 one-vs-one sums → votes → class / UNKNOWN
rtl/svm_top.v       AXI4-Lite registers + AXI4-Stream input (16 × int16 z-scores) around svm_core
tb/tb_svm_core.sv   core vs golden model, every window, every field
tb/tb_svm_top.sv    system test through AXI (T1–T5 above)
tb/make_tb_vectors.py  packs step 4 expected outputs into tv_*_exp.mem
sim/                model memories (.mem), test vectors, run scripts, svm_params.vh
```

## Run it yourself

- **Vivado simulator (Windows):** open the Vivado Tcl shell, `cd` into `sim`, run `run_xsim.bat`.
  Each run ends with `RESULT: PASS`. (Linux: `run_xsim.sh`.)
- **Verilator (Linux):** `cd sim && ./run_verilator.sh`.

## Using it in Vivado (step 7)

1. Add `rtl/svm_core.v` and `rtl/svm_top.v` as design sources.
2. Add **all five model files** `sv.mem alpha.mem bias.mem exp_hi.mem exp_lo.mem` to the project
   (Add Sources → design sources, file type "Memory Initialization Files"), so `$readmemh`
   finds them in synthesis. Without them the memories synthesise as zeros.
3. Tools → Create and Package New IP → package `svm_top` (Vivado detects `s_axi_*` as AXI4-Lite and
   `s_axis_*` as AXI4-Stream). Clock `clk`, active-low reset `rst_n`.
4. Connect `s_axi` to the PS through the AXI interconnect, `s_axis` to the HLS IP's z-score stream
   (or leave it unconnected and use Z_WR for a first board test of the RTL alone).

## Register map (AXI4-Lite, byte offsets, 32-bit)

| Offset | Name | Access | Bits |
|---|---|---|---|
| 0x00 | CTRL | R/W | W: bit0 START (self-clearing), bit3 AUTO_START · R: bit1 DONE (sticky), bit2 BUSY, bit3 AUTO_START |
| 0x04 | RESULT | R | [2:0] out (0 Normal, 1 Inner, 2 Outer, 3 Ball, **4 UNKNOWN**) · [5:4] SVM class · [8] reject · [27:16] votes {v3,v2,v1,v0} |
| 0x08 | MAX_K | R | [15:0] largest kernel value, Q0.16 |
| 0x0C | K_THR | R/W | [15:0] reject threshold, Q0.16 (reset 61450 = 0.9377) |
| 0x10 | NSV | R/W | [7:0] support vectors in use (reset 75, max 128) |
| 0x14 | Z_WR | W | [19:16] feature index, [15:0] z (int16 Q8.8) |
| 0x18 | MEM_ADDR | R/W | [10:0] address, [13:12] select: 0 sv, 1 alpha, 2 bias[31:0], 3 bias[47:32] |
| 0x1C | MEM_WDATA | W | write selected model memory, address auto-increments |
| 0x20 | CYCLES | R | clock cycles of the last classification (hardware-measured latency) |
| 0x24 | COUNT | R | classifications completed |
| 0x28 | DEC_IDX | R/W | [2:0] decision value to read |
| 0x2C / 0x30 | DEC_LO / DEC_HI | R | dec[DEC_IDX] bits [31:0] / [47:32] sign-extended |
| 0x34 | ID | R | 0x53564D31 ("SVM1") |

Notes: WSTRB is ignored (always write full 32-bit words). Inputs and model writes are ignored while BUSY.
The model can be replaced at run time from Python (MEM_ADDR/MEM_WDATA) without a new bitstream.

## Design notes

- γ = 2⁻⁶ is a right shift (`d2 >> 10` gives t in Q4.12); no multiplier for γ.
- exp(−t) = EXP_HI[t>>6] × EXP_LO[t&63] >> 16 (1,024 + 64 entries, 1 multiply) — a single
  2,048-entry LUT lost 4.5 accuracy points in step 4, this split loses 0.13.
- Accumulators: d2 40 bit (max 2³⁶), decision 48 bit (max |α·K| sum ≈ 2³⁷).
- Schedule is deliberately simple (no overlap between distance and MAC phases): 29 cycles per
  support vector. Overlapping the phases would bring it to ~17 cycles per SV (~25 µs) if ever needed.
