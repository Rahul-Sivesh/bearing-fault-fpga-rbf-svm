// =============================================================================
// svm_core.v - RBF-SVM classification engine with UNKNOWN (reject) output
// Bearing fault FPGA accelerator - step 5
//
// Implements bit-exactly the integer golden model of step4_quantize_colab.py:
//   d2      = sum_j (z[j] - s[i][j])^2                 z, s : int16 Q8.8
//   t       = min(d2 >> T_SHIFT, 65535)                Q4.12, gamma = 2^-6 -> shift
//   K       = (EXP_HI[t>>6] * EXP_LO[t&63]) >> 16      Q0.16
//   acc[p] += alpha[i][p] * K                          alpha int16, acc int48
//   dec[p]  = acc[p] + bias[p]                         bias int48
//   pairs p : (0,1) (0,2) (0,3) (1,2) (1,3) (2,3); dec > 0 -> first class
//   class   = argmax(votes), lowest index wins a tie
//   max_k   = max_i K_i ;  out = (max_k < k_thr) ? 4 (UNKNOWN) : class
//
// Schedule (one multiplier per stage, no overlap - simple and verifiable):
//   per support vector: DIST 18 cycles, TCALC 1, KMUL 1, MAC 8, NEXT 1 = 29 cycles
//   75 support vectors -> 2,175 cycles + 3 = about 43.6 us at 50 MHz
//
// Model memories (sv, alpha, bias) are initialised from .mem files and can be
// rewritten at run time through the mem_* port (only while the core is idle).
// Verilog-2001, synthesisable (Vivado infers BRAM for sv_mem / alpha_mem / ROMs).
// =============================================================================
`timescale 1ns / 1ps
module svm_core #(
    parameter NF         = 16,
    parameter NSV_MAX    = 128,
    parameter T_SHIFT    = 10,
    parameter SV_FILE    = "sv.mem",
    parameter ALPHA_FILE = "alpha.mem",
    parameter BIAS_FILE  = "bias.mem",
    parameter EXPHI_FILE = "exp_hi.mem",
    parameter EXPLO_FILE = "exp_lo.mem"
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start,          // 1-cycle pulse, ignored while busy
    input  wire [NF*16-1:0]  z_flat,         // z[j] = z_flat[16*j +: 16], must be stable while busy
    input  wire [7:0]        nsv,            // number of support vectors in use (1..NSV_MAX)
    input  wire [15:0]       k_thr,          // reject threshold, Q0.16
    // model write port (sel 0: sv, 1: alpha, 2: bias[31:0], 3: bias[47:32])
    input  wire              mem_we,
    input  wire [1:0]        mem_sel,
    input  wire [10:0]       mem_addr,
    input  wire [31:0]       mem_wdata,
    // results (held until the next start)
    output reg               busy,
    output reg               done,           // 1-cycle pulse when results are valid
    output reg  [2:0]        out_class,      // 0 normal 1 inner 2 outer 3 ball 4 UNKNOWN
    output reg  [1:0]        svm_class,      // class before the reject decision
    output reg  [15:0]       max_k,          // largest kernel value, Q0.16
    output reg  [11:0]       votes,          // {v3, v2, v1, v0}, 3 bits each
    output wire [6*48-1:0]   dec_flat        // dec[p] = dec_flat[48*p +: 48]
);
    // ---------------------------------------------------------------- memories
    reg [15:0] sv_mem    [0:NSV_MAX*16-1];
    reg [15:0] alpha_mem [0:NSV_MAX*6-1];
    reg [47:0] bias_mem  [0:5];
    reg [15:0] exp_hi    [0:1023];
    reg [15:0] exp_lo    [0:63];
    initial begin
        $readmemh(SV_FILE,    sv_mem);
        $readmemh(ALPHA_FILE, alpha_mem);
        $readmemh(BIAS_FILE,  bias_mem);
        $readmemh(EXPHI_FILE, exp_hi);
        $readmemh(EXPLO_FILE, exp_lo);
    end

    // ---------------------------------------------------------------- state
    localparam S_IDLE  = 3'd0, S_DIST = 3'd1, S_TCALC = 3'd2, S_KMUL = 3'd3,
               S_MAC   = 3'd4, S_NEXT = 3'd5, S_DECIDE = 3'd6;
    reg  [2:0]  state;
    reg  [6:0]  sv_i;          // support vector index
    reg  [4:0]  j;             // feature index being issued (16 = done issuing)
    reg  [3:0]  j1;            // feature index of the data arriving this cycle
    reg         v1;            // sv_rdata valid
    reg  [39:0] d2;
    reg  [9:0]  a_base;        // sv_i * 6
    reg  [2:0]  p;             // pair index being issued (6 = done issuing)
    reg  [2:0]  p1;
    reg         va;            // alpha_rdata valid
    reg  [15:0] k_val;
    reg  [15:0] max_k_r;
    reg  signed [47:0] acc [0:5];
    reg  signed [47:0] dec_r [0:5];

    // ---------------------------------------------------------------- support-vector memory
    reg  [15:0] sv_rdata;
    wire        sv_re    = (state == S_DIST) && !j[4];
    wire [10:0] sv_raddr = {sv_i, j[3:0]};
    always @(posedge clk) begin
        if (mem_we && mem_sel == 2'd0 && !busy) sv_mem[mem_addr] <= mem_wdata[15:0];
        if (sv_re) sv_rdata <= sv_mem[sv_raddr];
    end

    // ---------------------------------------------------------------- alpha memory
    reg  [15:0] alpha_rdata;
    wire        a_re    = (state == S_MAC) && (p < 3'd6);
    wire [9:0]  a_raddr = a_base + {7'd0, p};
    always @(posedge clk) begin
        if (mem_we && mem_sel == 2'd1 && !busy) alpha_mem[mem_addr[9:0]] <= mem_wdata[15:0];
        if (a_re) alpha_rdata <= alpha_mem[a_raddr];
    end

    // ---------------------------------------------------------------- bias registers
    always @(posedge clk) begin
        if (mem_we && !busy && mem_addr < 11'd6) begin
            if (mem_sel == 2'd2) bias_mem[mem_addr[2:0]][31:0]  <= mem_wdata;
            if (mem_sel == 2'd3) bias_mem[mem_addr[2:0]][47:32] <= mem_wdata[15:0];
        end
    end

    // ---------------------------------------------------------------- distance datapath
    wire [15:0]        zj   = z_flat[16*j1 +: 16];
    wire signed [16:0] diff = $signed({zj[15], zj}) - $signed({sv_rdata[15], sv_rdata});
    wire signed [33:0] sqs  = diff * diff;          // >= 0, < 2^32
    wire [32:0]        sq   = sqs[32:0];

    // ---------------------------------------------------------------- t and exp lookup
    wire [39:0] d2s = d2 >> T_SHIFT;
    wire [15:0] t   = (|d2s[39:16]) ? 16'hFFFF : d2s[15:0];
    reg  [15:0] hi_q, lo_q;
    always @(posedge clk) begin
        if (state == S_TCALC) begin
            hi_q <= exp_hi[t[15:6]];
            lo_q <= exp_lo[t[5:0]];
        end
    end
    wire [31:0] kp = hi_q * lo_q;
    wire [15:0] k_new = kp[31:16];

    // ---------------------------------------------------------------- alpha * K
    wire signed [32:0] ap     = $signed(alpha_rdata) * $signed({1'b0, k_val});
    wire signed [47:0] ap_ext = {{15{ap[32]}}, ap};

    // ---------------------------------------------------------------- decision (combinational)
    wire signed [47:0] dc0 = acc[0] + $signed(bias_mem[0]);
    wire signed [47:0] dc1 = acc[1] + $signed(bias_mem[1]);
    wire signed [47:0] dc2 = acc[2] + $signed(bias_mem[2]);
    wire signed [47:0] dc3 = acc[3] + $signed(bias_mem[3]);
    wire signed [47:0] dc4 = acc[4] + $signed(bias_mem[4]);
    wire signed [47:0] dc5 = acc[5] + $signed(bias_mem[5]);
    // pair p votes for its first class when dec > 0 (strictly)
    wire g0 = (dc0 > 48'sd0), g1 = (dc1 > 48'sd0), g2 = (dc2 > 48'sd0),
         g3 = (dc3 > 48'sd0), g4 = (dc4 > 48'sd0), g5 = (dc5 > 48'sd0);
    wire [2:0] vt0 = {2'b00, g0} + {2'b00, g1} + {2'b00, g2};          // (0,1) (0,2) (0,3)
    wire [2:0] vt1 = {2'b00, ~g0} + {2'b00, g3} + {2'b00, g4};         // (0,1) (1,2) (1,3)
    wire [2:0] vt2 = {2'b00, ~g1} + {2'b00, ~g3} + {2'b00, g5};        // (0,2) (1,2) (2,3)
    wire [2:0] vt3 = {2'b00, ~g2} + {2'b00, ~g4} + {2'b00, ~g5};       // (0,3) (1,3) (2,3)
    // argmax, lowest index wins a tie (strict > against the running best)
    wire [1:0] c01  = (vt1 > vt0) ? 2'd1 : 2'd0;
    wire [2:0] b01  = (vt1 > vt0) ? vt1 : vt0;
    wire [1:0] c012 = (vt2 > b01) ? 2'd2 : c01;
    wire [2:0] b012 = (vt2 > b01) ? vt2 : b01;
    wire [1:0] cls  = (vt3 > b012) ? 2'd3 : c012;

    assign dec_flat = {dec_r[5], dec_r[4], dec_r[3], dec_r[2], dec_r[1], dec_r[0]};

    // ---------------------------------------------------------------- control FSM
    integer q;
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0;
            sv_i <= 7'd0; j <= 5'd0; j1 <= 4'd0; v1 <= 1'b0; d2 <= 40'd0;
            a_base <= 10'd0; p <= 3'd0; p1 <= 3'd0; va <= 1'b0;
            k_val <= 16'd0; max_k_r <= 16'd0;
            out_class <= 3'd0; svm_class <= 2'd0; max_k <= 16'd0; votes <= 12'd0;
            for (q = 0; q < 6; q = q + 1) begin acc[q] <= 48'sd0; dec_r[q] <= 48'sd0; end
        end else begin
            done <= 1'b0;
            case (state)
            S_IDLE: begin
                if (start) begin
                    busy <= 1'b1;
                    sv_i <= 7'd0; j <= 5'd0; v1 <= 1'b0; d2 <= 40'd0; a_base <= 10'd0;
                    max_k_r <= 16'd0;
                    for (q = 0; q < 6; q = q + 1) acc[q] <= 48'sd0;
                    state <= (nsv == 8'd0) ? S_DECIDE : S_DIST;
                end
            end
            // issue 16 reads, accumulate one cycle later
            S_DIST: begin
                if (!j[4]) begin
                    j  <= j + 5'd1;
                    j1 <= j[3:0];
                    v1 <= 1'b1;
                end else begin
                    v1 <= 1'b0;
                end
                if (v1) d2 <= d2 + {7'd0, sq};
                if (j[4] && !v1) state <= S_TCALC;
            end
            S_TCALC: state <= S_KMUL;                 // exp ROMs are read on this edge
            S_KMUL: begin
                k_val <= k_new;
                if (k_new > max_k_r) max_k_r <= k_new;
                p  <= 3'd0;
                va <= 1'b0;
                state <= S_MAC;
            end
            // issue 6 alpha reads, multiply-accumulate one cycle later
            S_MAC: begin
                if (p < 3'd6) begin
                    p  <= p + 3'd1;
                    p1 <= p;
                    va <= 1'b1;
                end else begin
                    va <= 1'b0;
                end
                if (va) acc[p1] <= acc[p1] + ap_ext;
                if (p == 3'd6 && !va) state <= S_NEXT;
            end
            S_NEXT: begin
                if ({1'b0, sv_i} == nsv - 8'd1) begin
                    state <= S_DECIDE;
                end else begin
                    sv_i   <= sv_i + 7'd1;
                    a_base <= a_base + 10'd6;
                    j      <= 5'd0;
                    v1     <= 1'b0;
                    d2     <= 40'd0;
                    state  <= S_DIST;
                end
            end
            S_DECIDE: begin
                dec_r[0] <= dc0; dec_r[1] <= dc1; dec_r[2] <= dc2;
                dec_r[3] <= dc3; dec_r[4] <= dc4; dec_r[5] <= dc5;
                votes     <= {vt3, vt2, vt1, vt0};
                svm_class <= cls;
                max_k     <= max_k_r;
                out_class <= (max_k_r < k_thr) ? 3'd4 : {1'b0, cls};
                busy  <= 1'b0;
                done  <= 1'b1;
                state <= S_IDLE;
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
