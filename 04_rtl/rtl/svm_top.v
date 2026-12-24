// =============================================================================
// svm_top.v - RBF-SVM + UNKNOWN engine with AXI4-Lite control and AXI4-Stream input
// Bearing fault FPGA accelerator - step 5
//
// z-scores (16 x int16 Q8.8) arrive either
//   (a) on the AXI4-Stream slave from the HLS feature extractor (16 beats, TDATA[15:0]),
//       auto-starting a classification when AUTO_START = 1, or
//   (b) through the Z_WR register from the ARM (board test of the RTL on its own).
//
// AXI4-Lite register map (32-bit, byte offsets). Writes use the full word (WSTRB ignored).
//   0x00 CTRL      W: bit0 START (self-clearing), bit3 AUTO_START
//                  R: bit1 DONE (sticky, cleared by START), bit2 BUSY, bit3 AUTO_START
//   0x04 RESULT    R: [2:0] out_class (0 N,1 I,2 O,3 B,4 UNKNOWN) [5:4] svm_class
//                     [8] reject  [27:16] votes {v3,v2,v1,v0}
//   0x08 MAX_K     R: [15:0] largest kernel value, Q0.16
//   0x0C K_THR     R/W: [15:0] reject threshold, Q0.16 (reset: K_THR_INIT)
//   0x10 NSV       R/W: [7:0] support vectors in use (reset: NSV_INIT, clamped to NSV_MAX)
//   0x14 Z_WR      W: [19:16] feature index, [15:0] z value (ignored while busy)
//   0x18 MEM_ADDR  R/W: [10:0] address, [13:12] select (0 sv, 1 alpha, 2 bias lo, 3 bias hi)
//   0x1C MEM_WDATA W: writes the selected model memory, then MEM_ADDR[10:0] += 1
//   0x20 CYCLES    R: clock cycles of the last classification (start -> done)
//   0x24 COUNT     R: classifications completed since reset
//   0x28 DEC_IDX   R/W: [2:0] which decision value to read back
//   0x2C DEC_LO    R: dec[DEC_IDX][31:0]
//   0x30 DEC_HI    R: dec[DEC_IDX][47:32], sign-extended to 32 bits
//   0x34 ID        R: 0x53564D31 ("SVM1")
// =============================================================================
`timescale 1ns / 1ps
module svm_top #(
    parameter NSV_MAX    = 128,
    parameter NSV_INIT   = 75,
    parameter K_THR_INIT = 61450,
    parameter T_SHIFT    = 10,
    parameter SV_FILE    = "sv.mem",
    parameter ALPHA_FILE = "alpha.mem",
    parameter BIAS_FILE  = "bias.mem",
    parameter EXPHI_FILE = "exp_hi.mem",
    parameter EXPLO_FILE = "exp_lo.mem"
)(
    input  wire        clk,
    input  wire        rst_n,
    // AXI4-Stream slave: 16 z-scores per window
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,
    // AXI4-Lite slave
    input  wire [6:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [6:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,
    // status
    output wire        done_irq        // 1-cycle pulse per classification (optional interrupt)
);
    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    // ---------------------------------------------------------------- registers
    reg  [15:0] z_reg [0:15];
    reg  [3:0]  z_idx;
    reg         auto_start;
    reg         done_sticky;
    reg  [15:0] k_thr;
    reg  [7:0]  nsv;
    reg  [10:0] mem_addr;
    reg  [1:0]  mem_sel;
    reg  [2:0]  dec_idx;
    reg  [31:0] cycles, cycles_last, count;
    reg         start_pulse;
    reg         mem_we;
    reg  [31:0] mem_wdata;

    wire        busy, done;
    wire [2:0]  out_class;
    wire [1:0]  svm_class;
    wire [15:0] max_k;
    wire [11:0] votes;
    wire [287:0] dec_flat;

    wire [255:0] z_flat = {z_reg[15], z_reg[14], z_reg[13], z_reg[12], z_reg[11], z_reg[10], z_reg[9], z_reg[8],
                           z_reg[7],  z_reg[6],  z_reg[5],  z_reg[4],  z_reg[3],  z_reg[2],  z_reg[1], z_reg[0]};

    svm_core #(
        .NF(16), .NSV_MAX(NSV_MAX), .T_SHIFT(T_SHIFT),
        .SV_FILE(SV_FILE), .ALPHA_FILE(ALPHA_FILE), .BIAS_FILE(BIAS_FILE),
        .EXPHI_FILE(EXPHI_FILE), .EXPLO_FILE(EXPLO_FILE)
    ) u_core (
        .clk(clk), .rst_n(rst_n), .start(start_pulse), .z_flat(z_flat),
        .nsv(nsv), .k_thr(k_thr),
        .mem_we(mem_we), .mem_sel(mem_sel), .mem_addr(mem_addr), .mem_wdata(mem_wdata),
        .busy(busy), .done(done), .out_class(out_class), .svm_class(svm_class),
        .max_k(max_k), .votes(votes), .dec_flat(dec_flat)
    );
    assign done_irq = done;

    // core is busy from the start pulse until done; block inputs during that time
    wire core_active = busy | start_pulse;
    assign s_axis_tready = ~core_active;

    // ---------------------------------------------------------------- AXI4-Lite write channel
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_awready && !s_axi_bvalid;
    wire [6:0] wa = s_axi_awaddr;
    wire [31:0] wd = s_axi_wdata;

    // stream input
    wire axis_fire = s_axis_tvalid && s_axis_tready;
    wire axis_end  = axis_fire && (s_axis_tlast || z_idx == 4'd15);

    integer k;
    always @(posedge clk) begin
        if (!rst_n) begin
            s_axi_awready <= 1'b0; s_axi_wready <= 1'b0; s_axi_bvalid <= 1'b0;
            for (k = 0; k < 16; k = k + 1) z_reg[k] <= 16'd0;
            z_idx <= 4'd0; auto_start <= 1'b0; done_sticky <= 1'b0;
            k_thr <= K_THR_INIT[15:0];
            nsv   <= (NSV_INIT > NSV_MAX) ? NSV_MAX[7:0] : NSV_INIT[7:0];
            mem_addr <= 11'd0; mem_sel <= 2'd0; dec_idx <= 3'd0;
            start_pulse <= 1'b0; mem_we <= 1'b0; mem_wdata <= 32'd0;
            cycles <= 32'd0; cycles_last <= 32'd0; count <= 32'd0;
        end else begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            start_pulse   <= 1'b0;
            mem_we        <= 1'b0;

            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;

            // ---- register writes
            if (wr_fire) begin
                s_axi_awready <= 1'b1;
                s_axi_wready  <= 1'b1;
                s_axi_bvalid  <= 1'b1;
                case (wa[6:2])
                5'h00: begin                                        // CTRL
                    auto_start <= wd[3];
                    if (wd[0] && !core_active) begin
                        start_pulse <= 1'b1;
                        done_sticky <= 1'b0;
                    end
                end
                5'h03: k_thr <= wd[15:0];                           // K_THR
                5'h04: nsv   <= (wd[7:0] > NSV_MAX) ? NSV_MAX[7:0] : wd[7:0];   // NSV
                5'h05: if (!core_active) z_reg[wd[19:16]] <= wd[15:0];          // Z_WR
                5'h06: begin mem_addr <= wd[10:0]; mem_sel <= wd[13:12]; end    // MEM_ADDR
                5'h07: if (!core_active) begin mem_we <= 1'b1; mem_wdata <= wd; end  // MEM_WDATA
                5'h0A: dec_idx <= wd[2:0];                          // DEC_IDX
                default: ;
                endcase
            end
            // memory address auto-increment one cycle after the write strobe
            if (mem_we) mem_addr <= mem_addr + 11'd1;

            // ---- stream input
            if (axis_fire) begin
                z_reg[z_idx] <= s_axis_tdata;
                z_idx <= axis_end ? 4'd0 : z_idx + 4'd1;
                if (axis_end && auto_start) begin
                    start_pulse <= 1'b1;
                    done_sticky <= 1'b0;
                end
            end

            // ---- status, latency counter
            if (start_pulse)      cycles <= 32'd1;
            else if (busy)        cycles <= cycles + 32'd1;
            if (done) begin
                done_sticky <= 1'b1;
                cycles_last <= cycles;
                count       <= count + 32'd1;
            end
        end
    end

    // ---------------------------------------------------------------- AXI4-Lite read channel
    wire [47:0] dec_sel = dec_flat[48*dec_idx +: 48];
    reg  [31:0] rd_mux;
    always @(*) begin
        case (s_axi_araddr[6:2])
        5'h00: rd_mux = {28'd0, auto_start, busy, done_sticky, 1'b0};
        5'h01: rd_mux = {4'd0, votes, 7'd0, (out_class == 3'd4), 2'd0, svm_class, 1'b0, out_class};
        5'h02: rd_mux = {16'd0, max_k};
        5'h03: rd_mux = {16'd0, k_thr};
        5'h04: rd_mux = {24'd0, nsv};
        5'h06: rd_mux = {18'd0, mem_sel, 1'b0, mem_addr};
        5'h08: rd_mux = cycles_last;
        5'h09: rd_mux = count;
        5'h0A: rd_mux = {29'd0, dec_idx};
        5'h0B: rd_mux = dec_sel[31:0];
        5'h0C: rd_mux = {{16{dec_sel[47]}}, dec_sel[47:32]};
        5'h0D: rd_mux = 32'h53564D31;
        default: rd_mux = 32'd0;
        endcase
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            s_axi_arready <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rdata <= 32'd0;
        end else begin
            s_axi_arready <= 1'b0;
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
            if (s_axi_arvalid && !s_axi_arready && !s_axi_rvalid) begin
                s_axi_arready <= 1'b1;
                s_axi_rdata   <= rd_mux;
                s_axi_rvalid  <= 1'b1;
            end
        end
    end
endmodule
