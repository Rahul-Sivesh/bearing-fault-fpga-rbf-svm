// =============================================================================
// tb_svm_core.sv - checks svm_core against the step 4 integer golden model
// Every window: out_class, svm_class, max_k, votes and all 6 decision values must match.
// Plusargs: +Z=<tv_*_z.mem> +EXP=<tv_*_exp.mem> +N=<number of windows>
// =============================================================================
`timescale 1ns / 1ps
module tb_svm_core;
    localparam MAXW = 4096;
    reg clk = 1'b0;
    always #10 clk = ~clk;                     // 50 MHz
    reg rst_n = 1'b0;

    reg  [255:0] z_flat;
    reg          start = 1'b0;
    wire         busy, done;
    wire [2:0]   out_class;
    wire [1:0]   svm_class;
    wire [15:0]  max_k;
    wire [11:0]  votes;
    wire [287:0] dec_flat;

    svm_core #(.NF(16), .NSV_MAX(128), .T_SHIFT(10)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .z_flat(z_flat),
        .nsv(8'd75), .k_thr(16'd61450),
        .mem_we(1'b0), .mem_sel(2'd0), .mem_addr(11'd0), .mem_wdata(32'd0),
        .busy(busy), .done(done), .out_class(out_class), .svm_class(svm_class),
        .max_k(max_k), .votes(votes), .dec_flat(dec_flat));

    reg [15:0]  zmem [0:MAXW*16-1];
    reg [327:0] expm [0:MAXW-1];
    string zfile, efile;
    integer n, w, f, errors, err_w, cyc, cyc_min, cyc_max;
    integer cnt_out [0:4];
    reg [327:0] e;

    initial begin
        if (!$value$plusargs("Z=%s", zfile))   zfile = "tv_test_z.mem";
        if (!$value$plusargs("EXP=%s", efile)) efile = "tv_test_exp.mem";
        if (!$value$plusargs("N=%d", n))       n = 1534;
        $readmemh(zfile, zmem);
        $readmemh(efile, expm);
        errors = 0; err_w = 0; cyc_min = 1 << 30; cyc_max = 0;
        for (f = 0; f < 5; f = f + 1) cnt_out[f] = 0;
        repeat (5) @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(negedge clk);

        for (w = 0; w < n; w = w + 1) begin
            for (f = 0; f < 16; f = f + 1) z_flat[16*f +: 16] = zmem[16*w + f];
            start = 1'b1; @(negedge clk); start = 1'b0;
            cyc = 1;
            while (!done) begin @(negedge clk); cyc = cyc + 1; end
            if (cyc < cyc_min) cyc_min = cyc;
            if (cyc > cyc_max) cyc_max = cyc;
            e = expm[w];
            begin : check
                integer bad, p;
                bad = 0;
                if (out_class !== e[327:324]) bad = bad + 1;
                if (svm_class !== e[321:320]) bad = bad + 1;
                if (max_k     !== e[319:304]) bad = bad + 1;
                if (votes[2:0]  !== e[302:300]) bad = bad + 1;
                if (votes[5:3]  !== e[298:296]) bad = bad + 1;
                if (votes[8:6]  !== e[294:292]) bad = bad + 1;
                if (votes[11:9] !== e[290:288]) bad = bad + 1;
                for (p = 0; p < 6; p = p + 1)
                    if (dec_flat[48*p +: 48] !== e[287 - 48*p -: 48]) bad = bad + 1;
                if (bad != 0) begin
                    err_w = err_w + 1; errors = errors + bad;
                    if (err_w <= 10)
                        $display("MISMATCH window %0d: out %0d/%0d class %0d/%0d max_k %0d/%0d dec0 %0d/%0d",
                                 w, out_class, e[327:324], svm_class, e[321:320], max_k, e[319:304],
                                 $signed(dec_flat[47:0]), $signed(e[287:240]));
                end
            end
            cnt_out[out_class] = cnt_out[out_class] + 1;
            @(negedge clk);
        end
        $display("--------------------------------------------------------------");
        $display("svm_core vs golden model: %0d windows, %0d mismatching windows, %0d mismatching fields",
                 n, err_w, errors);
        $display("outputs: Normal %0d  Inner %0d  Outer %0d  Ball %0d  UNKNOWN %0d",
                 cnt_out[0], cnt_out[1], cnt_out[2], cnt_out[3], cnt_out[4]);
        $display("latency: %0d..%0d clock cycles per window (start to done)", cyc_min, cyc_max);
        $display("RESULT: %s", (err_w == 0) ? "PASS" : "FAIL");
        $display("--------------------------------------------------------------");
        $finish;
    end
endmodule
