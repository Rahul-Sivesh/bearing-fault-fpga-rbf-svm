// =============================================================================
// tb_svm_top.sv - system test of svm_top through its AXI4-Lite and AXI4-Stream ports
//   T1 ID register and reset values
//   T2 AXI-Stream input + AUTO_START   : test windows and unseen windows vs golden model
//   T3 Z_WR register input + CTRL start: windows vs golden model
//   T4 model reload: corrupt the bias, check results change, rewrite the whole model
//      from the .mem files through MEM_ADDR/MEM_WDATA, check results match again
//   T5 K_THR = 0 -> no UNKNOWN outputs; restore
// Plusargs: +NS=<windows per stream test> (default 150)
// =============================================================================
`timescale 1ns / 1ps
module tb_svm_top;
    reg clk = 1'b0;
    always #10 clk = ~clk;
    reg rst_n = 1'b0;

    reg  [15:0] s_axis_tdata = 0; reg s_axis_tvalid = 0, s_axis_tlast = 0; wire s_axis_tready;
    reg  [6:0]  awaddr = 0; reg awvalid = 0; wire awready;
    reg  [31:0] wdata = 0;  reg wvalid = 0;  wire wready;
    wire [1:0]  bresp; wire bvalid; reg bready = 1'b1;
    reg  [6:0]  araddr = 0; reg arvalid = 0; wire arready;
    wire [31:0] rdata; wire [1:0] rresp; wire rvalid; reg rready = 1'b1;
    wire done_irq;

    svm_top dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata), .s_axis_tvalid(s_axis_tvalid), .s_axis_tready(s_axis_tready), .s_axis_tlast(s_axis_tlast),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .done_irq(done_irq));

    // ------------------------------------------------------------ AXI4-Lite master tasks
    task automatic axi_write(input [6:0] a, input [31:0] d);
        @(negedge clk); awaddr = a; awvalid = 1; wdata = d; wvalid = 1;
        do @(negedge clk); while (!awready);
        @(posedge clk);                            // handshake edge
        @(negedge clk); awvalid = 0; wvalid = 0;
    endtask
    task automatic axi_read(input [6:0] a, output [31:0] d);
        @(negedge clk); araddr = a; arvalid = 1;
        do @(negedge clk); while (!arready);
        d = rdata;                                 // rvalid is high here
        @(posedge clk);
        @(negedge clk); arvalid = 0;
    endtask
    task automatic axis_send(input integer w);
        integer b;
        for (b = 0; b < 16; b = b + 1) begin
            @(negedge clk); s_axis_tdata = zmem_cur[16*w + b]; s_axis_tvalid = 1; s_axis_tlast = (b == 15);
            while (!s_axis_tready) @(negedge clk);
            @(posedge clk);
        end
        @(negedge clk); s_axis_tvalid = 0; s_axis_tlast = 0;
    endtask
    task automatic wait_done();
        reg [31:0] c;
        c = 0;
        while (!c[1]) axi_read(7'h00, c);
    endtask

    // ------------------------------------------------------------ vectors
    reg [15:0]  zm_test [0:1534*16-1];  reg [327:0] ex_test [0:1533];
    reg [15:0]  zm_uns  [0:2817*16-1];  reg [327:0] ex_uns  [0:2816];
    reg [15:0]  zmem_cur [0:2817*16-1]; reg [327:0] ex_cur  [0:2816];
    reg [15:0]  sv_file [0:128*16-1];   reg [15:0] al_file [0:128*6-1]; reg [47:0] bias_file [0:5];

    integer errors = 0, checks = 0;
    task automatic check_window(input integer w, input string tag, input bit full);
        reg [31:0] r, mk, lo, hi; reg [327:0] e; integer p, bad;
        e = ex_cur[w]; bad = 0;
        axi_read(7'h04, r); axi_read(7'h08, mk);
        if (r[2:0] !== e[326:324]) bad++;
        if (r[5:4] !== e[321:320]) bad++;
        if (r[8] !== (e[327:324] == 4)) bad++;
        if (r[18:16] !== e[302:300] || r[21:19] !== e[298:296] || r[24:22] !== e[294:292] || r[27:25] !== e[290:288]) bad++;
        if (mk[15:0] !== e[319:304]) bad++;
        if (full) for (p = 0; p < 6; p++) begin
            axi_write(7'h28, p); axi_read(7'h2C, lo); axi_read(7'h30, hi);
            if ({hi[15:0], lo} !== e[287 - 48*p -: 48]) bad++;
        end
        checks++;
        if (bad) begin
            errors++;
            if (errors <= 10 && tag != "corrupt") $display("  MISMATCH %s window %0d: out %0d/%0d max_k %0d/%0d", tag, w, r[2:0], e[326:324], mk[15:0], e[319:304]);
        end
    endtask

    task automatic load_set(input bit unseen);
        integer i;
        for (i = 0; i < (unseen ? 2817 : 1534) * 16; i++) zmem_cur[i] = unseen ? zm_uns[i] : zm_test[i];
        for (i = 0; i < (unseen ? 2817 : 1534); i++)      ex_cur[i]   = unseen ? ex_uns[i]  : ex_test[i];
    endtask

    integer ns, w, i, e0, cnt_unk;
    reg [31:0] r;
    initial begin
        $readmemh("tv_test_z.mem", zm_test);   $readmemh("tv_test_exp.mem", ex_test);
        $readmemh("tv_unseen_z.mem", zm_uns);  $readmemh("tv_unseen_exp.mem", ex_uns);
        $readmemh("sv.mem", sv_file); $readmemh("alpha.mem", al_file); $readmemh("bias.mem", bias_file);
        if (!$value$plusargs("NS=%d", ns)) ns = 150;
        repeat (5) @(negedge clk); rst_n = 1; repeat (3) @(negedge clk);

        // T1
        axi_read(7'h34, r); if (r !== 32'h53564D31) begin errors++; $display("T1 ID wrong %h", r); end
        axi_read(7'h0C, r); if (r[15:0] !== 16'd61450) begin errors++; $display("T1 K_THR reset %0d", r); end
        axi_read(7'h10, r); if (r[7:0] !== 8'd75) begin errors++; $display("T1 NSV reset %0d", r); end
        $display("T1 registers           : %s", errors == 0 ? "ok" : "FAIL");

        // T2 stream + auto start (full check incl. 6 decision values)
        e0 = errors;
        axi_write(7'h00, 32'h8);                               // AUTO_START = 1
        load_set(0);
        for (w = 0; w < ns; w++) begin axis_send(w); wait_done(); check_window(w, "stream/test", 1); end
        load_set(1);
        for (w = 0; w < 2817; w += 2817 / ns) begin axis_send(w); wait_done(); check_window(w, "stream/unseen", 1); end
        axi_read(7'h20, r);
        $display("T2 AXI-Stream input    : %s  (CYCLES register = %0d)", errors == e0 ? "ok" : "FAIL", r);

        // T3 Z_WR + CTRL start
        e0 = errors;
        axi_write(7'h00, 32'h0);                               // AUTO_START = 0
        load_set(0);
        for (w = 1534 - 50; w < 1534; w++) begin
            for (i = 0; i < 16; i++) axi_write(7'h14, {12'd0, i[3:0], zmem_cur[16*w + i]});
            axi_write(7'h00, 32'h1); wait_done(); check_window(w, "zwr/test", 0);
        end
        $display("T3 Z_WR register input : %s", errors == e0 ? "ok" : "FAIL");

        // T4 model reload
        e0 = errors;
        axi_write(7'h18, {18'd0, 2'd2, 1'b0, 11'd0});           // bias low words
        for (i = 0; i < 6; i++) axi_write(7'h1C, 32'd0);
        axi_write(7'h18, {18'd0, 2'd3, 1'b0, 11'd0});           // bias high words
        for (i = 0; i < 6; i++) axi_write(7'h1C, 32'd0);
        begin : corrupt_check
            integer n_before; n_before = errors;
            for (w = 0; w < 20; w++) begin
                for (i = 0; i < 16; i++) axi_write(7'h14, {12'd0, i[3:0], zmem_cur[16*w + i]});
                axi_write(7'h00, 32'h1); wait_done(); check_window(w, "corrupt", 1);
            end
            if (errors == n_before) begin errors++; $display("T4 corrupting the bias had no effect - write path broken"); end
            else errors = n_before;    // mismatches were expected here
        end
        axi_write(7'h18, {18'd0, 2'd0, 1'b0, 11'd0});           // sv memory, auto-increment
        for (i = 0; i < 128 * 16; i++) axi_write(7'h1C, {16'd0, sv_file[i]});
        axi_write(7'h18, {18'd0, 2'd1, 1'b0, 11'd0});           // alpha memory
        for (i = 0; i < 128 * 6; i++) axi_write(7'h1C, {16'd0, al_file[i]});
        axi_write(7'h18, {18'd0, 2'd2, 1'b0, 11'd0});
        for (i = 0; i < 6; i++) axi_write(7'h1C, bias_file[i][31:0]);
        axi_write(7'h18, {18'd0, 2'd3, 1'b0, 11'd0});
        for (i = 0; i < 6; i++) axi_write(7'h1C, {16'd0, bias_file[i][47:32]});
        for (w = 0; w < 30; w++) begin
            for (i = 0; i < 16; i++) axi_write(7'h14, {12'd0, i[3:0], zmem_cur[16*w + i]});
            axi_write(7'h00, 32'h1); wait_done(); check_window(w, "reload", 1);
        end
        $display("T4 model reload        : %s", errors == e0 ? "ok" : "FAIL");

        // T5 K_THR = 0 -> never UNKNOWN; out must equal the SVM class
        e0 = errors; cnt_unk = 0;
        axi_write(7'h0C, 32'd0);
        load_set(1);
        for (w = 0; w < 40; w++) begin
            for (i = 0; i < 16; i++) axi_write(7'h14, {12'd0, i[3:0], zmem_cur[16*w + i]});
            axi_write(7'h00, 32'h1); wait_done(); axi_read(7'h04, r);
            checks++;
            if (r[2:0] == 3'd4) cnt_unk++;
            if (r[2:0] !== {1'b0, r[5:4]} || r[1:0] !== ex_cur[w][321:320]) errors++;
        end
        axi_write(7'h0C, 32'd61450);
        $display("T5 K_THR = 0 (no reject): %s  (UNKNOWN outputs: %0d)", (errors == e0 && cnt_unk == 0) ? "ok" : "FAIL", cnt_unk);

        axi_read(7'h24, r);
        $display("--------------------------------------------------------------");
        $display("svm_top system test: %0d window checks, %0d failures, COUNT register = %0d", checks, errors, r);
        $display("RESULT: %s", errors == 0 ? "PASS" : "FAIL");
        $display("--------------------------------------------------------------");
        $finish;
    end
endmodule
