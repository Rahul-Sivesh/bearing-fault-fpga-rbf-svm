// =============================================================================
// bearing_fault_hls_tb.cpp - STEP 6 C-simulation testbench
//  Part 1  regression: the original 10 vectors must still give the QAT classes (10/10)
//  Part 2  every window (or the first argv[1] windows) in tb_windows.bin / tb_meta.txt (made by make_hls_tb_data.py):
//          NN class + the 16 z-scores from the AXI-Stream (TLAST checked) + raw features
//          -> hls_out.txt, checked afterwards by check_hls_out.py against the SVM golden model
// Add tb_windows.bin and tb_meta.txt as TESTBENCH files in Vitis HLS so csim finds them.
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include "bearing_fault_hls.h"
#include "hls_test_vectors.h"
#ifndef N_TEST_VECTORS
#define N_TEST_VECTORS 10        // the recovered header lost this #define
#endif

extern double g_csim_features[N_FEATURES];
extern bool   g_csim_verbose;

static int read_z(hls::stream<axis16_t> &s, int z[N_FEATURES], int &tlast_err) {
    if (s.size() != N_FEATURES) { tlast_err++; }
    for (int i = 0; i < N_FEATURES; i++) {
        axis16_t b = s.read();
        z[i] = (int)ap_int<16>(b.data);
        if ((int)b.last != (i == N_FEATURES - 1 ? 1 : 0)) tlast_err++;
    }
    return 0;
}

int main(int argc, char **argv) {
    // optional argument: maximum number of windows for Part 2 (e.g. 20 for C/RTL co-simulation)
    long max_windows = (argc > 1) ? atol(argv[1]) : 1000000L;
    int tlast_err = 0, z[N_FEATURES];
    hls::stream<axis16_t> zs;

    // ---------------- Part 1: regression on the 10 original vectors
    g_csim_verbose = false;
    int reg_ok = 0;
    for (int t = 0; t < N_TEST_VECTORS; t++) {
        fixed_t w[WINDOW_SIZE];
        for (int i = 0; i < WINDOW_SIZE; i++) w[i].range(15, 0) = ap_int<16>(test_windows[t][i]).range(15, 0);
        int p = bearing_fault_classify(w, test_rpm[t], zs);
        read_z(zs, z, tlast_err);
        reg_ok += (p == qat_model_predicted_class[t]);
    }
    std::cout << "Part 1 regression (NN vs deployed QAT model): " << reg_ok << "/" << N_TEST_VECTORS << std::endl;

    // ---------------- Part 2: all windows from the data files
    FILE *fm = fopen("tb_meta.txt", "r"), *fb = fopen("tb_windows.bin", "rb"), *fo = fopen("hls_out.txt", "w");
    if (!fm || !fb || !fo) { std::cout << "ERROR: tb_meta.txt / tb_windows.bin not found (add them as testbench files)\n"; return 1; }
    fprintf(fo, "# idx label rec load rpm nn_class z0..z15 f0..f15\n");
    int n = 0, n_test = 0, nn_test_ok = 0, rpm, label, rec, load;
    short buf[WINDOW_SIZE];
    while (n < max_windows && fscanf(fm, "%d %d %d %d", &rpm, &label, &rec, &load) == 4) {
        if (fread(buf, sizeof(short), WINDOW_SIZE, fb) != WINDOW_SIZE) { std::cout << "ERROR: short read\n"; return 1; }
        fixed_t w[WINDOW_SIZE];
        for (int i = 0; i < WINDOW_SIZE; i++) w[i].range(15, 0) = ap_int<16>(buf[i]).range(15, 0);
        int p = bearing_fault_classify(w, rpm, zs);
        read_z(zs, z, tlast_err);
        fprintf(fo, "%d %d %d %d %d %d", n, label, rec, load, rpm, p);
        for (int i = 0; i < N_FEATURES; i++) fprintf(fo, " %d", z[i]);
        for (int i = 0; i < N_FEATURES; i++) fprintf(fo, " %.9g", g_csim_features[i]);
        fprintf(fo, "\n");
        if (load == 3) { n_test++; nn_test_ok += (p == label); }
        n++;
        if (n % 500 == 0) std::cout << "  " << n << " windows" << std::endl;
    }
    fclose(fm); fclose(fb); fclose(fo);
    std::cout << "Part 2: " << n << " windows written to hls_out.txt" << std::endl;
    std::cout << "        NN accuracy on 3 hp test windows: " << nn_test_ok << "/" << n_test << std::endl;
    std::cout << "        AXI-Stream framing errors (beat count / TLAST): " << tlast_err << std::endl;

    bool pass = (reg_ok == N_TEST_VECTORS) && (tlast_err == 0) && (n > 0);
    std::cout << (pass ? "\nPASS: NN unchanged, z-score stream well-formed. Now run check_hls_out.py.\n"
                       : "\nFAIL: see above.\n");
    return pass ? 0 : 1;
}
