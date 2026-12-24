#ifndef BEARING_FAULT_HLS_TYPES_H
#define BEARING_FAULT_HLS_TYPES_H

// Fixed-point types and sizes for the full on-chip pipeline - FINAL (deployed) version.
// Rebuilt from the S5 project report, Appendix II and Table 4.1. All formats AP_RND, AP_SAT.

#include "ap_fixed.h"
#include "ap_int.h"

typedef ap_fixed<16, 8,  AP_RND, AP_SAT> fixed_t;      // Q8.8 data, weights, activations
typedef ap_fixed<32, 16, AP_RND, AP_SAT> acc_t;        // dense-layer accumulator
typedef ap_fixed<48, 24, AP_RND, AP_SAT> raw_feat_t;   // features and moments
typedef ap_fixed<64, 32, AP_RND, AP_SAT> big_acc_t;    // sums over the window
typedef ap_fixed<32, 18, AP_RND, AP_SAT> spec_feat_t;  // FFT data, twiddle products, magnitudes
typedef ap_fixed<24, 8,  AP_RND, AP_SAT> moment_t;     // deviations from the mean and their powers

// Complex sample for the in-place radix-2 FFT (spec_feat_t precision in the final design)
struct cplx_t {
    spec_feat_t re;
    spec_feat_t im;
    cplx_t() : re(0), im(0) {}
    cplx_t(spec_feat_t r, spec_feat_t i) : re(r), im(i) {}
};

#ifndef WINDOW_SIZE
#define WINDOW_SIZE  2048     // samples per window (CWRU drive end, 12 kHz)
#endif
#define FS           12000    // sampling rate, Hz
#define N_FEATURES   16       // 8 time-domain + 6 band energies + centroid + energy
#define HIDDEN1_SIZE 64
#define HIDDEN2_SIZE 32
#define N_CLASSES    4        // normal, inner, outer, ball

#endif // BEARING_FAULT_HLS_TYPES_H
