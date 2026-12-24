// SVM feature normalization - generated from step 4 (svm_model.npz), do not edit by hand
// z = (f' - mu) / (sd + 2^-8) with f' = log1p(f) for features 8..15, mu/sd = Q24.8 constants
// of the 0/1 hp training windows. Stored as mu and 1/(sd + 2^-8) so the hardware multiplies
// instead of dividing. Q24.8 integers kept below for reference / Python.
#ifndef SVM_FEAT_NORM_LOG_H
#define SVM_FEAT_NORM_LOG_H
#include "bearing_fault_hls_types.h"

static const int svm_mu_q248[16] = {61, 61, 1136, 5, 686, 1263, 352, 1884, 1031, 1021, 959, 912, 895, 768, 1972, 2828};
static const int svm_sd_q248[16] = {51, 51, 1711, 39, 714, 519, 62, 1095, 361, 346, 297, 355, 338, 241, 104, 407};

static const raw_feat_t svm_mu[16] = {
    0.23828125,   //  0 rms
    0.23828125,   //  1 std
    4.4375,   //  2 kurtosis
    0.01953125,   //  3 skewness
    2.6796875,   //  4 peak_to_peak
    4.93359375,   //  5 crest
    1.375,   //  6 shape
    7.359375,   //  7 impulse
    4.02734375,   //  8 log1p E_BPFO
    3.98828125,   //  9 log1p E_BPFI
    3.74609375,   // 10 log1p E_fB
    3.5625,   // 11 log1p E_2BPFO
    3.49609375,   // 12 log1p E_2BPFI
    3,   // 13 log1p E_2fB
    7.703125,   // 14 log1p centroid
    11.046875,   // 15 log1p energy
};
static const raw_feat_t svm_inv_sd[16] = {   // 1 / (sd + 2^-8) = 256 / (sd_q248 + 1)
    4.9230769230769234,   //  0
    4.9230769230769234,   //  1
    0.14953271028037382,   //  2
    6.4000000000000004,   //  3
    0.35804195804195804,   //  4
    0.49230769230769234,   //  5
    4.0634920634920633,   //  6
    0.23357664233576642,   //  7
    0.70718232044198892,   //  8
    0.73775216138328525,   //  9
    0.85906040268456374,   // 10
    0.7191011235955056,   // 11
    0.75516224188790559,   // 12
    1.0578512396694215,   // 13
    2.4380952380952383,   // 14
    0.62745098039215685,   // 15
};
#endif
