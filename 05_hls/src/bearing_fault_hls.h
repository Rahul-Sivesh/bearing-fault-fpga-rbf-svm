#ifndef BEARING_FAULT_HLS_H
#define BEARING_FAULT_HLS_H

#include "bearing_fault_hls_types.h"
#include "hls_stream.h"
#include "ap_axi_sdata.h"

// STEP 6: one AXI4-Stream beat = one SVM z-score (int16 Q8.8); TLAST on the 16th beat.
typedef ap_axiu<16, 0, 0, 0> axis16_t;

// Full on-chip pipeline: raw 2048-sample window + RPM in.
//   return value : dense-network class (0 normal, 1 inner, 2 outer, 3 ball) - unchanged
//   z_out        : 16 normalized features for the RTL RBF-SVM engine (STEP 6)
int bearing_fault_classify(fixed_t window[WINDOW_SIZE], int rpm, hls::stream<axis16_t> &z_out);

#endif // BEARING_FAULT_HLS_H
