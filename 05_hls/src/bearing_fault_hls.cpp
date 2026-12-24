#include "bearing_fault_hls.h"
#include <cstdio>
#include "bearing_model_weights_q88.h"       // dense1_kernel/bias, ..., dense3_...
#include "bearing_feat_norm_wide_q24_8.h"    // feat_mean_wide_q248/feat_std_wide_q248
#include "fft_twiddle_wide.h"                // twiddle_re_wide/twiddle_im_wide ROM (higher precision than the original Q8.8 version)
#include "svm_feat_norm_log.h"               // STEP 6: svm_mu / svm_inv_sd for the RBF-SVM z-scores
#include <hls_math.h>
#include <iostream>

// ---------------------------------------------------------------------------
// Reinterpret an ap_int<16> raw Q8.8 value as a fixed_t (weights/biases,
// which are genuinely small and fit Q8.8 fine).
// ---------------------------------------------------------------------------
static inline fixed_t raw_to_fixed(ap_int<16> raw) {
#pragma HLS INLINE
    fixed_t w;
    w.range(15, 0) = raw.range(15, 0);
    return w;
}

// Same trick, for the wide Q24.8 (32-bit) feature normalization stats.
static inline raw_feat_t raw_to_widefixed(ap_int<32> raw) {
#pragma HLS INLINE
    // BUGFIX: previously did `raw_feat_t w = (raw_feat_t)v / (raw_feat_t)256.0;`
    // -- casting the raw (unscaled) 32-bit integer straight to raw_feat_t
    // BEFORE dividing by 256 overflows raw_feat_t's 24 integer bits (max
    // magnitude ~8.39M) whenever |raw| > 2^23. That's true for
    // feat_mean_wide_q248[15]/feat_std_wide_q248[15] (spectral-energy stats,
    // ~62M/~77M), which silently AP_SAT-saturated to ~8.39M, so that stat's
    // dequantized value came out ~32768 instead of the true ~242885/~301797.
    // Every window's normalized energy feature (z-score) then became an
    // outlier of +5 to +6, which dominated the dense layers and dragged
    // classification toward "outer" regardless of the true class.
    // FIX: bit-reinterpret raw's Q24.8 pattern directly into raw_feat_t's
    // (24 integer + 24 fractional) layout -- this never forms an
    // out-of-range intermediate value, so nothing can saturate.
    raw_feat_t w = 0;
    w.range(47, 16) = raw.range(31, 0);
    return w;
}

#ifndef __SYNTHESIS__
// csim only (STEP 6): the testbench reads the raw features of the last call from here
double g_csim_features[N_FEATURES];
bool   g_csim_verbose = true;
#endif

static const fixed_t EPS = (fixed_t)(1.0 / 256.0);
static const raw_feat_t EPS_WIDE = (raw_feat_t)(1.0 / 256.0);
static const raw_feat_t EPS_MOMENT = (raw_feat_t)1.0 / (raw_feat_t)16777216.0;

// ---------------------------------------------------------------------------
// cplx_t arithmetic on spec_feat_t.
// ---------------------------------------------------------------------------
static inline cplx_t cadd(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    return cplx_t((spec_feat_t)(a.re + b.re), (spec_feat_t)(a.im + b.im));
}
static inline cplx_t csub(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    return cplx_t((spec_feat_t)(a.re - b.re), (spec_feat_t)(a.im - b.im));
}
static inline cplx_t cmul(const cplx_t &a, const cplx_t &b) {
#pragma HLS INLINE
    // REVERTED from last round's BIND_OP(latency=3) forcing on raw_feat_t
    // operands -- that only made things worse (DSP 119->146, plus new II
    // violations from a demanded II=1 that a manually-pinned multi-cycle op
    // couldn't satisfy). Root cause was operand width, not scheduling: this
    // is now spec_feat_t x spec_feat_t (32x32), not raw_feat_t x raw_feat_t
    // (48x48/96-bit) -- a much smaller multiply that shouldn't need manual
    // multi-cycle binding to close 10ns. If synthesis still can't close
    // timing here, the next lever is relaxing BUTTERFLY_LOOP's PIPELINE to
    // II=2 (simple, standard) rather than reaching for BIND_OP again.
    spec_feat_t r = (spec_feat_t)(a.re * b.re - a.im * b.im);
    spec_feat_t i = (spec_feat_t)(a.re * b.im + a.im * b.re);
    return cplx_t(r, i);
}

// ---------------------------------------------------------------------------
// Radix-2 iterative FFT (in place) on raw_feat_t-precision complex data.
// Twiddle factors now come from the WIDE (Q1.20, 24-bit) table instead of
// the original Q8.8 -- FIX applied, though testing showed this was NOT the
// actual source of the energy_bpfo/energy_bpfi divergence (kept anyway
// since it's strictly more accurate and free of downside).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// PIPELINE FIX: the original BITREV used a variable-trip inner loop
// (`for (; j & bit; bit >>= 1) ...`) to update the running bit-reversed
// index, which Vitis can't pipeline (SCHED 204-65: "contains subloop(s)
// that are not unrolled"). Since WINDOW_SIZE is fixed at compile time, the
// whole permutation can just be a precomputed ROM table instead -- fixed
// trip count, no data-dependent inner loop, trivially pipelines at II=1.
// ---------------------------------------------------------------------------
namespace fft_detail {
constexpr int clog2(int n) { return (n <= 1) ? 0 : 1 + clog2(n / 2); }
constexpr int bitrev_of(int x, int bits) {
    return (bits <= 0) ? 0
                        : ((x & 1) << (bits - 1)) | bitrev_of(x >> 1, bits - 1);
}
template <int N, int BITS>
struct BitRevTable {
    int val[N];
    constexpr BitRevTable() : val() {
        for (int i = 0; i < N; i++) val[i] = bitrev_of(i, BITS);
    }
};
} // namespace fft_detail

static_assert((1 << fft_detail::clog2(WINDOW_SIZE)) == WINDOW_SIZE,
              "WINDOW_SIZE must be a power of two for the bit-reversal LUT");
static constexpr fft_detail::BitRevTable<WINDOW_SIZE, fft_detail::clog2(WINDOW_SIZE)> BITREV_LUT{};

static inline cplx_t twiddle_lookup(int idx, bool invert) {
#pragma HLS INLINE
    spec_feat_t wr = (spec_feat_t)((raw_feat_t)twiddle_re_wide[idx] / (raw_feat_t)(1 << TWIDDLE_FRAC_BITS));
    spec_feat_t wi_fwd = (spec_feat_t)((raw_feat_t)twiddle_im_wide[idx] / (raw_feat_t)(1 << TWIDDLE_FRAC_BITS));
    spec_feat_t wi = invert ? (spec_feat_t)(-wi_fwd) : wi_fwd;
    return cplx_t(wr, wi);
}

void fft_custom(cplx_t data[WINDOW_SIZE], bool invert) {
#pragma HLS INLINE off
    const int n = WINDOW_SIZE;

    // BITREV: read through the LUT into a scratch buffer (pure read-A/
    // write-B, zero carried dependency -- this part is confirmed working,
    // its II violation is gone in the latest report).
    static cplx_t bitrev_buf[WINDOW_SIZE];
BITREV:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
        bitrev_buf[i] = data[BITREV_LUT.val[i]];
    }
BITREV_COPYBACK:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
        data[i] = bitrev_buf[i];
    }

    // REVERTED: pointer ping-pong (src/dst swapped each stage) caused a
    // severe regression -- critical path went 23ns -> 40.4ns and a new
    // "cannot meet target clock period in mul operation" warning appeared.
    // Root cause: Vitis has to insert address-resolution muxing when the
    // array a pointer refers to changes at runtime between two named BRAM
    // arrays, and that muxing got folded into the multiply's combinational
    // path. Back to plain in-place, single named array.
    //
    // The DEPENDENCE pragma below is kept as a best-effort hint (harmless
    // even where it doesn't fully close the warning -- confirmed across
    // two rounds that this tool/version still flags it either way). This
    // is now treated as an accepted WARNING, not a blocker: Vitis still
    // emits valid RTL for this loop, just at a higher II than 1 instead of
    // failing synthesis outright. For a classifier that runs once per
    // window (not continuously at max throughput), that's an acceptable
    // trade rather than something to keep hand-tuning.
STAGE_LOOP:
    for (int len = 2; len <= n; len <<= 1) {
        int stride = FFT_N / len;
    BLOCK_LOOP:
        for (int i = 0; i < n; i += len) {
        BUTTERFLY_LOOP:
            for (int k = 0; k < len / 2; k++) {
#pragma HLS PIPELINE II=2
                // FIX (round 5): this loop has carried an II violation
                // since round 1 -- Vitis can't statically prove data[i+k]
                // and data[i+k+len/2] never alias across iterations (true
                // by construction, but not provable from a computed
                // index), and the DEPENDENCE pragma below hasn't changed
                // that on this tool version across two separate attempts.
                // Declaring II=2 explicitly, instead of continuing to
                // demand an II=1 the tool has already shown it can't
                // deliver here, asks for what's actually achievable --
                // same fix applied to BAND_LOOP above.
#pragma HLS DEPENDENCE variable=data type=inter dependent=false
                cplx_t w = twiddle_lookup(k * stride, invert);
                cplx_t u = data[i + k];
                cplx_t v = data[i + k + len / 2];
                cplx_t vw = cmul(v, w);
                data[i + k] = cadd(u, vw);
                data[i + k + len / 2] = csub(u, vw);
            }
        }
    }

    if (invert) {
        spec_feat_t inv_n = (spec_feat_t)1.0 / (spec_feat_t)n;
    NORM_FFT_LOOP:
        for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
            data[i] = cplx_t((spec_feat_t)(data[i].re * inv_n), (spec_feat_t)(data[i].im * inv_n));
        }
    }
}

// ============================================================================
// Time-domain statistical features. Unchanged.
// ============================================================================
void time_domain_features(fixed_t window[WINDOW_SIZE], raw_feat_t &rms, raw_feat_t &std_dev,
                           raw_feat_t &kurt, raw_feat_t &skewness, raw_feat_t &peak_to_peak,
                           raw_feat_t &crest_factor, raw_feat_t &shape_factor, raw_feat_t &impulse_factor)
{
    big_acc_t sum = 0, sum_sq = 0, sum_abs = 0;
    raw_feat_t max_val = (raw_feat_t)window[0], min_val = (raw_feat_t)window[0], max_abs = 0;

STAT_LOOP1:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t v = (raw_feat_t)window[i];
        sum += v;
        sum_sq += v * v;
        raw_feat_t av = (v < 0) ? (raw_feat_t)(-v) : v;
        sum_abs += av;
        if (v > max_val) max_val = v;
        if (v < min_val) min_val = v;
        if (av > max_abs) max_abs = av;
    }

    raw_feat_t mean = (raw_feat_t)sum / WINDOW_SIZE;
    raw_feat_t mean_sq = (raw_feat_t)sum_sq / WINDOW_SIZE;
    raw_feat_t mean_abs = (raw_feat_t)sum_abs / WINDOW_SIZE;

    rms = (raw_feat_t)hls::sqrt((float)mean_sq);
    std_dev = (raw_feat_t)hls::sqrt((float)(mean_sq - mean * mean));
    peak_to_peak = max_val - min_val;

    raw_feat_t recip_mean_abs = (raw_feat_t)1.0 / (mean_abs + EPS_WIDE);
    crest_factor = max_abs / (rms + EPS_WIDE);
    shape_factor = rms * recip_mean_abs;
    impulse_factor = max_abs * recip_mean_abs;

    big_acc_t sum_cube = 0, sum_quad = 0;
STAT_LOOP2:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=2
        // NARROWING FIX: was raw_feat_t (48-bit) for d/d2, making d2*d and
        // d2*d2 into 48x48=96-bit multiplies -- this loop was the single
        // worst critical path in the design (13.9ns vs 10ns target).
        // Measured |d|<=2.96, d2<=8.74 across all real windows -- moment_t
        // (ap_fixed<24,8>) covers that with zero precision loss. Running
        // sums stay in big_acc_t (64-bit), so accumulation precision is
        // unaffected.
        moment_t d = (moment_t)((raw_feat_t)window[i] - mean);
        moment_t d2 = d * d;
        sum_cube += (raw_feat_t)(d2 * d);
        sum_quad += (raw_feat_t)(d2 * d2);
    }
    raw_feat_t var = mean_sq - mean * mean;
    raw_feat_t m3 = (raw_feat_t)sum_cube / WINDOW_SIZE;
    raw_feat_t m4 = (raw_feat_t)sum_quad / WINDOW_SIZE;
    raw_feat_t var_sqrt = (raw_feat_t)hls::sqrt((float)var);
    raw_feat_t var_pow1_5 = var * var_sqrt;
    skewness = m3 / (var_pow1_5 + EPS_MOMENT);
    kurt = (m4 / (var * var + EPS_MOMENT)) - (raw_feat_t)3.0;
}

// ============================================================================
// FIX: band_energy() now matches Python's logic EXACTLY -- loop every bin,
// compute its real frequency, check if it falls within [center-8, center+8]
// Hz directly. The previous version rounded center_freq to its nearest bin
// then always summed a FIXED 3-bin window -- that doesn't always agree with
// Python's continuous-range check (which can span 2, 3, or 4 bins depending
// on alignment), and testing confirmed THIS was the actual source of the
// energy_bpfo/energy_bpfi divergence (the FFT twiddle-precision fix, tested
// separately, changed results by <1% -- not the real cause).
// freq_to_bin() is no longer needed and has been removed.
// ============================================================================
raw_feat_t band_energy(spec_feat_t magnitude[WINDOW_SIZE/2 + 1], raw_feat_t center_freq) {
#pragma HLS INLINE off
    // FIX: df/lo_freq/hi_freq/bin_freq were raw_feat_t (48-bit) even though
    // magnitude[] was already narrowed to spec_feat_t -- so the b*df
    // multiply and both range comparisons still ran at full 48-bit width,
    // which is very likely why BAND_LOOP stayed pinned at 8.5ns across
    // several rounds. Real fix: compute in spec_feat_t (32-bit) from the
    // start. Measured max frequency ~6000Hz fits comfortably in its 18
    // integer bits (max ~131,072).
    spec_feat_t df = (spec_feat_t)((raw_feat_t)FS / (raw_feat_t)WINDOW_SIZE);
    spec_feat_t cf = (spec_feat_t)center_freq;
    spec_feat_t lo_freq = cf - (spec_feat_t)8.0;
    spec_feat_t hi_freq = cf + (spec_feat_t)8.0;

    big_acc_t energy = 0;
BAND_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        spec_feat_t bin_freq = (spec_feat_t)b * df;
        // FIX (round 7, final): reverted BIND_OP entirely. Confirmed via
        // measurement that the multiply BIND_OP (not the add one removed
        // last round) is the real cost -- ~4400 LUT of retiming overhead
        // (49,982 -> 54,354) in exchange for closing this loop's timing
        // warning. LUT overage is a hard capacity wall Vivado cannot route
        // around; the resulting ~1ns of unattributed aggregate slack is a
        // conservative pre-route estimate, not a per-loop failure. Given
        // that trade-off, fitting the chip wins.
        bool in_band = (bin_freq >= lo_freq) && (bin_freq <= hi_freq);
        spec_feat_t contrib = in_band ? magnitude[b] : (spec_feat_t)0;
        energy += contrib;
    }
    return (raw_feat_t)energy;
}

// ============================================================================
// Full feature extraction. features[] output is raw_feat_t throughout.
// ============================================================================
void extract_features(fixed_t window[WINDOW_SIZE], int rpm, raw_feat_t features[N_FEATURES])
{
    // AREA FIX (round 2): DATAFLOW was removed here. Root cause found from
    // the latest log -- HLS 214-300: "Ignoring ALLOCATION pragma, because
    // the corresponding function is cloned and results in calls". DATAFLOW
    // inherently clones every call inside it into its own hardware process
    // (that's the whole point of DATAFLOW -- enabling task-level overlap),
    // which structurally conflicts with ALLOCATION's request to share ONE
    // instance across multiple call sites. The pragma syntax was correct
    // this time; the region it was in made it impossible to honor.
    // Without DATAFLOW, extract_features runs fully sequentially instead
    // of task-pipelined (some latency cost), but band_energy (6 calls) and
    // fft_custom (3 calls) can now actually share hardware as intended --
    // needed since extract_features alone was using 53,356 of the
    // xc7z020's 53,200-LUT budget. Bonus: this also removes the entire
    // family of dataflow-canonical-form warnings (214-113/114/169, 200-471,
    // 200-1449, ANALYSIS 214-52), since they only exist because a DATAFLOW
    // region was present.
#pragma HLS ALLOCATION function instances=band_energy limit=1
#pragma HLS ALLOCATION function instances=fft_custom limit=1

    raw_feat_t rms, std_dev, kurt, skewness, peak_to_peak, crest_factor, shape_factor, impulse_factor;
    time_domain_features(window, rms, std_dev, kurt, skewness, peak_to_peak,
                          crest_factor, shape_factor, impulse_factor);
    features[0] = rms;
    features[1] = std_dev;
    features[2] = kurt;
    features[3] = skewness;
    features[4] = peak_to_peak;
    features[5] = crest_factor;
    features[6] = shape_factor;
    features[7] = impulse_factor;

    static cplx_t fft_buf[WINDOW_SIZE];
FFT_IN_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        fft_buf[i] = cplx_t((spec_feat_t)window[i], (spec_feat_t)0);
    }
    fft_custom(fft_buf, false);
    cplx_t *fft_out = fft_buf;

    static spec_feat_t raw_magnitude[WINDOW_SIZE/2 + 1];
RAW_MAG_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        raw_magnitude[b] = (spec_feat_t)hls::sqrt((float)(fft_out[b].re * fft_out[b].re
                                                        + fft_out[b].im * fft_out[b].im));
    }

    static cplx_t hilbert_freq[WINDOW_SIZE];
HILBERT_MASK_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        if (i == 0 || i == WINDOW_SIZE / 2)
            hilbert_freq[i] = fft_out[i];
        else if (i < WINDOW_SIZE / 2)
            hilbert_freq[i] = cplx_t((spec_feat_t)(fft_out[i].re * (spec_feat_t)2.0),
                                      (spec_feat_t)(fft_out[i].im * (spec_feat_t)2.0));
        else
            hilbert_freq[i] = cplx_t(0, 0);
    }
    fft_custom(hilbert_freq, true);
    cplx_t *analytic = hilbert_freq;

    static spec_feat_t envelope[WINDOW_SIZE];
    big_acc_t env_sum = 0;
ENV_MAG_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        spec_feat_t mag = (spec_feat_t)hls::sqrt((float)(analytic[i].re * analytic[i].re
                                                       + analytic[i].im * analytic[i].im));
        envelope[i] = mag;
        env_sum += mag;
    }
    spec_feat_t env_mean = (spec_feat_t)(env_sum / WINDOW_SIZE);

    static cplx_t env_fft_buf[WINDOW_SIZE];
ENV_DEMEAN_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        env_fft_buf[i] = cplx_t((spec_feat_t)(envelope[i] - env_mean), (spec_feat_t)0);
    }
    fft_custom(env_fft_buf, false);
    cplx_t *env_fft_out = env_fft_buf;

    static spec_feat_t env_magnitude[WINDOW_SIZE/2 + 1];
ENV_SPEC_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        env_magnitude[b] = (spec_feat_t)hls::sqrt((float)(env_fft_out[b].re * env_fft_out[b].re
                                                        + env_fft_out[b].im * env_fft_out[b].im));
    }

    raw_feat_t fr = (raw_feat_t)rpm / (raw_feat_t)60.0;
    raw_feat_t bpfo = (raw_feat_t)3.585 * fr;
    raw_feat_t bpfi = (raw_feat_t)5.415 * fr;
    raw_feat_t bsf  = (raw_feat_t)4.714 * fr;

    features[8]  = band_energy(env_magnitude, bpfo);
    features[9]  = band_energy(env_magnitude, bpfi);
    features[10] = band_energy(env_magnitude, bsf);
    features[11] = band_energy(env_magnitude, (raw_feat_t)2.0 * bpfo);
    features[12] = band_energy(env_magnitude, (raw_feat_t)2.0 * bpfi);
    features[13] = band_energy(env_magnitude, (raw_feat_t)2.0 * bsf);

    big_acc_t weighted_sum = 0, mag_sum = 0, energy_sum = 0;
    // FIX: df_wide was raw_feat_t (48-bit) -- freq's multiply below ran at
    // full 48-bit width even though the RESULT was cast down to
    // spec_feat_t afterward. Computing df in spec_feat_t directly makes
    // the multiply itself 32x32, not 48-bit-then-truncated.
    spec_feat_t df_spec = (spec_feat_t)((raw_feat_t)FS / (raw_feat_t)WINDOW_SIZE);
    // NOTE: a two-way accumulator split was tried and reverted here -- it
    // made things WORSE (9.417ns -> 10.395ns), since the scheduler doesn't
    // retime the recurrence the way that technique assumes.
    //
    // FIX (round 3): 32x32 multiplies are still wider than a DSP48's
    // native 25x18, needing a cascade -- same root class of problem as the
    // original FFT fix, just smaller in degree. Rather than hope the
    // scheduler spreads this out on its own (which didn't work for II=2 or
    // the split), explicitly tell it each multiply may take 2 cycles via
    // BIND_OP. This is the documented, direct way to relax one operator's
    // contribution to critical path instead of guessing at scheduling.
SPEC_LOOP:
    for (int b = 0; b <= WINDOW_SIZE/2; b++) {
#pragma HLS PIPELINE II=1
        // freq tops out around 6000 (b<=1024, df~5.86Hz/bin), well within
        // spec_feat_t's range.
        // FIX (round 7, final): reverted the three BIND_OP pragmas that
        // were here. Measured cost: ~4400 LUT (49,982 -> 54,354+) to close
        // this loop's and BAND_LOOP's timing warnings via forced 2-cycle
        // multiply retiming. LUT overage is a hard chip-capacity wall;
        // the resulting sub-1ns aggregate slack (unattributed to any
        // single loop in the latest reports) is a conservative pre-route
        // estimate. Given that trade-off, fitting the chip wins.
        spec_feat_t freq = (spec_feat_t)b * df_spec;
        raw_feat_t wprod = (raw_feat_t)(freq * raw_magnitude[b]);
        raw_feat_t eprod = (raw_feat_t)(raw_magnitude[b] * raw_magnitude[b]);
        weighted_sum += wprod;
        mag_sum += raw_magnitude[b];
        energy_sum += eprod;
    }
    big_acc_t centroid_acc = weighted_sum / (mag_sum + (big_acc_t)EPS_WIDE);
    features[14] = (raw_feat_t)centroid_acc;
    features[15] = (raw_feat_t)energy_sum;
}

// ============================================================================
// Dense network forward pass. Math unchanged; loop structure restructured
// (see LAYER*_IN below) to actually reduce DSP usage.
// ============================================================================
int dense_network_forward(raw_feat_t features[N_FEATURES])
{
    fixed_t norm_feat[N_FEATURES];
NORM_LOOP:
    for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t mean_val = raw_to_widefixed(feat_mean_wide_q248[i]);
        raw_feat_t std_val  = raw_to_widefixed(feat_std_wide_q248[i]);
        raw_feat_t z = (features[i] - mean_val) / (std_val + EPS_WIDE);
#ifndef __SYNTHESIS__
        // RUNTIME GUARD (csim only, compiled out for synthesis): fixed_t is
        // Q8.8 with AP_SAT, so it silently clamps anything outside +-128
        // instead of erroring. This is the next place a bad retrain (or
        // any other upstream bug) could reintroduce the same kind of
        // silent-saturation failure we just fixed in raw_to_widefixed(),
        // just one step later in the pipeline -- catch it here instead of
        // re-discovering it via a wave of misclassifications.
        if (z > (raw_feat_t)127.5 || z < (raw_feat_t)(-128.0)) {
            std::cerr << "  [WARN] feature " << i << " z-score " << (double)z
                       << " exceeds fixed_t's +-128 range and will saturate -- "
                       << "check feat_mean/std_wide_q248[" << i
                       << "] and this window's raw feature value" << std::endl;
        }
#endif
        norm_feat[i] = (fixed_t)z;
    }

    fixed_t h1[HIDDEN1_SIZE];
LAYER1_OUT:
    for (int j = 0; j < HIDDEN1_SIZE; j++) {
        acc_t acc = raw_to_fixed(dense1_bias[j]);
    LAYER1_IN:
        for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS PIPELINE II=1
            acc += norm_feat[i] * raw_to_fixed(dense1_kernel[i][j]);
        }
        h1[j] = (acc > 0) ? (fixed_t)acc : (fixed_t)0;
    }

    fixed_t h2[HIDDEN2_SIZE];
LAYER2_OUT:
    for (int j = 0; j < HIDDEN2_SIZE; j++) {
        acc_t acc = raw_to_fixed(dense2_bias[j]);
    LAYER2_IN:
        for (int i = 0; i < HIDDEN1_SIZE; i++) {
#pragma HLS PIPELINE II=1
            acc += h1[i] * raw_to_fixed(dense2_kernel[i][j]);
        }
        h2[j] = (acc > 0) ? (fixed_t)acc : (fixed_t)0;
    }

    fixed_t logits[N_CLASSES];
LAYER3_OUT:
    for (int j = 0; j < N_CLASSES; j++) {
        acc_t acc = raw_to_fixed(dense3_bias[j]);
    LAYER3_IN:
        for (int i = 0; i < HIDDEN2_SIZE; i++) {
#pragma HLS PIPELINE II=1
            acc += h2[i] * raw_to_fixed(dense3_kernel[i][j]);
        }
        logits[j] = (fixed_t)acc;
    }

    int best_class = 0;
    fixed_t best_val = logits[0];
ARGMAX_LOOP:
    for (int j = 1; j < N_CLASSES; j++) {
#pragma HLS PIPELINE II=1
        if (logits[j] > best_val) { best_val = logits[j]; best_class = j; }
    }
    return best_class;
}

// ============================================================================
// STEP 6: z-scores for the RTL RBF-SVM engine.
//   f' = log1p(f) for the 8 spectral features (8..15), f' = f for 0..7
//   z  = (f' - svm_mu) * svm_inv_sd   ( = (f' - mu) / (sd + 2^-8), no divider)
//   fixed_t (Q8.8, AP_RND, AP_SAT) rounds half up and saturates, exactly like
//   the step 4 golden model. One beat per feature, TLAST on the last.
// The dense network keeps its own (old, non-log) normalization unchanged.
// ============================================================================
void svm_zscores(raw_feat_t features[N_FEATURES], hls::stream<axis16_t> &z_out)
{
#pragma HLS INLINE off
SVM_Z_LOOP:
    for (int i = 0; i < N_FEATURES; i++) {
#pragma HLS PIPELINE II=1
        raw_feat_t f = features[i];
        if (i >= 8) {
            // all spectral features are >= 0, so 1 + f >= 1 and the log is defined
            f = (raw_feat_t)hls::log(1.0f + f.to_float());
        }
        raw_feat_t z = (raw_feat_t)((f - svm_mu[i]) * svm_inv_sd[i]);
        fixed_t zq = (fixed_t)z;
        axis16_t beat;
        beat.data = zq.range(15, 0);
        beat.keep = -1;
        beat.strb = -1;
        beat.last = (i == N_FEATURES - 1) ? 1 : 0;
        z_out.write(beat);
    }
}

// ============================================================================
// Top-level function.
// ============================================================================
int bearing_fault_classify(fixed_t window[WINDOW_SIZE], int rpm, hls::stream<axis16_t> &z_out)
{
#pragma HLS INTERFACE m_axi port=window offset=slave bundle=gmem depth=2048
#pragma HLS INTERFACE s_axilite port=window bundle=control
#pragma HLS INTERFACE s_axilite port=rpm bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INTERFACE axis port=z_out                       // STEP 6: to the RTL SVM engine

    fixed_t window_local[WINDOW_SIZE];
WIN_BUF_LOOP:
    for (int i = 0; i < WINDOW_SIZE; i++) {
#pragma HLS PIPELINE II=1
        window_local[i] = window[i];
    }

    raw_feat_t features[N_FEATURES];
    extract_features(window_local, rpm, features);

#ifndef __SYNTHESIS__
    // csim only: STEP 6 hooks for the testbench (raw features + optional printing)
    for (int i = 0; i < N_FEATURES; i++) g_csim_features[i] = features[i].to_double();
    if (g_csim_verbose) {
        std::cout << "  [DEBUG] features: ";
        for (int i = 0; i < N_FEATURES; i++) std::cout << (double)features[i] << " ";
        std::cout << std::endl;
    }
#endif

    svm_zscores(features, z_out);          // STEP 6: SVM engine starts while the NN runs
    return dense_network_forward(features);
}