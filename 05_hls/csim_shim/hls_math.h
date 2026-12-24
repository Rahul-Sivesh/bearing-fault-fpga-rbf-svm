// C-simulation stand-in for Vitis HLS hls_math.h (local build only - Vitis uses its own)
#ifndef HLS_MATH_SHIM_H
#define HLS_MATH_SHIM_H
#include <cmath>
namespace hls { inline float sqrt(float x) { return std::sqrt(x); }
                inline float log(float x)  { return std::log(x); } }
#endif
