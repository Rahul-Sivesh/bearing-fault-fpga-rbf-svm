// local stand-in for Vitis hls_stream.h (local build only)
#ifndef HLS_STREAM_SHIM_H
#define HLS_STREAM_SHIM_H
#include <deque>
namespace hls { template <typename T> class stream { std::deque<T> q; public:
  void write(const T &v) { q.push_back(v); }  T read() { T v = q.front(); q.pop_front(); return v; }
  bool empty() const { return q.empty(); }  size_t size() const { return q.size(); } }; }
#endif
