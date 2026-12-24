// MLX's two command-buffer limits, read and set while the process runs.
//
// MLX closes its open command buffer when the buffer holds more than max_ops
// operations, or when the arrays it has bound add up to more than max_mb
// (counted in units of 2^20 elements).
//
// A decode step that runs on MLX's graph binds whole weight tensors of
// gigabytes, so the size rule closes a buffer after nearly every launch (plain
// decode on Flash-Next: 389 command buffers a token for 828 launches).  A
// prefill needs the rule: it is what bounds the temporaries one buffer can pin.
// So the size limit has to differ between two phases of one process.
//
// MLX 0.33 reads both numbers through its config at every check, and has a
// setter for them.  Before 0.33 there was none, and this file wrote into the
// device object: on 0.33 such a write has no effect.
#include <mutex>

#include "mlx/backend/metal/device.h"
#include "mlx/config.h"

#include "engine.h"

namespace mtplx_engine {

namespace {

constexpr const char* kOps = "MLX_MAX_OPS_PER_BUFFER";
constexpr const char* kMb = "MLX_MAX_MB_PER_BUFFER";
std::mutex g_mutex;

}  // namespace

// Returns the limits from before the call, as it always did.
bool command_buffer_limits(int* ops, int* mb, int set_ops, int set_mb) {
  std::lock_guard<std::mutex> lock(g_mutex);
  auto& device = mlx::core::metal::device(mlx::core::Device::gpu);
  const auto [default_ops, default_mb] = device.get_default_max_ops_mb_per_buffer();
  *ops = mlx::core::config::get(kOps, default_ops);
  *mb = mlx::core::config::get(kMb, default_mb);
  if (set_ops > 0) {
    mlx::core::config::update(kOps, set_ops);
  }
  if (set_mb > 0) {
    mlx::core::config::update(kMb, set_mb);
  }
  return true;
}

}  // namespace mtplx_engine
