"""R05 experiment (MTPLX_R05_ROUTE_TAIL, default off): the MoE routing tail as ONE kernel.

Replaces softmax(precise) -> argpartition -> take_along_axis -> sum -> divide
(5 kernels and their scaffold, per layer, to make top_k indices and top_k
scores) for one decode row. One threadgroup of N threads (N = experts <= 1024):
thread i owns expert i.

Not bit-exact by contract: the float32 sum order of the softmax and the order
of the top-k outputs (here: by descending probability, ties to the lower index)
differ from MLX. Scores round to T the same way (probability to T, top-k sum in
T steps, quotient to T).
"""

from functools import lru_cache

import mlx.core as mx

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

_SRC = """
    constexpr int N = N_c;
    constexpr int K = K_c;
    threadgroup float tg_e[N_c];
    threadgroup float tg_p[N_c];
    threadgroup float tg_top[K_c];
    const uint i = thread_position_in_threadgroup.x;
    if (i >= (uint)N) return;

    float m = (float)logits[0];
    for (int j = 1; j < N; ++j) m = metal::max(m, (float)logits[j]);
    tg_e[i] = metal::precise::exp((float)logits[i] - m);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s = 0.0f;
    for (int j = 0; j < N; ++j) s += tg_e[j];
    const float p = (float)((T)(tg_e[i] / s));
    tg_p[i] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int rank = 0;
    for (int j = 0; j < N; ++j) {
        const float pj = tg_p[j];
        rank += (pj > p || (pj == p && (uint)j < i)) ? 1 : 0;
    }
    if (rank < K) tg_top[rank] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rank < K) {
        float t = 0.0f;
        for (int j = 0; j < K; ++j) t = (float)((T)(t + tg_top[j]));
        inds[rank] = i;
        scores[rank] = NORM_c ? (T)(p / t) : (T)p;
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_r05_route_tail",
        input_names=["logits"],
        output_names=["inds", "scores"],
        header=_HEADER,
        source=_SRC,
    )


def supports(n_experts: int, top_k: int) -> bool:
    return 0 < top_k <= n_experts <= 1024


def route_tail(logits: mx.array, top_k: int, norm: bool):
    """logits [N] (router output of one row). Returns (inds uint32 [top_k], scores T [top_k])."""
    n = int(logits.shape[0])
    inds, scores = _kernel()(
        inputs=[logits],
        template=[("T", logits.dtype), ("N_c", n), ("K_c", int(top_k)), ("NORM_c", bool(norm))],
        grid=(n, 1, 1),
        threadgroup=(n, 1, 1),
        output_shapes=[(int(top_k),), (int(top_k),)],
        output_dtypes=[mx.uint32, logits.dtype],
    )
    return inds, scores
