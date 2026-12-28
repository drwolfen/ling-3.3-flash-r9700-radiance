// Expand logical ratio-token block IDs from qsa_select(logical=1) into physical kv_latent
// token slot indices for mla_attn_sparse. One workgroup per query row preserves exact (k, j)
// ordering and packs valid slots without -1 gaps before length[m].

#include "gen_common.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kWave    = 32;
constexpr int kWaves   = kThreads / kWave;

__device__ __forceinline__ void counts_before(const uint32_t* wsum, int lane, int wave,
                                              uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kWaves ? wsum[lane] : 0u;
    const uint32_t inc = gen_wave_prefix_u32(c, lane);
    const int      w   = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kWaves - 1);
}

template <bool IsRatio4>
__global__ __launch_bounds__(kThreads) void csa_blocks_to_slots_kernel(
    const int32_t* __restrict__ sel, const int32_t* __restrict__ nsel,
    const int32_t* __restrict__ kv_bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, int32_t* __restrict__ slots,
    int32_t* __restrict__ length, int topk, int ratio, int bsz, int nseq,
    int max_kv_blocks, int64_t sel_ld, int64_t bt_ld, int64_t sl_ld,
    int64_t ns_s, int64_t pos_s, int64_t cu_s, int64_t len_s) {
    __shared__ uint32_t wsum[kWaves];
    __shared__ int      sh_seq;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & (kWave - 1);
    const int wave = t >> 5;

    if (t == 0) sh_seq = 0;
    __syncthreads();
    for (int i = t; i < nseq; i += kThreads)
        if (m >= cu[(int64_t)i * cu_s] && m < cu[(int64_t)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = pos[(int64_t)m * pos_s];
    const int r   = IsRatio4 ? 4 : ratio;
    const int max_ent = topk + 1;
    const int max_out = max_ent * r;

    int n_ent = nsel[(int64_t)m * ns_s];
    if (n_ent < 0) n_ent = 0;
    if (n_ent > max_ent) n_ent = max_ent;

    const int32_t* se = sel   + (int64_t)m   * sel_ld;
    const int32_t* tb = kv_bt + (int64_t)seq * bt_ld;
    int32_t*       ou = slots + (int64_t)m   * sl_ld;

    uint32_t out = 0u;
    const bool p_partial = p >= 0 && ((p + 1) % r != 0);
    const int  p_last_blk = p >= 0 ? (p + 1) / r : -1;
    const int  p_part_lim = p >= 0 ? (p % r) + 1 : 0;

    for (int k0 = 0; k0 < n_ent; k0 += kThreads) {
        const int k = k0 + t;
        int32_t sv[4];
        int32_t b = -1;
        int     lim = 0;
        uint32_t mine = 0u;

        if (k < n_ent && p >= 0) {
            b = se[k];
            if (b >= 0) {
                const bool partial = (k == n_ent - 1 && p_partial && b == p_last_blk);
                lim = partial ? p_part_lim : r;
                if (IsRatio4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j >= lim) break;
                        const int64_t tok_pos = (int64_t)b * 4 + j;
                        if (tok_pos > p) continue;
                        const int64_t kv_blk = tok_pos / bsz;
                        const int64_t kv_off = tok_pos % bsz;
                        const int32_t phys = kv_blk < max_kv_blocks ? tb[kv_blk] : -1;
                        if (phys >= 0) sv[mine++] = phys * bsz + (int32_t)kv_off;
                    }
                } else {
                    for (int j = 0; j < lim; ++j) {
                        const int64_t tok_pos = (int64_t)b * r + j;
                        if (tok_pos > p) continue;
                        const int64_t kv_blk = tok_pos / bsz;
                        const int32_t phys = kv_blk < max_kv_blocks ? tb[kv_blk] : -1;
                        if (phys >= 0) ++mine;
                    }
                }
            }
        }

        const uint32_t inc = gen_wave_prefix_u32(mine, lane);
        if (lane == kWave - 1) wsum[wave] = inc;
        __syncthreads();
        uint32_t before = 0u, tot = 0u;
        counts_before(wsum, lane, wave, &before, &tot);
        uint32_t dst = out + before + (inc - mine);

        if (IsRatio4) {
            for (uint32_t j = 0u; j < mine; ++j) ou[dst + j] = sv[j];
        } else if (mine > 0u) {
            for (int j = 0; j < lim; ++j) {
                const int64_t tok_pos = (int64_t)b * r + j;
                if (tok_pos > p) continue;
                const int64_t kv_blk = tok_pos / bsz;
                const int64_t kv_off = tok_pos % bsz;
                const int32_t phys = kv_blk < max_kv_blocks ? tb[kv_blk] : -1;
                if (phys >= 0) ou[dst++] = phys * bsz + (int32_t)kv_off;
            }
        }

        out += tot;
        __syncthreads();
    }

    if (t == 0) length[(int64_t)m * len_s] = (int32_t)out;
    for (int i = (int)out + t; i < max_out; i += kThreads) ou[i] = -1;
}

}  // namespace

extern "C" int gen_rad_csa_blocks_to_slots(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return GEN_NO(RAD_E_INVAL);
    const RadTensor* sel    = gen_opt(a, 0);
    const RadTensor* nsel   = gen_opt(a, 1);
    const RadTensor* kv_bt  = gen_opt(a, 2);
    const RadTensor* pos    = gen_opt(a, 3);
    const RadTensor* cu     = gen_opt(a, 4);
    const RadTensor* slots  = gen_opt(a, 5);
    const RadTensor* length = gen_opt(a, 6);
    if (!sel || !nsel || !kv_bt || !pos || !cu || !slots || !length) return GEN_NO(RAD_E_INVAL);
    if (sel->dtype != RAD_I32 || nsel->dtype != RAD_I32 || kv_bt->dtype != RAD_I32 ||
        pos->dtype != RAD_I32 || cu->dtype != RAD_I32 || slots->dtype != RAD_I32 ||
        length->dtype != RAD_I32)
        return GEN_NO(RAD_E_DTYPE);

    const long long topk  = gen_geti_or(a, "topk", 0);
    const long long ratio = gen_geti_or(a, "ratio", 0);
    const long long bsz   = gen_geti_or(a, "block_size", 0);
    if (topk <= 0 || ratio <= 0 || bsz <= 0) return GEN_NO(RAD_E_SHAPE);
    if (sel->rank != 2 || kv_bt->rank != 2 || slots->rank != 2 || cu->rank != 1)
        return GEN_NO(RAD_E_SHAPE);

    const long long M = sel->shape[0];
    const long long nseq = cu->shape[0] - 1;
    const long long max_ent = topk + 1;
    const long long max_out = max_ent * ratio;
    const long long max_kv_blocks = kv_bt->shape[1];
    if (M <= 0 || nseq <= 0 || max_kv_blocks <= 0) return GEN_NO(RAD_E_SHAPE);
    if (sel->shape[1] < max_ent || kv_bt->shape[0] < nseq) return GEN_NO(RAD_E_SHAPE);
    if (slots->shape[0] < M || slots->shape[1] < max_out) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(nsel) < M || gen_numel(pos) < M || gen_numel(length) < M)
        return GEN_NO(RAD_E_SHAPE);
    if (sel->stride[1] != 1 || sel->stride[0] < max_ent ||
        kv_bt->stride[1] != 1 || kv_bt->stride[0] < max_kv_blocks ||
        slots->stride[1] != 1 || slots->stride[0] < max_out ||
        nsel->stride[0] < 1 || pos->stride[0] < 1 || cu->stride[0] < 1 || length->stride[0] < 1)
        return GEN_NO(RAD_E_STRIDE);

    if (ratio == 4) {
        return GEN_EMIT(stream, csa_blocks_to_slots_kernel<true>, dim3((unsigned)M),
                        dim3(kThreads), 0, (const int32_t*)sel->data, (const int32_t*)nsel->data,
                        (const int32_t*)kv_bt->data, (const int32_t*)pos->data,
                        (const int32_t*)cu->data, (int32_t*)slots->data,
                        (int32_t*)length->data, (int)topk, 4, (int)bsz, (int)nseq,
                        (int)max_kv_blocks, sel->stride[0], kv_bt->stride[0], slots->stride[0],
                        nsel->stride[0], pos->stride[0], cu->stride[0], length->stride[0]);
    }
    return GEN_EMIT(stream, csa_blocks_to_slots_kernel<false>, dim3((unsigned)M),
                    dim3(kThreads), 0, (const int32_t*)sel->data, (const int32_t*)nsel->data,
                    (const int32_t*)kv_bt->data, (const int32_t*)pos->data,
                    (const int32_t*)cu->data, (int32_t*)slots->data,
                    (int32_t*)length->data, (int)topk, (int)ratio, (int)bsz, (int)nseq,
                    (int)max_kv_blocks, sel->stride[0], kv_bt->stride[0], slots->stride[0],
                    nsel->stride[0], pos->stride[0], cu->stride[0], length->stride[0]);
}
