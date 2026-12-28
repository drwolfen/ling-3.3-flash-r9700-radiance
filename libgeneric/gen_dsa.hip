#include <hip/hip_runtime.h>
#include "gen_common.h"
#include "gen_fwht.h"
#include <climits>
#include <cstdlib>
#include <cstring>

__device__ __forceinline__ uint32_t gen_e4m3_pack4(float a, float b, float c, float d, float inv) {
    return gen_f32_to_e4m3(a * inv) | (gen_f32_to_e4m3(b * inv) << 8) |
           (gen_f32_to_e4m3(c * inv) << 16) | (gen_f32_to_e4m3(d * inv) << 24);
}

namespace {
__global__ void dsa_query_kernel(const uint16_t* x, uint8_t* q, float* scale, long xp, long qp,
                                 long sp, int rows) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) v[d] = bf16_to_f32(x[(long)r * xp + lane * 4 + d]);
    gen_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = bf16_to_f32(f32_to_bf16(v[d] * 0.08838834764831845f));
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
    const float sc = __uint_as_float((bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0));
    if (!lane) scale[(long)r * sp] = sc;
    const uint32_t packed = gen_e4m3_pack4(v[0], v[1], v[2], v[3], 1.0f / sc);
    uint8_t* dst = q + (long)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
}
int query_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    RadTensor x = a->t[0];
    const auto &q = a->t[1], &s = a->t[2];
    if (x.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !q.data || !s.data) return RAD_E_INVAL;
    if (gen_geti_or(a, "n", 0) != 128) return RAD_E_SHAPE;
    if (x.rank == 2 && x.shape[1] > 128 && x.shape[1] % 128 == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / 128;
        x.shape[1] = 128;
        x.stride[0] = 128;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > INT_MAX - 3 || x.shape[1] != 128 ||
        q.shape[0] != x.shape[0] || q.shape[1] != 128 || s.shape[0] != x.shape[0] ||
        s.shape[1] != 1 || x.stride[1] != 1 || q.stride[1] != 1 || s.stride[1] != 1 ||
        x.stride[0] < 128 || q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;
    return GEN_EMIT(stream, dsa_query_kernel, dim3((x.shape[0] + 3) / 4), dim3(128), 0,
                    (const uint16_t*)x.data, (uint8_t*)q.data, (float*)s.data, x.stride[0],
                    q.stride[0], s.stride[0], (int)x.shape[0]);
}

/* One wave per pool: all softmax channels and the full Hadamard stay in registers. */
__global__ void dsa_pool_kernel(const uint16_t* kg, const float* ape, uint8_t* q, float* scale,
                                const int* page, uint8_t* cache, long kp, long ap, long qp, long sp,
                                long pp, long cp, int rows, int pages) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int col = lane * 4 + d;
        float g[4], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] = bf16_to_f32(kg[((long)r * 4 + j) * kp + 128 + col]) + ape[(long)j * ap + col];
            mx = fmaxf(mx, g[j]);
        }
        float num = 0, den = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = expf(g[j] - mx);
            num += p * bf16_to_f32(kg[((long)r * 4 + j) * kp + col]);
            den += p;
        }
        v[d] = bf16_to_f32(f32_to_bf16(num / den));
    }
    gen_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = bf16_to_f32(f32_to_bf16(v[d] * 0.08838834764831845f));
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
    const float sc = __uint_as_float((bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0));
    if (!lane) scale[(long)r * sp] = sc;
    const uint32_t packed = gen_e4m3_pack4(v[0], v[1], v[2], v[3], 1.0f / sc);
    uint8_t* dst = q + (long)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
    if (cache) {
        const int p = page[(long)r * pp];
        if (p >= 0 && p < pages) {
            uint8_t* out = cache + (long)p * cp;
            *(uint32_t*)(out + lane * 4) = packed;
            if (!lane) *(float*)(out + 128) = sc;
        }
    }
}
int pool_body(const RadArgs* a, RadStream stream) {
    if (gen_geti_or(a, "block_size", 4) != 4) return RAD_E_SHAPE;
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const auto &kg = a->t[0], &ape = a->t[1], &q = a->t[2], &s = a->t[3];
    const auto *page = rad_arg_in(a, 4), *cache = rad_arg_in(a, 5);
    if ((page != nullptr) != (cache != nullptr)) return RAD_E_INVAL;
    if (cache &&
        (page->dtype != RAD_I32 || page->rank != 1 || page->shape[0] != q.shape[0] ||
         page->stride[0] < 1 || cache->dtype != RAD_U8 || cache->rank != 4 || cache->shape[0] < 1 ||
         cache->shape[0] > INT_MAX || cache->shape[1] != 1 || cache->shape[2] != 4 ||
         cache->shape[3] != 34 || cache->stride[3] != 1 || cache->stride[2] != 34 ||
         cache->stride[0] < 136 || cache->stride[0] % 4 || ((uintptr_t)cache->data & 3)))
        return RAD_E_SHAPE;
    if (kg.dtype != RAD_BF16 || ape.dtype != RAD_F32 || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (gen_geti_or(a, "n", 0) != 128 || gen_geti_or(a, "ratio", 0) != 4 || kg.rank != 2 ||
        ape.rank != 2 || q.rank != 2 || s.rank != 2 || !kg.data || !ape.data || !q.data ||
        !s.data || q.shape[0] < 1 || q.shape[0] > INT_MAX / 4 || kg.shape[0] != q.shape[0] * 4 ||
        kg.shape[1] != 256 || ape.shape[0] != 4 || ape.shape[1] != 128 || q.shape[1] != 128 ||
        s.shape[0] != q.shape[0] || s.shape[1] != 1 || kg.stride[1] != 1 || ape.stride[1] != 1 ||
        q.stride[1] != 1 || s.stride[1] != 1 || kg.stride[0] < 256 || ape.stride[0] < 128 ||
        q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;
    return GEN_EMIT(
        stream, dsa_pool_kernel, dim3((q.shape[0] + 3) / 4), dim3(128), 0, (const uint16_t*)kg.data,
        (const float*)ape.data, (uint8_t*)q.data, (float*)s.data,
        page ? (const int*)page->data : nullptr, cache ? (uint8_t*)cache->data : nullptr,
        kg.stride[0], ape.stride[0], q.stride[0], s.stride[0], page ? page->stride[0] : 0,
        cache ? cache->stride[0] : 0, (int)q.shape[0], cache ? (int)cache->shape[0] : 0);
}
}
extern "C" int gen_rad_dsa_pool(const RadArgs* a, RadStream stream) { return pool_body(a, stream); }
extern "C" int gen_rad_dsa_query(const RadArgs* a, RadStream stream) {
    return query_body(a, stream);
}

namespace {
/* One wave per block: weighted pool, LayerNorm, leading-64 interleaved RoPE, FWHT and E4M3 pack
 * all stay in registers (128/32 = 4 channels/lane, pairs (2i, 2i+1) are lane-local). */
__global__ void csa_pool_kernel(const uint16_t* kg, const float* ape, const float* gain,
                                const float* bias, const int* bpos, uint8_t* q, float* scale,
                                const int* page, uint8_t* cache, long kp, long ap, long gs,
                                long bs, long bp, long qp, long sp, long pp, long cp, int rows,
                                int pages, float eps, float theta, float rscale, int bm_multi,
                                int s12) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    float v[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int col = lane * 4 + d;
        float g[4], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g[j] = bf16_to_f32(kg[((long)r * 4 + j) * kp + 128 + col]) + ape[(long)j * ap + col];
            mx = fmaxf(mx, g[j]);
        }
        float num = 0, den = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = expf(g[j] - mx);
            num += p * bf16_to_f32(kg[((long)r * 4 + j) * kp + col]);
            den += p;
        }
        v[d] = bf16_to_f32(f32_to_bf16(num / den));
    }
    float sum = v[0] + v[1] + v[2] + v[3];
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    const float mean = sum * (1.0f / 128.0f);
    float ss = 0.0f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const float df = v[d] - mean;
        ss += df * df;
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) ss += __shfl_xor(ss, mask, 32);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int col = lane * 4 + d;
        v[d] = bf16_to_f32(
            f32_to_bf16((v[d] - mean) * inv * gain[(long)col * gs] + bias[(long)col * bs]));
    }
    if (lane < 16) {
        const long b0 = (long)r * bp;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = lane * 2 + k;
            const int comp = (bm_multi && i < s12) ? ((i & 1) ? 2 : 1) : 0;
            const float pv = (float)bpos[b0 + comp] / rscale;
            const float inv_freq = 1.0f / powf(theta, (float)(2 * i) * (1.0f / 64.0f));
            float sn, cs;
            sincosf(pv * inv_freq, &sn, &cs);
            const float e = v[k * 2], o = v[k * 2 + 1];
            v[k * 2]     = bf16_to_f32(f32_to_bf16(e * cs - o * sn));
            v[k * 2 + 1] = bf16_to_f32(f32_to_bf16(e * sn + o * cs));
        }
    }
    gen_fwht_wave<128>(v, lane);
    float am = 1e-4f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        v[d] = bf16_to_f32(f32_to_bf16(v[d] * 0.08838834764831845f));
        am = fmaxf(am, fabsf(v[d]));
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) am = fmaxf(am, __shfl_xor(am, mask, 32));
    const uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
    const float sc = __uint_as_float((bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0));
    if (!lane) scale[(long)r * sp] = sc;
    const uint32_t packed = gen_e4m3_pack4(v[0], v[1], v[2], v[3], 1.0f / sc);
    uint8_t* dst = q + (long)r * qp + lane * 4;
    if (((uintptr_t)dst & 3) == 0)
        *(uint32_t*)dst = packed;
    else {
#pragma unroll
        for (int d = 0; d < 4; ++d) dst[d] = (uint8_t)(packed >> (8 * d));
    }
    if (cache) {
        const int p = page[(long)r * pp];
        if (p >= 0 && p < pages) {
            uint8_t* out = cache + (long)p * cp;
            *(uint32_t*)(out + lane * 4) = packed;
            if (!lane) *(float*)(out + 128) = sc;
        }
    }
}

int csa_pool_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const auto &kg = a->t[0], &ape = a->t[1], &gain = a->t[2], &bias = a->t[3];
    const auto &bpos = a->t[4], &q = a->t[5], &s = a->t[6];
    const auto *page = rad_arg_in(a, 7), *cache = rad_arg_in(a, 8);
    if ((page != nullptr) != (cache != nullptr)) return RAD_E_INVAL;
    if (gen_geti_or(a, "n", 0) != 128 || gen_geti_or(a, "ratio", 0) != 4 ||
        gen_geti_or(a, "rotary_dim", 64) != 64)
        return RAD_E_SHAPE;
    if (cache &&
        (gen_geti_or(a, "block_size", 4) != 4 || page->dtype != RAD_I32 || page->rank != 1 ||
         page->shape[0] != q.shape[0] || page->stride[0] < 1 || cache->dtype != RAD_U8 ||
         cache->rank != 4 || cache->shape[0] < 1 || cache->shape[0] > INT_MAX ||
         cache->shape[1] != 1 || cache->shape[2] != 4 || cache->shape[3] != 34 ||
         cache->stride[3] != 1 || cache->stride[2] != 34 || cache->stride[0] < 136 ||
         cache->stride[0] % 4 || ((uintptr_t)cache->data & 3)))
        return RAD_E_SHAPE;
    if (kg.dtype != RAD_BF16 || ape.dtype != RAD_F32 || gain.dtype != RAD_F32 ||
        bias.dtype != RAD_F32 || bpos.dtype != RAD_I32 || q.dtype != RAD_F8E4M3 ||
        s.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (kg.rank != 2 || ape.rank != 2 || gain.rank != 1 || bias.rank != 1 ||
        (bpos.rank != 1 && bpos.rank != 2) || q.rank != 2 || s.rank != 2 ||
        !kg.data || !ape.data || !gain.data || !bias.data || !bpos.data || !q.data || !s.data ||
        q.shape[0] < 1 || q.shape[0] > INT_MAX / 4 || kg.shape[0] != q.shape[0] * 4 ||
        kg.shape[1] != 256 || ape.shape[0] != 4 || ape.shape[1] != 128 || gain.shape[0] != 128 ||
        bias.shape[0] != 128 ||
        (bpos.rank == 1 ? bpos.shape[0] < q.shape[0]
                        : (bpos.shape[0] < q.shape[0] || bpos.shape[1] < 3)) ||
        q.shape[1] != 128 || s.shape[0] != q.shape[0] || s.shape[1] != 1 ||
        kg.stride[1] != 1 || ape.stride[1] != 1 || gain.stride[0] < 1 || bias.stride[0] < 1 ||
        (bpos.rank == 1 ? bpos.stride[0] < 1 : (bpos.stride[1] != 1 || bpos.stride[0] < 3)) ||
        q.stride[1] != 1 || s.stride[1] != 1 || kg.stride[0] < 256 || ape.stride[0] < 128 ||
        q.stride[0] < 128 || s.stride[0] < 1)
        return RAD_E_SHAPE;

    const char* mode = gen_gets(a, "mode");
    const bool is_gptj = !mode || std::strcmp(mode, "gptj") == 0;
    const bool is_bmrope = mode && std::strcmp(mode, "bmrope") == 0;
    if (!is_gptj && !is_bmrope) return RAD_E_UNSUPPORTED;
    const int bm_multi = (is_bmrope && bpos.rank == 2) ? 1 : 0;
    int sec[3] = { 0, 0, 0 };
    if (bm_multi) {
        const char* sv = gen_gets(a, "sections");
        int ns = 0;
        while (sv && *sv) {
            char* end = nullptr;
            const long x = std::strtol(sv, &end, 10);
            if (end == sv) break;
            if (x <= 0 || ns >= 3) return RAD_E_SHAPE;
            sec[ns++] = (int)x;
            sv = end;
        }
        if (ns != 3 || sec[0] + sec[1] + sec[2] != 32) return RAD_E_SHAPE;
    }

    const float eps = (float)gen_getf(a, "eps", 1e-6);
    const float theta = (float)gen_getf(a, "theta", 20000000.0);
    const float scale_raw = (float)gen_getf(a, "scale", 1.0);
    const float rscale = (scale_raw != 0.0f) ? scale_raw : 1.0f;

    return GEN_EMIT(
        stream, csa_pool_kernel, dim3((q.shape[0] + 3) / 4), dim3(128), 0,
        (const uint16_t*)kg.data, (const float*)ape.data, (const float*)gain.data,
        (const float*)bias.data, (const int*)bpos.data, (uint8_t*)q.data, (float*)s.data,
        page ? (const int*)page->data : nullptr, cache ? (uint8_t*)cache->data : nullptr,
        kg.stride[0], ape.stride[0], gain.stride[0], bias.stride[0], bpos.stride[0],
        q.stride[0], s.stride[0], page ? page->stride[0] : 0, cache ? cache->stride[0] : 0,
        (int)q.shape[0], cache ? (int)cache->shape[0] : 0, eps, theta, rscale, bm_multi,
        sec[1] + sec[2]);
}
}  // namespace
extern "C" int gen_rad_csa_pool(const RadArgs* a, RadStream stream) {
    return csa_pool_body(a, stream);
}
