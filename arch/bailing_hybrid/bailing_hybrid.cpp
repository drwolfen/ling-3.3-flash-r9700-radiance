/* bailing_hybrid -- Ling-3.0-flash, Ling-3.0-tiny and their fine-tunes (`model_type:
 * bailing_hybrid`, BailingMoeV3ForCausalLM), from the bf16 checkpoint, the routed experts as a
 * recipe stores them (data/recipes/ling3-w4a8-rtn.recipe, ling3-w4a8-gptq.recipe), an IQ8R trunk
 * with rotated int8 experts (data/recipes/ling-3.0-tiny-iq8r.recipe; below), and the tiny
 * family's GGUF releases (arch/bailing_hybrid_gguf and kin: IQ4_NL, Q8_0, Q4_K_M, Q5_K_M, Q6_K,
 * the iq4 release's codes through data/recipes/ling-3.0-tiny-iq4.recipe).
 *
 * ============================== WHAT IT SERVES ==============================
 *
 *   layers        flash: 42 in groups of six -- five Kimi delta attention (KDA) layers, then one
 *                 dense latent attention (MLA) layer, so layers 5, 11, ..., 41 are MLA.
 *                 tiny: 24 in groups of four, MLA at 3, 7, ..., 23.
 *   KDA           flash: 32 heads of 128; tiny: 16. Separate q/k/v projections each with its own
 *                 causal convolution, a full-rank per-channel forget gate (`f_proj`) and output
 *                 gate (`g_proj`), lower bound -5
 *   MLA           a 512-wide latent and a 64-wide rotary part (interleaved pairs), heads of
 *                 128 + 64, values of 128, a sigmoid gate per head. flash has no query LoRA;
 *                 tiny projects through one: q_a and its norm feed q_b, whose rows serve the
 *                 two query parts.
 *   feed-forward  flash: layers 0-1 dense (6144); from layer 2, 512 experts of 768 at top-8.
 *                 tiny: layer 0 dense (4608); from layer 1, 128 experts of 512 at top-8. Both
 *                 under group-limited sigmoid routing (8 groups, 4 kept, a correction bias,
 *                 x2.5), an ungated shared expert, and a SwiGLU clipped after the SiLU in the
 *                 last layers (`expert_swiglu_limit_list`, `share_expert_swiglu_limit_list`, as
 *                 vLLM and SGLang serve it; HF's reference ignores it)
 *
 * The KDA core is GLM-5.3's (KdaState), the router GLM-5.3's with groups (GlmRouter), the
 * feed-forward MoeQ. The KDA and MLA blocks around them are in this file.
 *
 * ============================== THE TRUNK'S FORM ==============================
 *
 * Read from layer 0's fused q|k|v before any activation buffer is declared. Two forms:
 *
 *   - a rotated int8 trunk (data/recipes/ling-3.0-tiny-iq8r.recipe: IQ8R, int8 codes rotated by
 *     a 128-wide Hadamard under a u8 scale a (row, 256 of K) and a bf16 one a row): the block
 *     norms write rmsnorm_had_quant_i8g's codes at the trunk's group, read by every KDA
 *     projection, the shared expert's gate/up and the routed gate/up; the KDA core's gated norm
 *     and the MLA's expanded values are quantised by had_quant_act_i8g for their out projections;
 *     the dense and shared gated products write gated_had_quant_i8g's codes (the shared one at
 *     the group its own down weight is stored at), and the routed arm is int8 at one scale a 128
 *     (MoeQ::a8), so the rotated int8 experts read those codes at i8a8h. Where no loaded
 *     library serves the rotating norm, each linear quantises the norm's bf16 output itself and
 *     the routed experts read a rotated copy written once a layer. The linears the recipe keeps
 *     bf16 (the KDA beta, the MLA's low-rank q and kv and its head gate) read the norm's bf16
 *     output in either case. A clamped SwiGLU (flash's last layers) writes the bf16 product,
 *     which had_quant_act_i8g quantises: one launch more than the unclamped gated product.
 *   - any other (bf16, the four-bit experts of ling3-w4a8-rtn and ling-3.0-tiny-iq4, the GGUF
 *     releases): the norms write E4M3 codes, each linear reads the bf16 plane or quantises it
 *     itself, and four-bit experts read the E4M3 pair (rotated ones a rotated copy of it).
 *
 * ============================== THE LATENT ATTENTION ==============================
 *
 * The MLA attends in the latent. The query projection is served as two, its heads' rotary rows and
 * their nope rows (row maps over q_proj), so each is a plain [T, heads * width] plane: `rope` turns
 * the first, and the second is absorbed into the latent through kv_b's key rows (mla_project).
 * `mla_attn_paged` scores against a cache row of [normed latent 512 | rotated key 64] and returns
 * the latent, gated per head; kv_b's value rows expand it. The cache row is stored as one KV head
 * of 288, the latent's first 288 values in the K slot and the rest in the V slot.
 *
 * ============================== THE DRAFTER ==============================
 *
 * The MTP layer (checkpoint layer 42: an MLA layer with the full routed feed-forward) is a serial
 * drafter around GlmMtp, declared when the deployment speculates.
 *
 * docs/ARCHITECTURES.md describes the model and its traps. */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <arch/rad_arch.h>
#include <arch/rad_block_glm_kda.h>
#include <arch/rad_block_glm_mtp.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_moe_q.h>

namespace bailing_hybrid {

using namespace rad::arch;

/* The released geometry this graph is written for; a checkpoint that differs is refused by name. */
struct Shape {
    int64_t n_embd = 0, n_layer = 0, heads = 0, head_dim = 0, nope = 0, rope = 0, v_dim = 0,
            latent = 0, experts = 0, top_k = 0, groups = 0, topk_groups = 0, ff_exp = 0,
            ff_shared = 0, ff_dense = 0, dense_layers = 0, group_size = 0, conv = 0, q_lora = 0;
    double lower = -5, route_scale = 1;
    bool gguf = false;   /* the checkpoint spells its tensors blk. and ssm. names (the release GGUF) */
    std::vector<uint8_t> layer_is_mla; /* non-empty when config layer_group_size is a per-layer array */
    bool has_csa = false;
    int64_t idx_heads = 0, idx_dim = 0, idx_topk = 0, idx_ratio = 0;
    bool idx_weighted_pool = true, idx_rope_interleave = true;
    double idx_norm_eps = 1e-6;
    std::vector<double> lim_exp, lim_shared;
};

/* A projection's checkpoint name: config.json's spelling under the layer prefix `pre`
 * (`model.layers.%d.attention`) for the safetensors, the blk./ssm. spelling with the layer as %d
 * for the release GGUF. */
static const char* ck_name(Names& nm, const Shape& sh, int l, const char* pre, const char* hf,
                           const char* gg) {
    return sh.gguf ? nm.ckpt(gg, l) : nm.ckpt(hf, pre);
}

/* Row-chunk limits for unchunked 32K activations (mirrors arch/mistrallarge5).
 * 0 disables chunking (full max_tok). Monotonic across plan_level() probes. */
static int64_t env_pass_rows(const char* name, int64_t dflt) {
    if (const char* ev = std::getenv(name)) {
        char* endp = nullptr;
        const long long v = std::strtoll(ev, &endp, 10);
        if (endp != ev && v >= 0) return (int64_t)v;
    }
    return dflt;
}
static int64_t dense_pass_rows(const Geom& g, int64_t kScratch) {
    const int64_t cap = env_pass_rows("RADIANCE_LING_DENSE_PASS_ROWS", kScratch);
    return (cap > 0 && g.max_tok > cap) ? cap : g.max_tok;
}
static int64_t shexp_pass_rows(const Geom& g, int64_t kScratch) {
    const int64_t cap = env_pass_rows("RADIANCE_LING_SHEXP_PASS_ROWS", kScratch);
    return (cap > 0 && g.max_tok > cap) ? cap : g.max_tok;
}
static bool mla_chunk_on() {
    const char* ev = std::getenv("RADIANCE_LING_MLA_CHUNK");
    return !ev || !*ev || std::strcmp(ev, "0") != 0;
}

/* Host-built per-step plan for multi-pass tiled prefill (T > 8192). Every GPU-read cu/ql/ctx/used
 * tuple lives in one transient device buffer uploaded once per step from a pinned host ring. */
struct TilePlan {
    static constexpr int kMaxEntries = 32;
    static constexpr int kMaxCsaCu = 16;
    struct CsaCu {
        int64_t n = 0;
        int32_t off = -1;
    };
    struct KdaEntry {
        int64_t r0 = 0, n = 0, seq = 0;
        int32_t off = 0;      /* dev+off: {0, n}, dev+off+2: {init} */
        bool snap_ckpt = false;
    };
    struct MlaEntry {
        int64_t r0 = 0, sub = 0, hist = 0, seq = 0;
        int32_t off = 0;      /* dev+off: {0, sub}, dev+off+1: {sub}, dev+off+2: {hist}, dev+off+3: {used} */
    };
    int32_t* dev = nullptr;
    int32_t* mrope_dev = nullptr;
    CsaCu csa_cu[kMaxCsaCu]{};
    int n_csa_cu = 0;
    int n_kda = 0, n_mla = 0;
    KdaEntry kda[kMaxEntries]{};
    MlaEntry mla[kMaxEntries]{};
};

static const int32_t* find_csa_cu(const TilePlan* tp, int64_t n) {
    if (!tp || !tp->dev) return nullptr;
    for (int i = 0; i < tp->n_csa_cu; ++i)
        if (tp->csa_cu[i].n == n) return tp->dev + tp->csa_cu[i].off;
    return nullptr;
}

/* Slices Rotary positions for a tiled MLA pass [r0, r0+sub). When M-RoPE carries mixed [3, T]
 * components, packs the 3 strips into the step's scratch buffer [3, kScratchRows]. */
static RadOperand mla_tile_pos(RadCtx* c, const Geom& g, const RadBatch* batch,
                               int64_t T, int64_t r0, int64_t sub, const TilePlan* tp) {
    if (g.rope_mc && batch->rope_pos && batch->rope_mixed) {
        if (!tp || !tp->mrope_dev) {
            rad_step_fail(c, "bailing_hybrid MLA tiled prefill missing mrope_i32 buffer");
            return RAD_NONE;
        }
        for (int64_t k = 0; k < 3; ++k) {
            if (rad_memcpy_async(tp->mrope_dev + k * sub, batch->rope_pos + k * T + r0,
                                 sub * (int64_t)sizeof(int32_t), rad_stream(c)) != RAD_OK) {
                rad_step_fail(c, "bailing_hybrid MLA tiled prefill mrope slice copy failed");
                return RAD_NONE;
            }
        }
        return praw2(tp->mrope_dev, RAD_I32, 3, sub);
    }
    return praw(batch->positions + r0, RAD_I32, sub);
}

/* A KDA layer: the q/k/v, beta, forget and output-gate projections into KdaState, then o_proj and
 * its all-reduce. */
struct LingKda {
    struct Wire {
        ActQ input{};
        rad_buf out = 0;
        ActQ core_out{};
        KdaState::Wire core{};
    };
    Geom g{};
    Wire w{};
    KdaState core{};
    LinearQ qkv{}, beta{}, forget{}, gate{}, output{};
    QuantAct out_quant{};
    rad_op op_qfg = 0, op_ar = 0, op_pf = 0;
    rad_weight pf_w = 0;

    /* Maps layer l's fused q|k|v and reads its stored form (LinearQ::probe); declare() then does
     * not map it again. The model learns from it whether the trunk is rotated int8 before it
     * declares any activation buffer. */
    int probe_qkv(RadBuilder* b, Names& nm, const Geom& geom, const Shape& sh, int l,
                  const char* pre) {
        return qkv.probe(b, nm, geom, nm.f("blk.%d.attn_qkv", l),
                         { ck_name(nm, sh, l, pre, "%s.q_proj.weight", "blk.%d.attn_q.weight"),
                           ck_name(nm, sh, l, pre, "%s.k_proj.weight", "blk.%d.attn_k.weight"),
                           ck_name(nm, sh, l, pre, "%s.v_proj.weight", "blk.%d.attn_v.weight") });
    }

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& sh, int l,
                const Wire& wire, const char* pre, rad_kvgroup state, rad_kvgroup history,
                uint32_t state_dtype = RAD_F32) {
        g = geom;
        w = wire;
        const int64_t heads = sh.heads / g.world, width = heads * sh.head_dim;
        const auto grp = grp_layer(l);
        /* One name a projection, the checkpoint's spelling (ck_name). */
        auto ck = [&](const char* hf, const char* gg) -> const char* {
            return ck_name(nm, sh, l, pre, hf, gg);
        };
        RAD_ARCH_TRY(qkv.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), 3 * width, g.n_embd,
                                 RAD_SHARD_ROW, grp,
                                 { ck("%s.q_proj.weight", "blk.%d.attn_q.weight"),
                                   ck("%s.k_proj.weight", "blk.%d.attn_k.weight"),
                                   ck("%s.v_proj.weight", "blk.%d.attn_v.weight") },
                                 w.input, w.core.qkv, 0, { width, width, width }));
        RAD_ARCH_TRY(beta.declare(b, nm, g, nm.f("blk.%d.attn_beta", l), heads, g.n_embd,
                                  RAD_SHARD_ROW, grp, { ck("%s.b_proj.weight", "blk.%d.ssm_beta.weight") },
                                  w.input, w.core.beta));
        RAD_ARCH_TRY(forget.declare(b, nm, g, nm.f("blk.%d.attn_forget", l), width, g.n_embd,
                                    RAD_SHARD_ROW, grp, { ck("%s.f_proj.weight", "blk.%d.ssm_f_a.weight") },
                                    w.input, w.core.a));
        RAD_ARCH_TRY(gate.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), width, g.n_embd,
                                  RAD_SHARD_ROW, grp, { ck("%s.g_proj.weight", "blk.%d.ssm_g_a.weight") },
                                  w.input, w.core.gate));
        {
            const char* m_env = std::getenv("RADIANCE_LING_MULTI");
            const bool multi_on = !m_env || std::strcmp(m_env, "0") != 0;
            if (multi_on && w.input.q8_fed && w.input.q8_rot && w.input.q8 && w.input.s8 &&
                qkv.i8 && qkv.i8_rot && !qkv.iqr && !qkv.op_q &&
                forget.i8 && forget.i8_rot && !forget.iqr && !forget.op_q &&
                gate.i8 && gate.i8_rot && !gate.iqr && !gate.op_q &&
                rad_op_declared(b, "gemm_nt_q_multi") != 0) {
                const int64_t Tm = std::min<int64_t>(g.max_tok, 16);
                const RadParam ps[] = {
                    RAD_RANGE("M", 1, Tm), RAD_INT("K", g.n_embd), RAD_INT("group", w.input.g8),
                    RAD_STR("dtype", "i8a8h"),
                    RAD_INT("N0", 3 * width), RAD_INT("N1", width), RAD_INT("N2", width),
                    RAD_INT("src0", 0), RAD_INT("src1", 0), RAD_INT("src2", 0),
                };
                const rad_weight ws[] = { qkv.w, qkv.ws, forget.w, forget.ws, gate.w, gate.ws };
                const rad_op h = rad_decl_op(b, "gemm_nt_q_multi", ps,
                                             (int)(sizeof ps / sizeof ps[0]), ws, 6);
                if (h && rad_op_resolved(b, h)) {
                    const rad_buf rd[2] = { w.input.q8, w.input.s8 };
                    const rad_buf wr[3] = { w.core.qkv, w.core.a, w.core.gate };
                    rad_op_reads(b, h, rd, 2);
                    rad_op_writes(b, h, wr, 3);
                    op_qfg = h;
                }
            }
        }
        KdaState::Config kc;
        kc.heads = heads;
        kc.dim = sh.head_dim;
        kc.width = sh.conv;
        kc.lower = sh.lower;
        kc.state_dtype = state_dtype;
        KdaState::Src ks{ ck("%s.q_conv1d.weight", "blk.%d.ssm_conv1d_q.weight"),
                          ck("%s.k_conv1d.weight", "blk.%d.ssm_conv1d_k.weight"),
                          ck("%s.v_conv1d.weight", "blk.%d.ssm_conv1d_v.weight"),
                          ck("%s.A_log", "blk.%d.ssm_a_raw"),
                          ck("%s.dt_bias", "blk.%d.ssm_dt.bias"),
                          ck("%s.o_norm.weight", "blk.%d.ssm_norm.weight") };
        const char* on = nm.f("blk.%d.attn_output", l);
        RAD_ARCH_TRY(output.probe(b, nm, g, on, { ck("%s.o_proj.weight", "blk.%d.attn_output.weight") }));
        KdaState::Wire cw = w.core;
        if (w.core_out.q8_fed && output.probed_i8 && w.core_out.q8 && w.core_out.s8 &&
            (w.core_out.g8 == 128 || w.core_out.g8 == 256)) {
            cw.q8 = w.core_out.q8;
            cw.s8 = w.core_out.s8;
            cw.g8 = w.core_out.g8;
        }
        RAD_ARCH_TRY(core.declare(b, nm, g, l, state, history, kc, cw, ks));
        /* The out projection's input codes: on a rotated int8 trunk (ActQ::q8_fed) an int8 out
         * projection reads had_quant_act_i8g's, written here (unless fused into core.op_norm_q);
         * otherwise a quantiser runs only for a weight that does not read the bf16 plane. */
        if (!core.op_norm_q && (w.core_out.q8_fed ? output.probed_i8 : !output.reads_x))
            RAD_ARCH_TRY(out_quant.declare(b, g, w.core_out, width));
        RAD_ARCH_TRY(output.declare(b, nm, g, on, g.n_embd, width, RAD_SHARD_COL, grp,
                                    { ck("%s.o_proj.weight", "blk.%d.attn_output.weight") }, w.core_out, w.out));
        op_ar = GlmTp::reduce(b, g, w.out);
        return g.world > 1 && !op_ar ? RAD_E_INVAL : RAD_OK;
    }
    void step(RadCtx* c, const RadBatch* batch, bool skip_ar = false,
              const TilePlan* tp = nullptr) const {
        const int64_t T = batch->n_tok;
        constexpr int64_t kSubTok = 8192;
        if (T <= kSubTok) {
            if (op_qfg && T <= 16) {
                RAD_ISSUE_N(c, op_qfg, T,
                            brows(w.input.q8, T), brows(w.input.s8, T),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(qkv.w), RAD_W(qkv.ws),
                            RAD_W(forget.w), RAD_W(forget.ws),
                            RAD_W(gate.w), RAD_W(gate.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brows(w.core.qkv, T), brows(w.core.a, T), brows(w.core.gate, T),
                            RAD_NONE, RAD_NONE);
                beta.step(c, w.input, w.core.beta, T);
            } else {
                qkv.step(c, w.input, w.core.qkv, T);
                beta.step(c, w.input, w.core.beta, T);
                forget.step(c, w.input, w.core.a, T);
                gate.step(c, w.input, w.core.gate, T);
            }
            core.step(c, batch);
            if (!core.op_norm_q) out_quant.step(c, T);
            output.step(c, w.core_out, w.out, T);
            if (op_pf && batch->phase == RAD_PHASE_DECODE) prefetch_beside(c, op_pf, pf_w, T);
            if (op_ar && !skip_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
            return;
        }
        if (!tp || !tp->dev) {
            rad_step_fail(c, "bailing_hybrid KDA tiled prefill missing TilePlan device tuples");
            return;
        }
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        auto run_slice = [&](int64_t r0, int64_t n, int64_t seq0, int64_t seqs,
                             const int32_t* cu_ptr, const int32_t* init_ptr, bool verify) {
            qkv.step(c, w.input, w.core.qkv, T, r0, n, 0);
            beta.step(c, w.input, w.core.beta, T, r0, n, 0);
            forget.step(c, w.input, w.core.a, T, r0, n, 0);
            gate.step(c, w.input, w.core.gate, T, r0, n, 0);
            core.step_range(c, batch, n, seq0, cu_ptr, init_ptr, verify, seqs,
                            verify ? batch->num_accepted : nullptr);
            if (!core.op_norm_q) out_quant.step(c, n, 0, n);
            output.step(c, w.core_out, w.out, T, 0, n, r0);
        };
        if (D > 0 && DT > 0) {
            if (DT > kSubTok) {
                rad_step_fail(c, "bailing_hybrid KDA verify slice exceeds tiled buffer limit");
                return;
            }
            run_slice(0, DT, 0, D, batch->cu_seqlens, batch->ctx_lens, true);
        }
        for (int i = 0; i < tp->n_kda; ++i) {
            const TilePlan::KdaEntry& e = tp->kda[i];
            const int32_t* cu_dev = tp->dev + e.off;
            const int32_t* init_dev = tp->dev + e.off + 2;
            run_slice(e.r0, e.n, e.seq, 1, cu_dev, init_dev, false);
            if (e.snap_ckpt) {
                rad_ckpt_snap(c, core.state, core.layer);
                rad_ckpt_snap(c, core.history, core.layer);
            }
        }
        if (op_ar && !skip_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }
};

/* A dense MLA layer, attending in the latent (the file's head comment). The latent cache is
 * replicated: every rank projects and stores the whole row, and splits the heads. */
struct CsaWire {
    rad_buf query = 0;       /* [idx_tok, 32 * 128] bf16 */
    rad_buf q_codes = 0;     /* [idx_tok * 32, 128] fp8_e4m3 */
    rad_buf q_scales = 0;    /* [idx_tok * 32, 1] f32 */
    rad_buf gate = 0;        /* [idx_tok, 32] f32 */
    rad_buf kg = 0;          /* [sub_tok, 256] bf16 */
    rad_buf stage = 0;       /* [idx_work * ratio, 256] bf16 */
    rad_buf page = 0;        /* [idx_work] i32 */
    rad_buf bpos1 = 0;       /* [idx_work] i32 */
    rad_buf bpos3 = 0;       /* [idx_work, 3] i32 (when media / bmrope) */
    rad_buf nc = 0;          /* [max_seqs] i32 */
    rad_buf pooled = 0;      /* [idx_work, 128] fp8_e4m3 */
    rad_buf pool_scale = 0;  /* [idx_work, 1] f32 */
    rad_buf score = 0;       /* [idx_tok, idx_blocks] f32 */
    rad_buf sel = 0;         /* [idx_tok, idx_topk_blk + 1] i32 */
    rad_buf nsel = 0;        /* [idx_tok] i32 */
    rad_buf seqused = 0;     /* [idx_tok] i32 */
    rad_buf slots = 0;       /* [idx_tok, (idx_topk_blk + 1) * ratio] i32 */
    rad_buf slot_len = 0;    /* [idx_tok] i32 */
    int64_t idx_tok = 0, idx_blocks = 0, idx_work = 0, idx_topk_blk = 0, idx_max_slots = 0;
};

struct LingMla {
    struct Wire {
        ActQ input{};
        ActQ qa{};          /* [T, q_lora], the tiny query LoRA's normed latent (the trunk's,
                                   projected through q_a, for the parts' GEMMs) */
        rad_buf q_rope = 0;   /* [T, heads * rope] */
        rad_buf q_nope = 0;   /* [T, heads * nope] */
        rad_buf row = 0;      /* [T, latent + rope], the cache row */
        rad_buf q_lat = 0;    /* [T, heads, latent] */
        rad_buf gate = 0;     /* [T, heads] */
        rad_buf attn = 0;     /* [T, heads, latent] */
        /* Decompressed prefill buffers: padded query, fixed scratch page (expand output, read as
         * a paged cache over its own identity page table), f32 O/m/l running table + one block
         * partial, per-slot block extent, and the [T, heads, 256] combine output sliced to 128. */
        rad_buf q_padded = 0;   /* [T, heads, 256] */
        rad_buf scratch = 0;    /* [slots * rows/block, heads, block, 512] bf16, page first */
        rad_buf mla_pages = 0;  /* [slots, slots * rows/block] i32, the scratch's table */
        rad_buf mla_run = 0;    /* [T, heads, 258] f32, the O/m/l running table */
        rad_buf mla_blk = 0;    /* [T, heads, 258] f32, one block partial */
        rad_buf mla_extent = 0; /* [slots] i32, the per-slot block extent */
        rad_buf mla_out = 0;    /* [T, heads, 256] bf16, combine output before gate+slice */
        ActQ value{};       /* [T, heads * v] */
        rad_buf out = 0;
    };
    Geom g{};
    Shape s{};
    Wire w{};
    int layer = 0;
    int64_t heads = 0, qw = 0, cw = 0;
    rad_kvgroup kv = 0;
    LinearQ q_a_proj{}, q_rope_proj{}, q_nope_proj{}, kv_a{}, g_proj{}, output{};
    QuantAct value_quant{}, qa_quant{};
    NormQuantPair qa_norm{};
    rad_weight kv_gain = 0, qa_gain = 0, kv_b = 0;
    rad_op op_qa_norm = 0, op_qb = 0, op_kv_norm = 0, op_q_rope = 0, op_k_rope = 0, op_store = 0,
           op_absorb = 0, op_attn = 0, op_expand = 0, op_ar = 0, op_pf = 0;
    rad_weight pf_w = 0;
    /* Decompressed prefill ops (M >= 64 path); absorbed path keeps M < 64 and backends without
     * the decompressed ops. Partial row is declared twice: causal chunk (1) and non-causal
     * history blocks (0). */
    bool prefill_decomp = false;
    bool chunk = false;
    rad_op op_q_pack = 0, op_expand_rows = 0, op_attn_partial_causal = 0,
           op_attn_partial_noncausal = 0, op_expand_paged = 0, op_partial_merge = 0,
           op_combine = 0, op_gate_slice = 0;
    /* Ling-3.3 CSA sparse indexer (active when shape.has_csa). */
    bool has_csa = false;
    CsaWire cw_idx{};
    rad_kvgroup dsa_index = 0, dsa_tail = 0;
    LinearQ idx_wq_b{}, idx_wk_gate{};
    rad_weight idx_ape = 0, idx_norm_w = 0, idx_norm_b = 0, idx_head_w = 0;
    rad_op op_idx_q_rope = 0, op_idx_qq = 0, op_idx_work = 0, op_idx_work_mc = 0,
           op_idx_pool = 0, op_idx_pool_mc = 0, op_idx_tail = 0, op_idx_head = 0,
           op_idx_score = 0, op_idx_select = 0, op_idx_slots = 0,
           op_attn_sparse = 0, op_sparse_gate = 0;
    int64_t block = 0;
    int64_t slots = 0;  /* prefill sequence slots, g.max_seqs when prefill_decomp is enabled */

    static constexpr int64_t kBlock = 16;
    /* Fixed scratch page row count and prefill sequence cap; shared by declare and step. */
    static constexpr int64_t kScratchRows = 8192;
    static constexpr int64_t kCsaTileRows = 512;
    static constexpr int64_t kMaxPrefillSeq = 4;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, const Shape& shape, int l,
                const Wire& wire, const char* pre, rad_kvgroup group, int64_t decomp_max_tok = 0,
                const CsaWire* csa_wire = nullptr, rad_kvgroup dsa_tail_grp = 0,
                rad_kvgroup* dsa_index_grp = nullptr) {
        g = geom;
        s = shape;
        w = wire;
        layer = l;
        kv = group;
        chunk = mla_chunk_on();
        heads = s.heads / g.world;
        qw = s.rope + s.nope;
        cw = s.latent + s.rope;
        const auto grp = grp_layer(l);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));
        /* One row map a part, a piece a head: [h * (nope + rope) + off, + width). Successive ROWS
         * maps for one name extend it in call order (rad_builder.h), eight pieces a map. */
        /* flash projects the query from the trunk; tiny runs it through a LoRA first (q_a, its
         * norm, then q_b), and the parts' rows come off q_b against the normed latent. */
        const int64_t qk = s.q_lora ? s.q_lora : g.n_embd;
        const ActQ& qin = s.q_lora ? w.qa : w.input;
        auto ck = [&](const char* hf, const char* gg) -> const char* {
            /* The safetensors names are the layer prefix plus the projection (`pre`, `model.layers.%d`);
             * the release GGUF spells them blk./ssm. with the layer as %d. */
            return s.gguf ? nm.ckpt(gg, l) : nm.ckpt(hf, pre);
        };
        const char* qsrc = s.q_lora ? ck("%s.q_b_proj.weight", "blk.%d.attn_q_b.weight")
                                    : ck("%s.q_proj.weight", "blk.%d.attn_q.weight");
        auto part = [&](const char* name, int64_t off, int64_t width) -> int {
            for (int64_t h0 = 0; h0 < s.heads; h0 += 8) {
                RadNameMap m = map_base(name, RAD_MAP_ROWS);
                for (int64_t h = h0; h < std::min(h0 + 8, s.heads); ++h) {
                    m.src[m.n_src] = qsrc;
                    m.src_index[m.n_src] = (int)(h * qw + off);
                    m.src_rows[m.n_src] = width;
                    ++m.n_src;
                }
                RAD_ARCH_TRY(rad_decl_name_map(b, &m));
            }
            return RAD_OK;
        };
        if (s.gguf) {
            /* The reader split the quantised q_b into plain blocks a row map cannot see. */
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_rope.weight", l),
                                  nm.ckpt("blk.%d.attn_q_b_rope.weight", l)));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_nope.weight", l),
                                  nm.ckpt("blk.%d.attn_q_b_nope.weight", l)));
        } else {
            RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_rope.weight", l), s.nope, s.rope));
            RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_nope.weight", l), 0, s.nope));
        }
        if (s.q_lora) {
            RAD_ARCH_TRY(q_a_proj.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), s.q_lora, g.n_embd,
                                          RAD_SHARD_NONE, grp,
                                          { ck("%s.q_a_proj.weight", "blk.%d.attn_q_a.weight") }, w.input, w.qa.x));
            const char* an = nm.f("blk.%d.attn_q_a_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, an, ck("%s.q_a_layernorm.weight", "blk.%d.attn_q_a_norm.weight")));
            qa_gain = decl_w(b, an, RAD_F32, { s.q_lora }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!qa_gain) return RAD_E_INVAL;
            /* When q_b (rope/nope) is stored rotated int8 at the trunk's group, fuse q_a_norm
             * with the Hadamard+int8 quantiser once instead of letting q_rope and q_nope each
             * quantise mla_q_a separately. */
            RadEncoding qenc{};
            const bool qb_w8h =
                w.qa.q8 && w.qa.s8 &&
                weight_enc(b, nm.f("blk.%d.attn_q_nope.weight", l), &qenc) &&
                linear_is_w8h(qenc) && linear_w8h_group(qenc) == w.qa.g8 &&
                (s.q_lora % w.qa.g8 == 0) &&
                rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
            if (qb_w8h) {
                w.qa.q8_fed = w.qa.q8_rot = true;
                RAD_ARCH_TRY(qa_norm.declare(b, g, qa_gain, w.qa.x, w.qa, s.q_lora));
            } else {
                op_qa_norm = rw(b,
                                RAD_OP(b, "rmsnorm",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.q_lora),
                                                  RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(qa_gain)),
                                { w.qa.x }, { w.qa.x });
                if (!op_qa_norm) return RAD_E_INVAL;
            }
        }
        q_rope_proj.mapped = q_nope_proj.mapped = true;
        RAD_ARCH_TRY(q_rope_proj.declare(b, nm, g, nm.f("blk.%d.attn_q_rope", l), heads * s.rope,
                                         qk, RAD_SHARD_ROW, grp, { qsrc }, qin, w.q_rope));
        RAD_ARCH_TRY(q_nope_proj.declare(b, nm, g, nm.f("blk.%d.attn_q_nope", l), heads * s.nope,
                                         qk, RAD_SHARD_ROW, grp, { qsrc }, qin, w.q_nope));
        {
            const char* m_env = std::getenv("RADIANCE_LING_MULTI");
            const bool multi_on = !m_env || std::strcmp(m_env, "0") != 0;
            if (multi_on && qin.q8_fed && qin.q8_rot && qin.q8 && qin.s8 &&
                q_rope_proj.i8 && q_rope_proj.i8_rot && !q_rope_proj.iqr && !q_rope_proj.op_q &&
                q_nope_proj.i8 && q_nope_proj.i8_rot && !q_nope_proj.iqr && !q_nope_proj.op_q &&
                rad_op_declared(b, "gemm_nt_q_multi") != 0) {
                const int64_t Tm = std::min<int64_t>(g.max_tok, 16);
                const RadParam ps[] = {
                    RAD_RANGE("M", 1, Tm), RAD_INT("K", qk), RAD_INT("group", qin.g8),
                    RAD_STR("dtype", "i8a8h"),
                    RAD_INT("N0", heads * s.rope), RAD_INT("N1", heads * s.nope),
                    RAD_INT("src0", 0), RAD_INT("src1", 0),
                };
                const rad_weight ws[] = { q_rope_proj.w, q_rope_proj.ws,
                                          q_nope_proj.w, q_nope_proj.ws };
                const rad_op h = rad_decl_op(b, "gemm_nt_q_multi", ps,
                                             (int)(sizeof ps / sizeof ps[0]), ws, 4);
                if (h && rad_op_resolved(b, h)) {
                    const rad_buf rd[2] = { qin.q8, qin.s8 };
                    const rad_buf wr[2] = { w.q_rope, w.q_nope };
                    rad_op_reads(b, h, rd, 2);
                    rad_op_writes(b, h, wr, 2);
                    op_qb = h;
                }
            }
        }
        /* On a rotated int8 trunk the LoRA's latent carries an int8 pair that a part stored int8
         * quantises itself (LinearQ's own had_quant_act_i8g) and no E4M3 pair, so no quantiser
         * runs here. */
        if (s.q_lora && !q_nope_proj.reads_x && !w.qa.q8)
            RAD_ARCH_TRY(qa_quant.declare(b, g, w.qa, s.q_lora));
        RAD_ARCH_TRY(kv_a.declare(b, nm, g, nm.f("blk.%d.attn_kv_a", l), cw, g.n_embd,
                                  RAD_SHARD_NONE, grp,
                                  { ck("%s.kv_a_proj_with_mqa.weight", "blk.%d.attn_kv_a_mqa.weight") },
                                  w.input, w.row));
        const char* kn = nm.f("blk.%d.attn_kv_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kn, ck("%s.kv_a_layernorm.weight", "blk.%d.attn_kv_a_norm.weight")));
        kv_gain = decl_w(b, kn, RAD_F32, { s.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!kv_gain) return RAD_E_INVAL;
        op_kv_norm = rw(b,
                        RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", s.latent),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(kv_gain)),
                        { w.row }, { w.row });
        op_q_rope = rw(b, decl_rope(b, g, g.max_tok, s.rope, heads, 0, s.rope, "gptj"), { w.q_rope },
                       { w.q_rope });
        op_k_rope = rw(b, decl_rope(b, g, g.max_tok, s.rope, 1, 0, s.rope, "gptj"), { w.row },
                       { w.row });
        /* The first op after the group to carry a block size claims it (rad_builder.cpp,
         * find_kv_consumer). */
        const bool typed_kv = std::strcmp(g.kv_dtype, "bf16") != 0;
        op_store = rw(b,
                      RAD_OP(b, "kv_store",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cw / 2),
                                        RAD_INT("n_head_kv", 1), RAD_INT("block_size", kBlock),
                                        RAD_STR("kv_dtype", g.kv_dtype)),
                             RAD_NOWEIGHTS),
                      { w.row }, {});
        const char* bn = nm.f("blk.%d.attn_kv_b.weight", l);
        /* The GGUF keeps k_b and v_b head-last; the reader fuses them into this name. */
        RAD_ARCH_TRY(map_copy(b, bn, ck("%s.kv_b_proj.weight", "blk.%d.attn_kv_b.weight")));
        kv_b = decl_w(b, bn, RAD_BF16, { heads * (s.nope + s.v_dim), s.latent }, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_ROW, grp);
        if (!op_kv_norm || !op_q_rope || !op_k_rope || !op_store || !kv_b) return RAD_E_INVAL;
        op_absorb = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("head_dim", s.nope), RAD_INT("latent_dim", s.latent),
                                         RAD_STR("mode", "absorb"), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(kv_b)),
                       { w.q_nope }, { w.q_lat });
        RAD_ARCH_TRY(g_proj.declare(b, nm, g, nm.f("blk.%d.attn_head_gate", l), heads, g.n_embd,
                                    RAD_SHARD_ROW, grp,
                                    { ck("%s.g_proj.weight", "blk.%d.attn_gate.weight") },
                                    w.input, w.gate));
        op_attn = rw(
            b,
            typed_kv ? RAD_OP(b, "mla_attn_paged",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("latent_dim", s.latent), RAD_INT("rope_dim", s.rope),
                                         RAD_INT("block_size", kBlock),
                                         RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                         RAD_STR("dtype", "bf16"),
                                         RAD_STR("kv_dtype", g.kv_dtype)),
                              RAD_NOWEIGHTS)
                     : RAD_OP(b, "mla_attn_paged",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("latent_dim", s.latent), RAD_INT("rope_dim", s.rope),
                                         RAD_INT("block_size", kBlock),
                                         RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
            { w.q_lat, w.q_rope, w.gate }, { w.attn });
        op_expand = rw(b,
                       RAD_OP(b, "mla_project",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", heads),
                                         RAD_INT("head_dim", s.v_dim), RAD_INT("latent_dim", s.latent),
                                         RAD_STR("mode", "expand"), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(kv_b)),
                       { w.attn }, { w.value.x });
        if (!op_absorb || !op_attn || !op_expand) return RAD_E_INVAL;
        block = rad_kv_block_size(b, kv);
        if (block != kBlock) {
            fprintf(stderr, "radiance: bailing_hybrid: the latent cache's block is %lld tokens and "
                            "its ops are declared at %lld\n", (long long)block, (long long)kBlock);
            return RAD_E_INVAL;
        }
        const int64_t sub_tok = std::min<int64_t>(g.max_tok, kScratchRows);
        /* Declare CSA indexer ops before prefill_decomp and output.declare so MLA buffers
         * (q_lat, attn, q_rope, value.x, q_idx_in.x) finish before prefill_decomp scratch is
         * allocated, reclaiming activation arena VRAM. */
        if (s.has_csa) {
            if (!csa_wire || !dsa_tail_grp || !dsa_index_grp) return RAD_E_INVAL;
            has_csa = true;
            cw_idx = *csa_wire;
            dsa_tail = dsa_tail_grp;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, dsa_tail));
            Geom bg = g;
            bg.w_bf16 = true;
            const int64_t qk_idx = s.q_lora ? s.q_lora : g.n_embd;
            ActQ q_idx_in{};
            q_idx_in.x = s.q_lora ? w.qa.x : w.input.x;
            ActQ x_bf16{};
            x_bf16.x = w.input.x;
            const char* ipre = nm.ckpt("%s.indexer", pre);
            RAD_ARCH_TRY(idx_wk_gate.declare(
                b, nm, bg, nm.f("blk.%d.index_key_gate", l), 2 * s.idx_dim, g.n_embd,
                RAD_SHARD_NONE, grp,
                { nm.ckpt("%s.wk.weight", ipre), nm.ckpt("%s.wk_gate.weight", ipre) },
                x_bf16, cw_idx.kg, 0, { s.idx_dim, s.idx_dim }));
            const char* an = nm.f("blk.%d.index_ape", l);
            const char* wn = nm.f("blk.%d.index_norm.weight", l);
            const char* bn_i = nm.f("blk.%d.index_norm.bias", l);
            const char* hn = nm.f("blk.%d.index_head.weight", l);
            RAD_ARCH_TRY(map_copy(b, an, nm.ckpt("%s.wk_gate_ape", ipre)));
            RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt("%s.k_norm.weight", ipre)));
            RAD_ARCH_TRY(map_copy(b, bn_i, nm.ckpt("%s.k_norm.bias", ipre)));
            RAD_ARCH_TRY(map_copy(b, hn, nm.ckpt("%s.weights_proj.weight", ipre)));
            idx_ape = decl_w(b, an, RAD_F32, { s.idx_ratio, s.idx_dim },
                             RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            idx_norm_w = decl_w(b, wn, RAD_F32, { s.idx_dim },
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            idx_norm_b = decl_w(b, bn_i, RAD_F32, { s.idx_dim },
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            idx_head_w = decl_w(b, hn, RAD_F32, { s.idx_heads, g.n_embd },
                                RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            if (!idx_ape || !idx_norm_w || !idx_norm_b || !idx_head_w) return RAD_E_INVAL;
            const int64_t idx_tok = cw_idx.idx_tok;
            const int64_t idx_work = cw_idx.idx_work;
            const int64_t ring = s.idx_ratio + g.max_spec;
            op_idx_work = rw(
                b,
                RAD_OP(b, "qsa_work",
                       RAD_PARAMS(RAD_RANGE("M", 1, sub_tok), RAD_INT("n", 2 * s.idx_dim),
                                  RAD_INT("ratio", s.idx_ratio), RAD_INT("ring", ring),
                                  RAD_INT("seqs", g.max_seqs), RAD_INT("work", idx_work),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                { cw_idx.kg }, { cw_idx.stage, cw_idx.page, cw_idx.bpos1, cw_idx.nc });
            if (cw_idx.bpos3 && g.rope_mc && g.rope_sections[0])
                op_idx_work_mc = rw(
                    b,
                    RAD_OP(b, "qsa_work",
                           RAD_PARAMS(RAD_RANGE("M", 1, sub_tok), RAD_INT("n", 2 * s.idx_dim),
                                      RAD_INT("ratio", s.idx_ratio), RAD_INT("ring", ring),
                                      RAD_INT("seqs", g.max_seqs), RAD_INT("work", idx_work),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                    { cw_idx.kg }, { cw_idx.stage, cw_idx.page, cw_idx.bpos3, cw_idx.nc });
            /* Declare kv_dsa_index immediately before its first cache consumer (csa_pool). */
            if (!*dsa_index_grp) {
                RadKVGroupDecl d{};
                d.kind = RAD_KV_FULL;
                d.dtype = RAD_U8;
                d.n_head_kv = 1;
                d.head_dim = 17;
                *dsa_index_grp = rad_decl_kv_group(b, nm.f("kv_dsa_index"), &d);
                RAD_ARCH_TRY(rad_kv_group_dense_read(b, *dsa_index_grp));
            }
            dsa_index = *dsa_index_grp;
            if (!dsa_index) return RAD_E_INVAL;
            op_idx_pool = rw(
                b,
                RAD_OP(b, "csa_pool",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_work), RAD_INT("n", s.idx_dim),
                                  RAD_INT("ratio", s.idx_ratio),
                                  RAD_INT("block_size", s.idx_ratio),
                                  RAD_INT("rotary_dim", s.rope),
                                  RAD_F64("eps", s.idx_norm_eps),
                                  RAD_F64("theta", g.theta),
                                  RAD_F64("scale", g.rope_scale),
                                  RAD_STR("mode", "gptj"),
                                  RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(idx_ape, idx_norm_w, idx_norm_b)),
                { cw_idx.stage, cw_idx.bpos1, cw_idx.page }, { cw_idx.pooled, cw_idx.pool_scale });
            if (!op_idx_pool || rad_kv_block_size(b, dsa_index) != s.idx_ratio) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, dsa_index));
            if (cw_idx.bpos3 && g.rope_mc && g.rope_sections[0]) {
                op_idx_pool_mc = rw(
                    b,
                    RAD_OP(b, "csa_pool",
                           RAD_PARAMS(RAD_RANGE("M", 1, idx_work), RAD_INT("n", s.idx_dim),
                                      RAD_INT("ratio", s.idx_ratio),
                                      RAD_INT("block_size", s.idx_ratio),
                                      RAD_INT("rotary_dim", s.rope),
                                      RAD_F64("eps", s.idx_norm_eps),
                                      RAD_F64("theta", g.theta),
                                      RAD_F64("scale", g.rope_scale),
                                      RAD_STR("mode", "bmrope"),
                                      RAD_STR("sections", g.rope_sections),
                                      RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(idx_ape, idx_norm_w, idx_norm_b)),
                    { cw_idx.stage, cw_idx.bpos3, cw_idx.page },
                    { cw_idx.pooled, cw_idx.pool_scale });
                if (!op_idx_pool_mc) return RAD_E_INVAL;
            }
            op_idx_tail = rw(
                b,
                RAD_OP(b, "qsa_tail_store",
                       RAD_PARAMS(RAD_RANGE("M", 1, sub_tok), RAD_INT("n", 2 * s.idx_dim),
                                  RAD_INT("ratio", s.idx_ratio), RAD_INT("ring", ring),
                                  RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                { cw_idx.kg }, {});
            /* Declare query-side CSA ops after op_idx_tail to match runtime execution order
             * (step_csa_keys -> step_csa_sparse) and prevent arena aliasing with key-side buffers. */
            RAD_ARCH_TRY(idx_wq_b.declare(b, nm, bg, nm.f("blk.%d.index_query", l),
                                          s.idx_heads * s.idx_dim, qk_idx, RAD_SHARD_NONE, grp,
                                          { nm.ckpt("%s.wq_b.weight", ipre) }, q_idx_in,
                                          cw_idx.query));
            op_idx_q_rope = rw(b, decl_rope(b, g, idx_tok, s.idx_dim, s.idx_heads, 0, s.rope,
                                            "gptj"),
                               { cw_idx.query }, { cw_idx.query });
            op_idx_qq = rw(b,
                           RAD_OP(b, "dsa_query",
                                  RAD_PARAMS(RAD_RANGE("M", 1, idx_tok * s.idx_heads),
                                             RAD_INT("n", s.idx_dim), RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                           { cw_idx.query }, { cw_idx.q_codes, cw_idx.q_scales });
            op_idx_head = rw(
                b,
                RAD_OP(b, "gemm_nt_f32",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_tok), RAD_INT("N", s.idx_heads),
                                  RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(idx_head_w)),
                { w.input.x }, { cw_idx.gate });
            op_idx_score = rw(
                b,
                RAD_OP(b, "dsa_score",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_tok), RAD_INT("n", s.idx_dim),
                                  RAD_INT("heads", s.idx_heads),
                                  RAD_INT("blocks", cw_idx.idx_blocks),
                                  RAD_INT("seqs", g.max_seqs), RAD_STR("dtype", "fp8_e4m3")),
                       RAD_NOWEIGHTS),
                { cw_idx.q_codes, cw_idx.q_scales, cw_idx.gate, cw_idx.nc }, { cw_idx.score });
            op_idx_select = rw(
                b,
                RAD_OP(b, "qsa_select",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_tok),
                                  RAD_INT("blocks", cw_idx.idx_blocks),
                                  RAD_INT("topk", cw_idx.idx_topk_blk),
                                  RAD_INT("ratio", s.idx_ratio),
                                  RAD_INT("seqs", g.max_seqs),
                                  RAD_INT("signed", 1),
                                  RAD_INT("logical", 1)),
                       RAD_NOWEIGHTS),
                { cw_idx.score, cw_idx.nc }, { cw_idx.sel, cw_idx.nsel, cw_idx.seqused });
            op_idx_slots = rw(
                b,
                RAD_OP(b, "csa_blocks_to_slots",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_tok),
                                  RAD_INT("topk", cw_idx.idx_topk_blk),
                                  RAD_INT("ratio", s.idx_ratio),
                                  RAD_INT("block_size", kBlock),
                                  RAD_INT("seqs", g.max_seqs)),
                       RAD_NOWEIGHTS),
                { cw_idx.sel, cw_idx.nsel }, { cw_idx.slots, cw_idx.slot_len });
            op_attn_sparse = rw(
                b,
                typed_kv ? RAD_OP(b, "mla_attn_sparse",
                                  RAD_PARAMS(RAD_RANGE("M", 1, idx_tok),
                                             RAD_INT("heads", heads),
                                             RAD_INT("latent_dim", s.latent),
                                             RAD_INT("rope_dim", s.rope),
                                             RAD_INT("block_size", kBlock),
                                             RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                             RAD_STR("dtype", "bf16"),
                                             RAD_STR("kv_dtype", g.kv_dtype)),
                                  RAD_NOWEIGHTS)
                         : RAD_OP(b, "mla_attn_sparse",
                                  RAD_PARAMS(RAD_RANGE("M", 1, idx_tok),
                                             RAD_INT("heads", heads),
                                             RAD_INT("latent_dim", s.latent),
                                             RAD_INT("rope_dim", s.rope),
                                             RAD_INT("block_size", kBlock),
                                             RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                { w.q_lat, w.q_rope, cw_idx.slots, cw_idx.slot_len }, { w.attn });
            op_sparse_gate = rw(
                b,
                RAD_OP(b, "mla_gate_slice",
                       RAD_PARAMS(RAD_RANGE("M", 1, idx_tok), RAD_INT("heads", heads),
                                  RAD_INT("in_dim", 128), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS),
                { w.value.x, w.gate, q_idx_in.x, w.q_lat, w.q_rope, cw_idx.nc }, { w.value.x });
            if (!op_idx_q_rope || !op_idx_qq || !op_idx_work || !op_idx_tail ||
                !op_idx_head || !op_idx_score || !op_idx_select || !op_idx_slots ||
                !op_attn_sparse || !op_sparse_gate)
                return RAD_E_INVAL;
        }
        /* Decompressed prefill ops (M >= 64): enabled only when a loaded kernel library declares
         * and resolves all seven ops and the deployment fits within kMaxPrefillSeq. Scratch
         * buffers stay capped at kScratchRows; larger single-sequence batches tile in step().
         * Backends without these ops (libr3d, libhalo, libref) or higher concurrency deployments
         * keep the stock absorbed mla_attn_paged path. */
        prefill_decomp = false;
        const int64_t check_tok = decomp_max_tok > 0 ? decomp_max_tok : g.max_tok;
        const bool can_decomp =
            heads >= 1 && heads <= 64 && s.latent == 512 && s.rope == 64 && s.nope == 128 &&
            s.v_dim == 128 && block == kBlock && g.max_seqs > 0 && g.max_seqs <= kMaxPrefillSeq &&
            check_tok > 0 &&
            rad_op_declared(b, "mla_q_pack") && rad_op_declared(b, "mla_expand_rows") &&
            rad_op_declared(b, "mla_expand_paged") && rad_op_declared(b, "attn_partial") &&
            rad_op_declared(b, "attn_partial_merge") && rad_op_declared(b, "attn_combine") &&
            rad_op_declared(b, "mla_gate_slice");
        if (can_decomp) {
            const int64_t pages_slot = kScratchRows / kBlock;
            slots = g.max_seqs;
            const int64_t worst_off =
                g.max_ctx > 0 ? ((g.max_ctx + kScratchRows - 1) / kScratchRows - 1) * kScratchRows : 0;
            const double scale = 1.0 / std::sqrt((double)qw);
            auto resolved = [&](rad_op h) { return h && rad_op_resolved(b, h); };

            op_q_pack = RAD_OP(b, "mla_q_pack",
                               RAD_PARAMS(RAD_RANGE("M", 1, sub_tok), RAD_INT("heads", heads),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS);
            if (resolved(op_q_pack))
                op_expand_rows = RAD_OP(b, "mla_expand_rows",
                                        RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                                   RAD_INT("heads", heads),
                                                   RAD_INT("latent_dim", s.latent),
                                                   RAD_INT("rope_dim", s.rope),
                                                   RAD_INT("block_size", kBlock),
                                                   RAD_INT("n_seq", slots),
                                                   RAD_INT("slots", slots),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(kv_b));
            if (resolved(op_expand_rows))
                op_attn_partial_causal = RAD_OP(b, "attn_partial",
                                                RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                                           RAD_INT("heads", heads),
                                                           RAD_INT("head_dim", 256),
                                                           RAD_INT("block_size", kBlock),
                                                           RAD_INT("n_seq", slots),
                                                           RAD_INT("causal", 1),
                                                           RAD_F64("scale", scale),
                                                           RAD_STR("dtype", "bf16")),
                                                RAD_NOWEIGHTS);
            if (resolved(op_attn_partial_causal)) {
                if (typed_kv) {
                    op_expand_paged = RAD_OP_OPT(
                        b, "mla_expand_paged",
                        RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                   RAD_INT("heads", heads),
                                   RAD_INT("latent_dim", s.latent),
                                   RAD_INT("rope_dim", s.rope),
                                   RAD_INT("block_size", kBlock),
                                   RAD_INT("offset", worst_off),
                                   RAD_INT("n_seq", slots),
                                   RAD_INT("slots", slots),
                                   RAD_STR("dtype", "bf16"),
                                   RAD_STR("kv_dtype", g.kv_dtype)),
                        RAD_WEIGHTS(kv_b));
                } else {
                    op_expand_paged = RAD_OP_OPT(
                        b, "mla_expand_paged",
                        RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                   RAD_INT("heads", heads),
                                   RAD_INT("latent_dim", s.latent),
                                   RAD_INT("rope_dim", s.rope),
                                   RAD_INT("block_size", kBlock),
                                   RAD_INT("offset", worst_off),
                                   RAD_INT("n_seq", slots),
                                   RAD_INT("slots", slots),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(kv_b));
                }
            }
            if (resolved(op_expand_paged))
                op_attn_partial_noncausal = RAD_OP_OPT(b, "attn_partial",
                                                       RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                                                  RAD_INT("heads", heads),
                                                                  RAD_INT("head_dim", 256),
                                                                  RAD_INT("block_size", kBlock),
                                                                  RAD_INT("n_seq", slots),
                                                                  RAD_INT("causal", 0),
                                                                  RAD_F64("scale", scale),
                                                                  RAD_STR("dtype", "bf16")),
                                                       RAD_NOWEIGHTS);
            if (resolved(op_attn_partial_noncausal))
                op_partial_merge = RAD_OP_OPT(b, "attn_partial_merge",
                                          RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                                     RAD_INT("heads", heads),
                                                     RAD_INT("head_dim", 256),
                                                     RAD_STR("dtype", "f32")),
                                          RAD_NOWEIGHTS);
            if (resolved(op_partial_merge))
                op_combine = RAD_OP(b, "attn_combine",
                                    RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                               RAD_INT("heads", heads),
                                               RAD_INT("head_dim", 256),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS);
            if (resolved(op_combine))
                op_gate_slice = RAD_OP(b, "mla_gate_slice",
                                       RAD_PARAMS(RAD_RANGE("M", 1, kScratchRows),
                                                  RAD_INT("heads", heads),
                                                  RAD_INT("in_dim", 256),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS);

            prefill_decomp =
                resolved(op_q_pack) && resolved(op_expand_rows) &&
                resolved(op_attn_partial_causal) && resolved(op_attn_partial_noncausal) &&
                resolved(op_expand_paged) && resolved(op_partial_merge) &&
                resolved(op_combine) && resolved(op_gate_slice);
            if (prefill_decomp) {
                /* On decode-band arena probes (max_tok < 64 < real_tok), the decompressed prefill
                 * path is unreachable (step requires T >= 64). Shrink only shape[0] to 1 so
                 * plan_level() preserves trailing dimensions while lending ~558 MiB/card to the
                 * expert VRAM slab during decode. */
                const bool shrink_decomp = decomp_max_tok > g.max_tok && g.max_tok < 64;
                w.q_padded = decl_b(b, nm.f("blk.%d.mla_q_padded", l), RAD_BF16,
                                    { shrink_decomp ? 1 : sub_tok, heads, 256 });
                w.scratch = decl_b(b, nm.f("blk.%d.mla_scratch", l), RAD_BF16,
                                   { shrink_decomp ? 1 : slots * pages_slot, heads, kBlock, 512 });
                w.mla_pages = decl_b(b, nm.f("blk.%d.mla_pages", l), RAD_I32,
                                     { shrink_decomp ? 1 : slots, slots * pages_slot });
                w.mla_run = decl_b(b, nm.f("blk.%d.mla_run", l), RAD_F32,
                                   { shrink_decomp ? 1 : sub_tok, heads, 258 });
                w.mla_blk = decl_b(b, nm.f("blk.%d.mla_blk", l), RAD_F32,
                                   { shrink_decomp ? 1 : sub_tok, heads, 258 });
                w.mla_extent = decl_b(b, nm.f("blk.%d.mla_extent", l), RAD_I32, { slots });
                w.mla_out = decl_b(b, nm.f("blk.%d.mla_out", l), RAD_BF16,
                                   { shrink_decomp ? 1 : sub_tok, heads, 256 });
                rw(b, op_q_pack, { w.q_nope, w.q_rope }, { w.q_padded });
                rw(b, op_expand_rows, { w.row }, { w.scratch, w.mla_pages });
                rw(b, op_attn_partial_causal, { w.q_padded, w.scratch, w.mla_pages }, { w.mla_run });
                rw(b, op_expand_paged, {}, { w.scratch, w.mla_extent });
                rw(b, op_attn_partial_noncausal,
                   { w.q_padded, w.scratch, w.mla_pages, w.mla_extent }, { w.mla_blk });
                rw(b, op_partial_merge, { w.mla_run, w.mla_blk }, { w.mla_run });
                rw(b, op_combine, { w.mla_run }, { w.mla_out });
                rw(b, op_gate_slice, { w.mla_out, w.gate }, { w.value.x });
            } else {
                op_q_pack = op_expand_rows = op_attn_partial_causal =
                    op_attn_partial_noncausal = op_expand_paged = op_partial_merge =
                    op_combine = op_gate_slice = 0;
                slots = 0;
            }
        }
        const char* on = nm.f("blk.%d.attn_output", l);
        RAD_ARCH_TRY(output.probe(b, nm, g, on, { ck("%s.dense.weight", "blk.%d.attn_output.weight") }));
        /* As the KDA out projection's input (LingKda::declare). */
        if (w.value.q8_fed ? output.probed_i8 : !output.reads_x)
            RAD_ARCH_TRY(value_quant.declare(b, g, w.value, heads * s.v_dim));
        RAD_ARCH_TRY(output.declare(b, nm, g, on, g.n_embd, heads * s.v_dim, RAD_SHARD_COL, grp,
                                    { ck("%s.dense.weight", "blk.%d.attn_output.weight") }, w.value, w.out));
        op_ar = GlmTp::reduce(b, g, w.out);
        return g.world > 1 && !op_ar ? RAD_E_INVAL : RAD_OK;
    }
    void step_csa_keys(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t sub,
                       int64_t seq_off, int64_t S_call, const int32_t* cu_ptr,
                       const TilePlan* tp) const {
        const auto* ib = kv_batch(batch, dsa_index);
        const auto* tb = kv_batch(batch, dsa_tail);
        if (!ib || !tb || !ib->block_table || !tb->state_index) {
            rad_step_fail(c, "bailing_hybrid CSA requires index block table and tail state index");
            return;
        }
        const int64_t T = batch->n_tok;
        const int64_t pitch = tb->state_index_pitch > 0 ? tb->state_index_pitch : 1;
        const int64_t work = (sub + s.idx_ratio - 1) / s.idx_ratio + S_call;
        const bool use_mc = op_idx_work_mc && op_idx_pool_mc && g.rope_mc && batch->rope_pos;
        const RadOperand pos_1d = praw(batch->positions + r0, RAD_I32, sub);
        RadOperand pos_mc = RAD_NONE;
        if (use_mc) {
            if (T > sub && batch->rope_mixed) {
                pos_mc = mla_tile_pos(c, g, batch, T, r0, sub, tp);
                if (pos_mc.kind == RAD_OPK_NONE) return;
            } else if (T > sub) {
                pos_mc = praw2(batch->rope_pos + r0, RAD_I32, 3, sub);
            } else {
                pos_mc = praw2(batch->rope_pos, RAD_I32, 3, sub);
            }
        }
        const ActQ x_bf16{ w.input.x, 0, 0, 0, false, false };
        idx_wk_gate.step(c, x_bf16, cw_idx.kg, T, r0, sub, 0);
        const RadOperand ib_bt = praw2(ib->block_table + seq_off * ib->block_table_pitch,
                                       RAD_I32, S_call, ib->block_table_pitch);
        const RadOperand st_idx = praw2(tb->state_index + seq_off * pitch, RAD_I32, S_call, pitch);
        const RadOperand cu_op = praw(cu_ptr, RAD_I32, S_call + 1);
        const RadOperand bp = use_mc ? cw_idx.bpos3 ? brows(cw_idx.bpos3, work) : brows(cw_idx.bpos1, work)
                                     : brows(cw_idx.bpos1, work);
        RAD_ISSUE_N(c, use_mc ? op_idx_work_mc : op_idx_work, sub,
                    brows(cw_idx.kg, sub), pos_1d, cu_op, kv_cache(dsa_tail, layer),
                    st_idx, ib_bt, use_mc ? pos_mc : RAD_NONE,
                    brows(cw_idx.stage, work * s.idx_ratio), brows(cw_idx.page, work),
                    bp, brows(cw_idx.nc, S_call));
        RAD_ISSUE_N(c, use_mc ? op_idx_pool_mc : op_idx_pool, work,
                    brows(cw_idx.stage, work * s.idx_ratio),
                    RAD_W(idx_ape), RAD_W(idx_norm_w), RAD_W(idx_norm_b), bp,
                    brows(cw_idx.pooled, work), brows(cw_idx.pool_scale, work),
                    brows(cw_idx.page, work), kv_cache(dsa_index, layer));
        RAD_ISSUE_N(c, op_idx_tail, sub, brows(cw_idx.kg, sub), pos_1d, cu_op,
                    kv_cache(dsa_tail, layer), st_idx);
    }

    void step_csa_sparse(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t sub,
                         int64_t seq_off, int64_t S_call, const int32_t* cu_full,
                         int64_t max_hist_plus_sub, bool tiled_qa,
                         const TilePlan* tp) const {
        const auto* kb = kv_batch(batch, kv);
        const auto* ib = kv_batch(batch, dsa_index);
        if (!ib || !ib->block_table) {
            rad_step_fail(c, "bailing_hybrid CSA sparse attention requires index block table");
            return;
        }
        const int64_t T = batch->n_tok;
        const int64_t q_src_T = tiled_qa ? sub : T;
        const int64_t q_base = tiled_qa ? 0 : r0;
        const int64_t qk_idx = s.q_lora ? s.q_lora : g.n_embd;
        ActQ q_idx_in{};
        q_idx_in.x = s.q_lora ? w.qa.x : w.input.x;
        const int64_t raw_live = (max_hist_plus_sub / s.idx_ratio) + 1;
        const int64_t live_cap = std::min<int64_t>(cw_idx.idx_blocks, ib->block_table_pitch);
        const int64_t live = std::max<int64_t>(1, std::min<int64_t>(raw_live, live_cap));
        const RadOperand ib_bt = praw2(ib->block_table + seq_off * ib->block_table_pitch,
                                       RAD_I32, S_call, ib->block_table_pitch);
        const RadOperand kb_bt = praw2(kb->block_table + seq_off * kb->block_table_pitch,
                                       RAD_I32, S_call, kb->block_table_pitch);
        (void)qk_idx;
        RAD_ISSUE_N(c, op_absorb, sub, brows(w.q_nope, sub), RAD_W(kv_b), brows(w.q_lat, sub));
        auto issue_chunk = [&](int64_t row_off, int64_t qr, int64_t s_row, int64_t s_cnt,
                               const int32_t* cu_ptr, const RadOperand& nc_op) {
            const RadOperand ib_bt_s = praw2(ib->block_table + (seq_off + s_row) * ib->block_table_pitch,
                                             RAD_I32, s_cnt, ib->block_table_pitch);
            const RadOperand kb_bt_s = praw2(kb->block_table + (seq_off + s_row) * kb->block_table_pitch,
                                             RAD_I32, s_cnt, kb->block_table_pitch);
            const RadOperand cu_op = praw(cu_ptr, RAD_I32, s_cnt + 1);
            const RadOperand pos_qr = (g.rope_mc && batch->rope_pos && batch->rope_mixed)
                ? mla_tile_pos(c, g, batch, T, r0 + row_off, qr, tp)
                : (g.rope_mc && batch->rope_pos
                       ? praw2(batch->rope_pos + r0 + row_off, RAD_I32, 3, qr)
                       : praw(batch->positions + r0 + row_off, RAD_I32, qr));
            if (pos_qr.kind == RAD_OPK_NONE) return;
            const RadOperand pos_1d = praw(batch->positions + r0 + row_off, RAD_I32, qr);
            idx_wq_b.step(c, q_idx_in, cw_idx.query, s.q_lora ? q_src_T : T,
                          s.q_lora ? (q_base + row_off) : (r0 + row_off), qr, 0);
            RAD_ISSUE_N(c, op_idx_q_rope, qr, brows(cw_idx.query, qr), pos_qr);
            RAD_ISSUE_N(c, op_idx_qq, qr * s.idx_heads, brows(cw_idx.query, qr),
                        brows(cw_idx.q_codes, qr * s.idx_heads),
                        brows(cw_idx.q_scales, qr * s.idx_heads));
            RAD_ISSUE_N(c, op_idx_head, qr, brow_slice(w.input.x, r0 + row_off, qr, g.n_embd),
                        RAD_W(idx_head_w), brows(cw_idx.gate, qr));
            RAD_ISSUE_N(c, op_idx_score, qr, brows(cw_idx.q_codes, qr * s.idx_heads),
                        brows(cw_idx.q_scales, qr * s.idx_heads), brows(cw_idx.gate, qr),
                        kv_cache(dsa_index, layer), RAD_NONE, ib_bt_s, cu_op,
                        nc_op,
                        bcol_at(cw_idx.score, 0, cw_idx.idx_blocks, 0, live, qr), RAD_NONE);
            RAD_ISSUE_N(c, op_idx_select, qr,
                        bcol_at(cw_idx.score, 0, cw_idx.idx_blocks, 0, live, qr),
                        ib_bt_s, nc_op, pos_1d, cu_op,
                        brows(cw_idx.sel, qr), brows(cw_idx.nsel, qr), brows(cw_idx.seqused, qr));
            RAD_ISSUE_N(c, op_idx_slots, qr, brows(cw_idx.sel, qr), brows(cw_idx.nsel, qr),
                        kb_bt_s, pos_1d, cu_op, brows(cw_idx.slots, qr), brows(cw_idx.slot_len, qr));
            RAD_ISSUE_N(c, op_attn_sparse, qr,
                        brow_slice(w.q_lat, row_off, qr, heads * s.latent),
                        brow_slice(w.q_rope, row_off, qr, heads * s.rope),
                        kv_cache(kv, layer), brows(cw_idx.slots, qr),
                        brows(cw_idx.slot_len, qr), RAD_NONE,
                        brow_slice(w.attn, row_off, qr, heads * s.latent));
            RAD_ISSUE_N(c, op_expand, qr, brow_slice(w.attn, row_off, qr, heads * s.latent),
                        RAD_W(kv_b), brow_slice(w.value.x, row_off, qr, heads * s.v_dim));
            RAD_ISSUE_N(c, op_sparse_gate, qr,
                        brow_slice(w.value.x, row_off, qr, heads * s.v_dim),
                        brow_slice(w.gate, tiled_qa ? row_off : (r0 + row_off), qr, heads),
                        brow_slice(w.value.x, row_off, qr, heads * s.v_dim));
        };
        if (S_call > 1 && sub > kCsaTileRows) {
            if (!batch->cu_seqlens_h) {
                rad_step_fail(c, "bailing_hybrid CSA multi-seq tiled prefill requires cu_seqlens_h");
                return;
            }
            for (int64_t s_i = 0; s_i < S_call; ++s_i) {
                const int64_t seq_lo = (int64_t)batch->cu_seqlens_h[seq_off + s_i];
                const int64_t seq_hi = (int64_t)batch->cu_seqlens_h[seq_off + s_i + 1];
                const int64_t sn = seq_hi - seq_lo;
                const RadOperand nc_s = brow_slice(cw_idx.nc, s_i, 1, 1);
                for (int64_t q0 = 0; q0 < sn; q0 += kCsaTileRows) {
                    const int64_t qr = std::min<int64_t>(kCsaTileRows, sn - q0);
                    const int32_t* cu_ptr = find_csa_cu(tp, qr);
                    if (!cu_ptr) {
                        rad_step_fail(c, "bailing_hybrid CSA missing multi-seq sub-chunk cu_seqlens");
                        return;
                    }
                    issue_chunk(seq_lo + q0, qr, s_i, 1, cu_ptr, nc_s);
                }
            }
            return;
        }
        (void)ib_bt;
        (void)kb_bt;
        const int64_t chunk_lim = (S_call > 1) ? sub : kCsaTileRows;
        const RadOperand nc_all = brows(cw_idx.nc, S_call);
        for (int64_t q0 = 0; q0 < sub; q0 += chunk_lim) {
            const int64_t qr = std::min<int64_t>(chunk_lim, sub - q0);
            const int32_t* cu_ptr = cu_full;
            if (S_call == 1 && qr != sub) {
                cu_ptr = find_csa_cu(tp, qr);
                if (!cu_ptr) {
                    rad_step_fail(c, "bailing_hybrid CSA missing sub-chunk cu_seqlens");
                    return;
                }
            }
            issue_chunk(q0, qr, 0, S_call, cu_ptr, nc_all);
        }
    }

    void step(RadCtx* c, const RadBatch* batch, bool skip_ar = false, bool kv_only = false,
              const TilePlan* tp = nullptr) const {
        const auto* kb = kv_batch(batch, kv);
        if (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused) {
            rad_step_fail(c, "bailing_hybrid MLA requires the latent cache's slot mapping, block "
                             "table and sequence lengths");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const bool draft_final_prefill =
            batch->draft_pass < 0 && batch->n_draft_out == 1 && S == 1 && T >= 64;
        const bool want_decomp =
            prefill_decomp && !batch->spec_parent && batch->q_lens &&
            (batch->max_ctx_len <= 0 || batch->ctx_lens) && T >= 64 &&
            ((batch->phase != RAD_PHASE_DECODE && batch->n_spec == 0) || draft_final_prefill);
        const ActQ& qin = s.q_lora ? w.qa : w.input;
        const int64_t qk = s.q_lora ? s.q_lora : g.n_embd;

        /* Tiled MLA path (T > kScratchRows && chunk): all 9 MLA buffers are sized to kScratchRows,
         * so projections, RoPE, KV store, attention (decomp or absorbed), value quant, and o_proj
         * execute per <= kScratchRows slice with slice-local offset 0. */
        if (T > kScratchRows && chunk) {
            if (kv_only) {
                for (int64_t r0 = 0; r0 < T; r0 += kScratchRows) {
                    const int64_t sub = std::min<int64_t>(kScratchRows, T - r0);
                    const RadOperand pos = mla_tile_pos(c, g, batch, T, r0, sub, tp);
                    if (pos.kind == RAD_OPK_NONE) return;
                    kv_a.step(c, w.input, w.row, T, r0, sub, 0);
                    RAD_ISSUE_N(c, op_kv_norm, sub, bcol(w.row, 0, s.latent, sub), RAD_W(kv_gain),
                                bcol(w.row, 0, s.latent, sub));
                    RAD_ISSUE_N(c, op_k_rope, sub, bcol(w.row, s.latent, s.rope, sub), pos);
                    RAD_ISSUE_N(c, op_store, sub, bcol(w.row, 0, cw / 2, sub),
                                bcol(w.row, cw / 2, cw / 2, sub),
                                praw(kb->slot_mapping + r0, RAD_I32, sub), kv_cache(kv, layer));
                }
                return;
            }
            if (!tp || !tp->dev || tp->n_mla <= 0) {
                rad_step_fail(c, "bailing_hybrid MLA tiled prefill missing TilePlan device tuples");
                return;
            }
            auto run_proj_and_store = [&](int64_t r0, int64_t sub,
                                          const RadOperand& pos) -> void {
                if (s.q_lora) {
                    q_a_proj.step(c, w.input, w.qa.x, T, r0, sub, 0);
                    if (qa_norm.fused) {
                        qa_norm.step(c, sub, qa_gain, w.qa.x, w.qa);
                    } else {
                        RAD_ISSUE_N(c, op_qa_norm, sub, brows(w.qa.x, sub), RAD_W(qa_gain),
                                    brows(w.qa.x, sub));
                        qa_quant.step(c, sub, 0, sub);
                    }
                }
                const int64_t q_r0 = s.q_lora ? 0 : r0;
                if (op_qb && sub <= 16) {
                    RAD_ISSUE_N(c, op_qb, sub,
                                brow_slice(qin.q8, q_r0, sub, qk),
                                brow_slice(qin.s8, q_r0, sub, qk / qin.g8),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(q_rope_proj.w), RAD_W(q_rope_proj.ws),
                                RAD_W(q_nope_proj.w), RAD_W(q_nope_proj.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(w.q_rope, sub), brows(w.q_nope, sub),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                } else {
                    q_rope_proj.step(c, qin, w.q_rope, T, q_r0, sub, 0);
                    q_nope_proj.step(c, qin, w.q_nope, T, q_r0, sub, 0);
                }
                kv_a.step(c, w.input, w.row, T, r0, sub, 0);
                g_proj.step(c, w.input, w.gate, T, r0, sub, 0);
                RAD_ISSUE_N(c, op_kv_norm, sub, bcol(w.row, 0, s.latent, sub), RAD_W(kv_gain),
                            bcol(w.row, 0, s.latent, sub));
                RAD_ISSUE_N(c, op_q_rope, sub, brows(w.q_rope, sub), pos);
                RAD_ISSUE_N(c, op_k_rope, sub, bcol(w.row, s.latent, s.rope, sub), pos);
                RAD_ISSUE_N(c, op_store, sub, bcol(w.row, 0, cw / 2, sub),
                            bcol(w.row, cw / 2, cw / 2, sub),
                            praw(kb->slot_mapping + r0, RAD_I32, sub), kv_cache(kv, layer));
            };
            auto run_out = [&](int64_t r0, int64_t sub) -> void {
                value_quant.step(c, sub, 0, sub);
                output.step(c, w.value, w.out, T, 0, sub, r0);
            };
            if (want_decomp && S == 1) {
                const int64_t P = slots * (kScratchRows / kBlock);
                for (int i = 0; i < tp->n_mla; ++i) {
                    const TilePlan::MlaEntry& e = tp->mla[i];
                    const int64_t r0 = e.r0, sub = e.sub, hist = e.hist;
                    const int32_t* cu_dev = tp->dev + e.off;
                    const int32_t* ql_dev = tp->dev + e.off + 1;
                    const int32_t* ctx_dev = tp->dev + e.off + 2;
                    const RadOperand pos = mla_tile_pos(c, g, batch, T, r0, sub, tp);
                    if (pos.kind == RAD_OPK_NONE) return;
                    run_proj_and_store(r0, sub, pos);
                    const bool tile_sparse =
                        has_csa && ((hist + sub) >= (cw_idx.idx_topk_blk + 1) * s.idx_ratio);
                    if (has_csa) step_csa_keys(c, batch, r0, sub, e.seq, 1, cu_dev, tp);
                    if (tile_sparse) {
                        step_csa_sparse(c, batch, r0, sub, e.seq, 1, cu_dev, hist + sub, true, tp);
                        run_out(r0, sub);
                        continue;
                    }
                    RAD_ISSUE_N(c, op_q_pack, sub, brows(w.q_nope, sub), brows(w.q_rope, sub),
                                brows(w.q_padded, sub));
                    RAD_ISSUE_N(c, op_expand_rows, sub, bcol(w.row, 0, s.latent + s.rope, sub),
                                RAD_W(kv_b), praw(cu_dev, RAD_I32, 2), brows(w.scratch, P),
                                brows(w.mla_pages, 1));
                    RAD_ISSUE_N(c, op_attn_partial_causal, sub, brows(w.q_padded, sub),
                                brows(w.scratch, P), brows(w.mla_pages, 1),
                                praw(ql_dev, RAD_I32, 1), praw(cu_dev, RAD_I32, 2),
                                brows(w.mla_run, sub));
                    const int64_t nblocks = (hist + kScratchRows - 1) / kScratchRows;
                    for (int64_t blk = nblocks - 1; blk >= 0; --blk) {
                        const int64_t rows =
                            std::min<int64_t>(kScratchRows, hist - blk * kScratchRows);
                        const int32_t block_arg[2] = { (int32_t)(blk * kScratchRows),
                                                       (int32_t)rows };
                        RAD_ISSUE_N(c, op_expand_paged, rows, kv_cache(kv, layer),
                                    praw2(kb->block_table, RAD_I32, 1, kb->block_table_pitch),
                                    praw(ctx_dev, RAD_I32, 1), RAD_W(kv_b),
                                    brows(w.scratch, P), praw(&block_arg[0], RAD_I32, 2),
                                    brows(w.mla_extent, 1));
                        RAD_ISSUE_N(c, op_attn_partial_noncausal, sub, brows(w.q_padded, sub),
                                    brows(w.scratch, P), brows(w.mla_pages, 1),
                                    brows(w.mla_extent, 1), praw(cu_dev, RAD_I32, 2),
                                    brows(w.mla_blk, sub));
                        RAD_ISSUE_N(c, op_partial_merge, sub, brows(w.mla_run, sub),
                                    brows(w.mla_blk, sub));
                    }
                    RAD_ISSUE_N(c, op_combine, sub, brows(w.mla_run, sub), brows(w.mla_out, sub));
                    RAD_ISSUE_N(c, op_gate_slice, sub, brows(w.mla_out, sub), brows(w.gate, sub),
                                brows(w.value.x, sub));
                    run_out(r0, sub);
                }
            } else {
                int64_t D = 0, DT = 0;
                if (!batch->draft_pass) batch_split(batch, &D, &DT);
                if (D > 0 && DT > 0) {
                    if (DT > kScratchRows) {
                        rad_step_fail(c, "bailing_hybrid MLA verify slice exceeds tiled buffer limit");
                        return;
                    }
                    const RadOperand pos = mla_tile_pos(c, g, batch, T, 0, DT, tp);
                    if (pos.kind == RAD_OPK_NONE) return;
                    run_proj_and_store(0, DT, pos);
                    RAD_ISSUE_N(c, op_absorb, DT, brows(w.q_nope, DT), RAD_W(kv_b),
                                brows(w.q_lat, DT));
                    RAD_ISSUE_N(c, op_attn, DT, brows(w.q_lat, DT), brows(w.q_rope, DT),
                                kv_cache(kv, layer),
                                praw2(kb->block_table, RAD_I32, D, kb->block_table_pitch),
                                praw(kb->seqused, RAD_I32, D), praw(batch->cu_seqlens, RAD_I32, D + 1),
                                brows(w.gate, DT), brows(w.attn, DT));
                    RAD_ISSUE_N(c, op_expand, DT, brows(w.attn, DT), RAD_W(kv_b),
                                brows(w.value.x, DT));
                    run_out(0, DT);
                }
                for (int i = 0; i < tp->n_mla; ++i) {
                    const TilePlan::MlaEntry& e = tp->mla[i];
                    const int64_t r0 = e.r0, sub = e.sub;
                    const int32_t* cu_dev = tp->dev + e.off;
                    const int32_t* used_dev = tp->dev + e.off + 3;
                    const RadOperand pos = mla_tile_pos(c, g, batch, T, r0, sub, tp);
                    if (pos.kind == RAD_OPK_NONE) return;
                    run_proj_and_store(r0, sub, pos);
                    const bool tile_sparse =
                        has_csa && ((e.hist + sub) >= (cw_idx.idx_topk_blk + 1) * s.idx_ratio);
                    if (has_csa) step_csa_keys(c, batch, r0, sub, e.seq, 1, cu_dev, tp);
                    if (tile_sparse) {
                        step_csa_sparse(c, batch, r0, sub, e.seq, 1, cu_dev, e.hist + sub, true, tp);
                    } else {
                        RAD_ISSUE_N(c, op_absorb, sub, brows(w.q_nope, sub), RAD_W(kv_b),
                                    brows(w.q_lat, sub));
                        RAD_ISSUE_N(c, op_attn, sub, brows(w.q_lat, sub), brows(w.q_rope, sub),
                                    kv_cache(kv, layer),
                                    praw2(kb->block_table + e.seq * kb->block_table_pitch, RAD_I32, 1,
                                          kb->block_table_pitch),
                                    praw(used_dev, RAD_I32, 1), praw(cu_dev, RAD_I32, 2),
                                    brows(w.gate, sub), brows(w.attn, sub));
                        RAD_ISSUE_N(c, op_expand, sub, brows(w.attn, sub), RAD_W(kv_b),
                                    brows(w.value.x, sub));
                    }
                    run_out(r0, sub);
                }
            }
            if (op_ar && !skip_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
            return;
        }

        const RadOperand pos = rope_posmc(g, batch, T);
        if (kv_only) {
            /* Non-final MTP history chunk: only latent KV cache slots are consumed by later steps;
             * skip Q/gate projections, attention, output projection, and all-reduce. */
            kv_a.step(c, w.input, w.row, T);
            RAD_ISSUE_N(c, op_kv_norm, T, bcol(w.row, 0, s.latent, T), RAD_W(kv_gain),
                        bcol(w.row, 0, s.latent, T));
            RAD_ISSUE_N(c, op_k_rope, T, bcol(w.row, s.latent, s.rope, T), pos);
            RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, cw / 2, T), bcol(w.row, cw / 2, cw / 2, T),
                        praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
            return;
        }
        if (s.q_lora) {
            q_a_proj.step(c, w.input, w.qa.x, T);
            if (qa_norm.fused) {
                qa_norm.step(c, T, qa_gain, w.qa.x, w.qa);
            } else {
                RAD_ISSUE_N(c, op_qa_norm, T, brows(w.qa.x, T), RAD_W(qa_gain), brows(w.qa.x, T));
                qa_quant.step(c, T);
            }
        }
        if (op_qb && T <= 16) {
            RAD_ISSUE_N(c, op_qb, T,
                        brows(qin.q8, T), brows(qin.s8, T),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(q_rope_proj.w), RAD_W(q_rope_proj.ws),
                        RAD_W(q_nope_proj.w), RAD_W(q_nope_proj.ws),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        brows(w.q_rope, T), brows(w.q_nope, T),
                        RAD_NONE, RAD_NONE, RAD_NONE);
        } else {
            q_rope_proj.step(c, qin, w.q_rope, T);
            q_nope_proj.step(c, qin, w.q_nope, T);
        }
        kv_a.step(c, w.input, w.row, T);
        g_proj.step(c, w.input, w.gate, T);
        RAD_ISSUE_N(c, op_kv_norm, T, bcol(w.row, 0, s.latent, T), RAD_W(kv_gain),
                    bcol(w.row, 0, s.latent, T));
        RAD_ISSUE_N(c, op_q_rope, T, brows(w.q_rope, T), pos);
        RAD_ISSUE_N(c, op_k_rope, T, bcol(w.row, s.latent, s.rope, T), pos);
        RAD_ISSUE_N(c, op_store, T, bcol(w.row, 0, cw / 2, T), bcol(w.row, cw / 2, cw / 2, T),
                    praw(kb->slot_mapping, RAD_I32, T), kv_cache(kv, layer));
        if (has_csa) step_csa_keys(c, batch, 0, T, 0, S, batch->cu_seqlens, tp);
        const int64_t csa_total = (int64_t)batch->max_ctx_len + T;
        const bool csa_sparse = has_csa && (csa_total >= (cw_idx.idx_topk_blk + 1) * s.idx_ratio);
        if (csa_sparse) {
            step_csa_sparse(c, batch, 0, T, 0, S, batch->cu_seqlens, csa_total, false, tp);
        } else if (want_decomp && T <= kScratchRows) {
            /* Decompressed prefill path (M >= 64): pack query, expand the chunk's own rows into
             * per-sequence slots (writing the scratch identity page table), run causal partial
             * over the chunk, then walk history in bounded kScratchRows blocks (expand from
             * latent cache, non-causal partial, incremental merge), combine to [T, heads, 256],
             * and gate+slice to [T, heads, 128]. */
            const int64_t P = slots * (kScratchRows / kBlock);
            RAD_ISSUE_N(c, op_q_pack, T, brows(w.q_nope, T), brows(w.q_rope, T),
                        brows(w.q_padded, T));
            RAD_ISSUE_N(c, op_expand_rows, T, bcol(w.row, 0, s.latent + s.rope, T), RAD_W(kv_b),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.scratch, P),
                        brows(w.mla_pages, S));
            RAD_ISSUE_N(c, op_attn_partial_causal, T, brows(w.q_padded, T), brows(w.scratch, P),
                        brows(w.mla_pages, S), praw(batch->q_lens, RAD_I32, S),
                        praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.mla_run, T));
            const int64_t cap = kb->block_table_pitch > 0 ? kb->block_table_pitch * block : 0;
            const int64_t raw_hist = batch->max_ctx_len > 0 ? (int64_t)batch->max_ctx_len : 0;
            const int64_t hist = cap > 0 ? std::min<int64_t>(raw_hist, cap) : raw_hist;
            const int64_t nblocks = (hist + kScratchRows - 1) / kScratchRows;
            for (int64_t blk = nblocks - 1; blk >= 0; --blk) {
                const int64_t rows = std::min<int64_t>(kScratchRows, hist - blk * kScratchRows);
                /* The block start and the rows ride one host i32 pair: the engine's issue
                 * geometry collapses the M range to the band's high, so the launcher takes the
                 * rows from the operand, as it takes the offset. */
                const int32_t block_arg[2] = { (int32_t)(blk * kScratchRows), (int32_t)rows };
                RAD_ISSUE_N(c, op_expand_paged, rows, kv_cache(kv, layer),
                            praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch),
                            praw(batch->ctx_lens, RAD_I32, S), RAD_W(kv_b),
                            brows(w.scratch, P), praw(&block_arg[0], RAD_I32, 2),
                            brows(w.mla_extent, S));
                RAD_ISSUE_N(c, op_attn_partial_noncausal, T, brows(w.q_padded, T),
                            brows(w.scratch, P), brows(w.mla_pages, S),
                            brows(w.mla_extent, S), praw(batch->cu_seqlens, RAD_I32, S + 1),
                            brows(w.mla_blk, T));
                RAD_ISSUE_N(c, op_partial_merge, T, brows(w.mla_run, T), brows(w.mla_blk, T));
            }
            RAD_ISSUE_N(c, op_combine, T, brows(w.mla_run, T), brows(w.mla_out, T));
            RAD_ISSUE_N(c, op_gate_slice, T, brows(w.mla_out, T), brows(w.gate, T),
                        brows(w.value.x, T));
        } else if (want_decomp && S == 1) {
            /* Multi-pass tiled decompressed prefill (T > kScratchRows, S == 1). op_store above
             * already wrote all T rows into kv_cache [0, hist0 + T). Each tile attends causally
             * over its own rows and non-causally over [0, hist0 + r0). cu/ql/ctx pointers live
             * in the step's uploaded device buffer (tp->dev); block_arg[2] stays host-read. */
            if (!tp || !tp->dev || tp->n_mla <= 0) {
                rad_step_fail(c, "bailing_hybrid MLA tiled prefill missing TilePlan device tuples");
                return;
            }
            const int64_t P = slots * (kScratchRows / kBlock);
            for (int i = 0; i < tp->n_mla; ++i) {
                const TilePlan::MlaEntry& e = tp->mla[i];
                const int64_t r0 = e.r0, sub = e.sub, hist = e.hist;
                const int32_t* cu_dev = tp->dev + e.off;
                const int32_t* ql_dev = tp->dev + e.off + 1;
                const int32_t* ctx_dev = tp->dev + e.off + 2;
                RAD_ISSUE_N(c, op_q_pack, sub,
                            brow_slice(w.q_nope, r0, sub, heads * s.nope),
                            brow_slice(w.q_rope, r0, sub, heads * s.rope),
                            brows(w.q_padded, sub));
                RAD_ISSUE_N(c, op_expand_rows, sub,
                            brow_slice(w.row, r0, sub, s.latent + s.rope), RAD_W(kv_b),
                            praw(cu_dev, RAD_I32, 2), brows(w.scratch, P),
                            brows(w.mla_pages, 1));
                RAD_ISSUE_N(c, op_attn_partial_causal, sub, brows(w.q_padded, sub),
                            brows(w.scratch, P), brows(w.mla_pages, 1),
                            praw(ql_dev, RAD_I32, 1), praw(cu_dev, RAD_I32, 2),
                            brows(w.mla_run, sub));
                const int64_t nblocks = (hist + kScratchRows - 1) / kScratchRows;
                for (int64_t blk = nblocks - 1; blk >= 0; --blk) {
                    const int64_t rows = std::min<int64_t>(kScratchRows, hist - blk * kScratchRows);
                    const int32_t block_arg[2] = { (int32_t)(blk * kScratchRows), (int32_t)rows };
                    RAD_ISSUE_N(c, op_expand_paged, rows, kv_cache(kv, layer),
                                praw2(kb->block_table, RAD_I32, 1, kb->block_table_pitch),
                                praw(ctx_dev, RAD_I32, 1), RAD_W(kv_b),
                                brows(w.scratch, P), praw(&block_arg[0], RAD_I32, 2),
                                brows(w.mla_extent, 1));
                    RAD_ISSUE_N(c, op_attn_partial_noncausal, sub, brows(w.q_padded, sub),
                                brows(w.scratch, P), brows(w.mla_pages, 1),
                                brows(w.mla_extent, 1), praw(cu_dev, RAD_I32, 2),
                                brows(w.mla_blk, sub));
                    RAD_ISSUE_N(c, op_partial_merge, sub, brows(w.mla_run, sub),
                                brows(w.mla_blk, sub));
                }
                RAD_ISSUE_N(c, op_combine, sub, brows(w.mla_run, sub), brows(w.mla_out, sub));
                RAD_ISSUE_N(c, op_gate_slice, sub, brows(w.mla_out, sub),
                            brow_slice(w.gate, r0, sub, heads),
                            brow_slice(w.value.x, r0, sub, heads * s.v_dim));
            }
        } else {
            /* The absorbed decode path (M<64): unchanged. */
            RAD_ISSUE_N(c, op_absorb, T, brows(w.q_nope, T), RAD_W(kv_b), brows(w.q_lat, T));
            RAD_ISSUE_N(c, op_attn, T, brows(w.q_lat, T), brows(w.q_rope, T), kv_cache(kv, layer),
                        praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch),
                        praw(kb->seqused, RAD_I32, S), praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(w.gate, T), brows(w.attn, T));
            RAD_ISSUE_N(c, op_expand, T, brows(w.attn, T), RAD_W(kv_b), brows(w.value.x, T));
        }
        value_quant.step(c, T);
        output.step(c, w.value, w.out, T);
        if (op_pf && batch->phase == RAD_PHASE_DECODE) prefetch_beside(c, op_pf, pf_w, T);
        if (op_ar && !skip_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }
};

struct Layer {
    bool mla = false, dense = false;
    rad_weight gain = 0;
    NormQuant norm{};
    LingKda kda{};
    LingMla attn{};
    rad_op op_add = 0;
    MlpQ mlp{};
    MoeQ moe{};
};

/* Native Ling-3.3 DSpark MLA/MoE drafter (LingV3ForCausalLMDSparkMLA):
 * taps trunk post-residual states at `target_layer_ids` ([55, 63, 71]), projects into 3 MLA+MoE
 * stages using a replicated BF16 sliding-window cache (window=2048, anchor=1 non-causal block
 * attention), shares trunk `token_embd`/`output.weight`, and runs the full-vocabulary Markov walk
 * via `dspark_walk_step` (with `row_topk` + `dflash_select` / `dflash_markov_greedy_f32` fallback
 * when `dspark_walk_step` is unavailable, e.g. on `libref`). */
struct DsparkCfg {
    bool present = false;
    int64_t n_stage = 0, block = 0, mask_token = -1, rank = 0, swa_window = 0;
    int64_t n_expert = 0, top_k = 0, heads = 0, q_lora = 0, latent = 0, nope = 0, rope = 0,
            v_dim = 0;
    std::vector<int> taps;
};

struct DsparkStage {
    int layer = 0;
    int64_t heads = 0, qw = 0, cw = 0;
    rad_weight attn_gain = 0, qa_gain = 0, kv_gain = 0, kv_b = 0;
    NormQuant norm{};
    NormQuantPair qa_norm{};
    LinearQ q_a_proj{}, q_rope_proj{}, q_nope_proj{}, kv_a{}, g_proj{}, output{};
    QuantAct value_quant{}, qa_quant{};
    rad_op op_qa_norm = 0, op_kv_norm = 0, op_q_rope = 0, op_k_rope = 0, op_store = 0,
           op_absorb = 0, op_attn = 0, op_expand = 0, op_ar = 0, op_add = 0;
    /* Context-pass ops sized to ctx_tok = min(max_tok, kScratchRows). */
    rad_op op_ctx_kv_a = 0, op_ctx_kv_norm = 0, op_ctx_k_rope = 0, op_ctx_store = 0;
    MoeQ moe{};
};

struct DsparkModel {
    bool on = false;
    DsparkCfg cfg{};
    int64_t Q = 0, ctx_tok = 0, cand = 32;
    rad_kvgroup kv = 0;
    /* Persistent trunk tap capture buffer: [T, nt * E] bf16. */
    rad_buf taps_buf = 0;
    rad_op op_tap_copy = 0;
    /* Context-pass scratch (<= kScratchRows). */
    rad_buf ctx = 0, ctx_n = 0, ctx_row = 0;
    LinearQ target_proj{};
    rad_weight target_norm = 0, final_norm = 0, mk1 = 0, mk2 = 0;
    rad_op op_ctx_norm = 0;
    /* Query-pass buffers (sized to Q). */
    rad_buf x = 0, y = 0, fin = 0, rows = 0, logits = 0, tokens = 0;
    ActQ act{}, qa{}, value{};
    rad_buf q_rope = 0, q_nope = 0, row = 0, q_lat = 0, gate = 0, attn = 0;
    MoeQ::Wire mw{};
    rad_op op_embed = 0, op_embed_ar = 0, op_norm = 0, op_gather = 0, op_head = 0,
           op_shared_one = 0;
    /* Full-vocabulary Markov walk (dspark_walk_step on libr4d; dflash_markov_greedy_f32 on
     * single-rank host; row_topk + dflash_select fallback otherwise). */
    rad_buf wkeys = 0, wgath = 0, wts = 0, wtt = 0;
    rad_op op_wfill = 0, op_wag = 0, op_wmarkov = 0;
    std::vector<rad_op> op_wstep;
    rad_buf cand_ = 0, unary = 0, pairs = 0, gath = 0;
    rad_op op_topk = 0, op_pgather = 0, op_merge = 0, op_select = 0;
    std::vector<DsparkStage> st;
};

struct Model {
    Names nm{};
    Geom g{};
    Shape s{};
    /* Whether layer 0's probe found a rotated-int8 trunk, and its activation scale group: see
     * rad_linear.h's trunk_rotation. `norm_fed`: the block norms write those codes themselves
     * (rmsnorm_had_quant_i8g is served). */
    bool trunk_rot = false, norm_fed = false, fold_ar = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    std::vector<Layer> layers;
    rad_kvgroup latent = 0, state = 0, conv = 0, dsa_index = 0, dsa_tail = 0;
    uint32_t state_dtype = RAD_F32;
    rad_buf x = 0, y = 0, final_hidden = 0, logit_input = 0, logits = 0;
    ActQ act{};
    LingKda::Wire kw{};
    LingMla::Wire aw{};
    CsaWire cw_idx{};
    MlpQ::Wire dw{};
    MoeQ::Wire mw{};
    rad_weight token = 0, head = 0, final_gain = 0;
    rad_op embed = 0, embed_ar = 0, norm = 0, gather = 0, head_op = 0, op_shared_one = 0;
    /* The draft head and its layer, declared only when the deployment speculates. */
    bool have_mtp = false;
    bool mtp_fold_moe = false;
    GlmMtp mtp{};
    Layer draft{};
    DsparkModel dsp{};
    /* Transient device tuple array + pinned host ring for tiled prefill (max_tok > 8192). */
    static constexpr int kTileSlots = 8;
    static constexpr int kTileStride = (TilePlan::kMaxEntries * 2 + TilePlan::kMaxCsaCu) * 4;
    int64_t dense_tok = 0, shexp_tok = 0, mla_tok = 0;
    rad_buf b_tile_i32 = 0, b_mrope_i32 = 0;
    int32_t* tile_i32_h = nullptr;
    bool tile_i32_tried = false;
    uint32_t tile_ring = 0;
    /* Vision tower and scattered embedding rows when media is enabled. */
    bool media = false;
    VisionTower vit{};
    MediaRows mrows{};
};

static Model g_model[MAX_SLOTS];

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    return rad_meta_geti(m, key, fallback);
}

static std::vector<double> cfg_list(const RadModelMeta* m, const char* key) {
    std::vector<double> v;
    for_each_token(rad_meta_gets(m, key, ""), [&](const char* t, size_t) {
        v.push_back(std::strtod(t, nullptr));
        return true;
    });
    return v;
}

static int read_dspark_cfg(const RadModelMeta* meta, const Shape& s, DsparkCfg& d) {
    d = DsparkCfg{};
    const int64_t blk = cfg(meta, "draft.dspark_config.block_size", 0);
    if (blk <= 0) return RAD_OK;
    const char* archs = rad_meta_gets(meta, "draft.dspark_config.architectures", "");
    if (!std::strstr(archs, "LingV3ForCausalLMDSparkMLA")) {
        fprintf(stderr, "radiance: bailing_hybrid: draft.dspark_config.architectures='%s' is not "
                        "LingV3ForCausalLMDSparkMLA\n", archs);
        return RAD_E_UNSUPPORTED;
    }
    d.present = true;
    d.block = blk;
    d.n_stage = cfg(meta, "draft.dspark_config.num_hidden_layers", 0);
    d.mask_token = cfg(meta, "draft.dspark_config.mask_token_id", -1);
    d.rank = cfg(meta, "draft.dspark_config.markov_rank", 0);
    d.swa_window = cfg(meta, "draft.dspark_config.swa_window_size", 0);
    d.n_expert = cfg(meta, "draft.dspark_config.num_experts", 0);
    d.top_k = cfg(meta, "draft.dspark_config.num_experts_per_tok", 0);
    d.heads = cfg(meta, "draft.dspark_config.num_attention_heads", s.heads);
    d.q_lora = cfg(meta, "draft.dspark_config.q_lora_rank", s.q_lora);
    d.latent = cfg(meta, "draft.dspark_config.kv_lora_rank", s.latent);
    d.nope = cfg(meta, "draft.dspark_config.qk_nope_head_dim", s.nope);
    d.rope = cfg(meta, "draft.dspark_config.qk_rope_head_dim", s.rope);
    d.v_dim = cfg(meta, "draft.dspark_config.v_head_dim", s.v_dim);
    for (double v : cfg_list(meta, "draft.dspark_config.target_layer_ids"))
        d.taps.push_back((int)std::llround(v));
    std::sort(d.taps.begin(), d.taps.end());
    d.taps.erase(std::unique(d.taps.begin(), d.taps.end()), d.taps.end());
    bool ok = d.n_stage > 0 && d.block >= 2 && d.mask_token >= 0 && d.rank > 0 &&
              (d.rank % 32) == 0 && d.rank <= 512 && d.swa_window > 0 && !d.taps.empty() &&
              d.n_expert > 0 && d.top_k > 0 && d.top_k <= d.n_expert && d.heads > 0 &&
              d.latent == 512 && d.nope > 0 && d.nope == d.v_dim && d.rope > 0 && !(d.rope & 1);
    for (int t : d.taps) ok = ok && t >= 0 && t < s.n_layer;
    if (!ok) {
        fprintf(stderr, "radiance: bailing_hybrid: invalid draft.dspark_config (stages=%lld, "
                        "block=%lld, mask=%lld, rank=%lld, swa=%lld, taps=%zu, experts=%lld "
                        "top-%lld)\n",
                (long long)d.n_stage, (long long)d.block, (long long)d.mask_token,
                (long long)d.rank, (long long)d.swa_window, d.taps.size(),
                (long long)d.n_expert, (long long)d.top_k);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare_dspark(RadBuilder* b, Model& m, const RadBuildCtx* ctx,
                          const MoeQ::Config& base_mc, int64_t shared_g8) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    auto& d = m.dsp;
    const auto& dc = d.cfg;
    const int64_t T = g.max_tok, E = g.n_embd;
    const int64_t H = dc.heads / g.world, qw = dc.nope + dc.rope, cw = dc.latent + dc.rope;
    const int64_t nt = (int64_t)dc.taps.size();
    d.Q = std::min<int64_t>(g.max_seqs * dc.block, T);
    d.ctx_tok = std::min<int64_t>(T, LingMla::kScratchRows);
    const int64_t Q = d.Q, CT = d.ctx_tok;
    if (Q < dc.block) {
        fprintf(stderr, "radiance: bailing_hybrid: DSpark block is %lld rows and max_tok is %lld\n",
                (long long)dc.block, (long long)T);
        return RAD_E_UNSUPPORTED;
    }
    if (dc.heads % g.world || dc.mask_token >= g.n_vocab_all) {
        fprintf(stderr, "radiance: bailing_hybrid: DSpark heads %lld or mask_token %lld invalid "
                        "for TP%d / vocab %lld\n",
                (long long)dc.heads, (long long)dc.mask_token, g.world, (long long)g.n_vocab_all);
        return RAD_E_UNSUPPORTED;
    }
    const bool rot = m.trunk_rot;
    const int64_t g8 = m.trunk_g8;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape, uint32_t flags = 0) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape, flags);
    };
    auto i8_pair = [&](ActQ& a, const char* n, int64_t width, int64_t rows, bool fed,
                       int64_t grp_sz = 0) -> int {
        RAD_ARCH_TRY(a.declare_qs(b, nm, g, n, width, rows, true, false, grp_sz ? grp_sz : g8));
        a.q8_fed = a.q8_rot = fed;
        return RAD_OK;
    };

    /* Context-pass scratch and persistent taps buffer (declared right before use, except
     * taps_buf which is persistent across trunk step -> context pass). */
    d.ctx = bf("dspark_ctx", { CT, E });
    d.ctx_n = bf("dspark_ctx_normed", { CT, E });
    d.ctx_row = bf("dspark_ctx_row", { CT, cw });
    if (!d.taps_buf || !d.ctx || !d.ctx_n || !d.ctx_row) return RAD_E_INVAL;

    /* Query-pass buffers (sized to Q <= 10). */
    d.x = bf("dspark_x", { Q, E });
    d.y = bf("dspark_y", { Q, E });
    d.act.x = bf("dspark_normed", { Q, E });
    if (rot) {
        RAD_ARCH_TRY(d.act.declare_qs(b, nm, g, "dspark_normed", E, Q, true, !m.norm_fed, g8));
        d.act.q8_fed = d.act.q8_rot = m.norm_fed;
    } else {
        RAD_ARCH_TRY(d.act.declare_qs(b, nm, g, "dspark_normed", E, Q));
    }
    d.q_rope = bf("dspark_q_rope", { Q, H * dc.rope });
    d.q_nope = bf("dspark_q_nope", { Q, H * dc.nope });
    d.row = bf("dspark_row", { Q, cw });
    d.q_lat = bf("dspark_q_lat", { Q, H * dc.latent });
    d.gate = bf("dspark_gate", { Q, H });
    d.attn = bf("dspark_attn_lat", { Q, H * dc.latent });
    d.qa.x = bf("dspark_q_a", { Q, dc.q_lora });
    if (rot) RAD_ARCH_TRY(i8_pair(d.qa, "dspark_q_a", dc.q_lora, Q, false));
    else     RAD_ARCH_TRY(d.qa.declare_qs(b, nm, g, "dspark_q_a", dc.q_lora, Q));
    d.value.x = bf("dspark_value", { Q, H * dc.v_dim });
    if (rot) RAD_ARCH_TRY(i8_pair(d.value, "dspark_value", H * dc.v_dim, Q, true));
    else     RAD_ARCH_TRY(d.value.declare_qs(b, nm, g, "dspark_value", H * dc.v_dim, Q));

    /* Dedicated MoE buffers for the draft (128 experts, top-4, Q rows). */
    MoeQ::Config dmc = base_mc;
    dmc.n_expert = dmc.n_expert_all = dc.n_expert;
    dmc.top_k = dc.top_k;
    dmc.rows = Q;
    dmc.swiglu_limit = 0;
    dmc.shared_swiglu_limit = 0;
    dmc.shared_one_external = 1;
    dmc.calib = 0;
    dmc.probed_expert = (int64_t)g.rank * (dc.n_expert / g.world);
    if (g.world > 1 && dmc.expert_bf16) {
        int64_t per = 0;
        RAD_ARCH_TRY(divide_or_fail(dc.n_expert, g.world, "dspark num_experts", &per));
        dmc.n_expert = per;
        dmc.expert_base = (int64_t)g.rank * per;
        dmc.n_ff_exp = s.ff_exp;
        for (int q = 0; q < 4; ++q) dmc.ff_lo4[q] = dmc.ff_hi4[q] = 0;
    } else {
        dmc.expert_base = 0;
    }
    auto& mw = d.mw;
    mw.x = d.x;
    mw.h = d.act;
    mw.logits = decl_b(b, nm.f("dspark_router_logits"), RAD_F32, { Q, dmc.n_expert_all });
    mw.ids = decl_b(b, nm.f("dspark_expert_ids"), RAD_I32, { Q, dmc.top_k });
    mw.ew = decl_b(b, nm.f("dspark_expert_weights"), RAD_F32, { Q, dmc.top_k });
    mw.eoff = decl_b(b, nm.f("dspark_expert_offsets"), RAD_I32, { dmc.n_expert + 1 });
    mw.ecnt = decl_b(b, nm.f("dspark_expert_counts"), RAD_I32, { dmc.n_expert }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("dspark_expert_sorted"), RAD_I32, { Q * dmc.top_k });
    mw.egu = bf("dspark_expert_gate_up", { Q * dmc.top_k, 2 * dmc.n_ff_exp });
    mw.eff.x = bf("dspark_expert_ff", { Q * dmc.top_k, dmc.n_ff_exp });
    if (rot) {
        RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "dspark_expert_ff", dmc.n_ff_exp,
                                       Q * dmc.top_k, true, false, RAD_SCALE_GROUP));
        mw.eff.q8_fed = mw.eff.q8_rot = true;
        if (!m.norm_fed) {
            RAD_ARCH_TRY(mw.hr.declare_qs(b, nm, g, "dspark_normed_rot", E, Q, true, false,
                                          RAD_SCALE_GROUP));
            mw.hr.q8_fed = mw.hr.q8_rot = true;
        }
    } else {
        RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "dspark_expert_ff", dmc.n_ff_exp, Q * dmc.top_k));
        if (dmc.expert_rot) {
            mw.hr.q = decl_b(b, nm.f("dspark_normed_rot.q"), RAD_F8E4M3, { Q, E });
            mw.hr.s = decl_b(b, nm.f("dspark_normed_rot.s"), RAD_F32, { Q, E / RAD_SCALE_GROUP });
            if (!mw.hr.q || !mw.hr.s) return RAD_E_INVAL;
        }
    }
    mw.edn = bf("dspark_expert_down", { Q * dmc.top_k, E });
    if (dmc.n_ff_shared > 0) {
        mw.sgu = bf("dspark_shared_gate_up", { Q, 2 * dmc.n_ff_shared });
        mw.sff.x = bf("dspark_shared_ff", { Q, dmc.n_ff_shared });
        if (rot)
            RAD_ARCH_TRY(mw.sff.declare_pair(b, nm, g, "dspark_shared_ff", dmc.n_ff_shared, Q,
                                             true, shared_g8, "gated_had_quant_i8g"));
        else
            RAD_ARCH_TRY(mw.sff.declare_qs(b, nm, g, "dspark_shared_ff", dmc.n_ff_shared, Q));
        mw.sout = bf("dspark_shared_out", { Q, E });
        mw.sgate = bf("dspark_shared_one", { Q, 1 }, RAD_BUF_PERSIST);
    }
    d.fin = bf("dspark_final", { Q, E });
    d.rows = bf("dspark_head_in", { Q, E });
    d.logits = decl_b(b, nm.f("dspark_logits"), RAD_F32, { Q, g.n_vocab });
    d.tokens = decl_b(b, nm.f("dspark_tokens"), RAD_I32, { g.max_seqs, dc.block });
    if (!d.x || !d.y || !d.fin || !d.rows || !d.logits || !d.tokens) return RAD_E_INVAL;

    /* Model-scope weights. */
    const auto mg = grp_model();
    Geom bg = g;
    bg.w_bf16 = true;
    ActQ taps_in{};
    taps_in.x = d.taps_buf;
    RAD_ARCH_TRY(d.target_proj.declare(b, nm, bg, nm.f("dspark.target_proj"), E, nt * E,
                                       RAD_SHARD_NONE, mg,
                                       { nm.ckpt("draft.dspark.target_proj.weight") }, taps_in,
                                       d.ctx));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.target_norm.weight"),
                          nm.ckpt("draft.dspark.target_norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.final_norm.weight"),
                          nm.ckpt("draft.dspark.final_layernorm.weight")));
    /* markov_w1 is already [V, rank] in Ling-3.3-flash-dspark (no transpose!). */
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.markov_w1.weight"),
                          nm.ckpt("draft.dspark.markov_head.markov_w1.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.markov_w2.weight"),
                          nm.ckpt("draft.dspark.markov_head.markov_w2.weight")));
    d.target_norm = decl_w(b, nm.f("dspark.target_norm.weight"), RAD_F32, { E },
                           RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
    d.final_norm = decl_w(b, nm.f("dspark.final_norm.weight"), RAD_F32, { E },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
    d.mk1 = decl_w(b, nm.f("dspark.markov_w1.weight"), RAD_BF16, { g.n_vocab_all, dc.rank },
                   RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mg);
    d.mk2 = decl_w(b, nm.f("dspark.markov_w2.weight"), RAD_BF16, { g.n_vocab, dc.rank },
                   RAD_ACCESS_VOCAB, RAD_SHARD_ROW, mg);
    d.op_ctx_norm = rw(b,
                       RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, CT), RAD_INT("n", E),
                                         RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(d.target_norm)),
                       { d.ctx }, { d.ctx_n });
    if (!d.target_norm || !d.final_norm || !d.mk1 || !d.mk2 || !d.op_ctx_norm) return RAD_E_INVAL;

    /* Replicated sliding-window KV group for the 3 draft stages (i8 when trunk KV is i8, else
     * bf16). cw/2=288 -> 580 B/tok for RAD_I8 (576 codes + 4 B f16 scales), 1152 B/tok for BF16. */
    const bool dsp_i8 = g.kv_dtype && std::strcmp(g.kv_dtype, "i8") == 0;
    {
        RadKVGroupDecl kd{};
        kd.kind = RAD_KV_WINDOW;
        kd.dtype = dsp_i8 ? RAD_I8 : RAD_BF16;
        kd.n_head_kv = 1;
        kd.head_dim = cw / 2;
        kd.window = dc.swa_window + dc.block + g.max_spec;
        d.kv = rad_decl_kv_group(b, nm.f("kv_dspark"), &kd);
        if (!d.kv) return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_kv_group_replicated(b, d.kv));
    }

    if (dmc.n_ff_shared > 0 && mw.sgate) {
        d.op_shared_one = rw(b,
                             RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", 1),
                                               RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                                    RAD_NOWEIGHTS),
                             {}, { mw.sgate });
        if (!d.op_shared_one) return RAD_E_INVAL;
    }

    /* Per-stage weights and ops (layers s.n_layer .. s.n_layer + n_stage - 1). */
    Geom dg = g;
    dg.max_tok = Q;
    d.st.resize((size_t)dc.n_stage);
    for (int si = 0; si < (int)dc.n_stage; ++si) {
        DsparkStage& st = d.st[(size_t)si];
        const int l = (int)s.n_layer + si;
        st.layer = l;
        st.heads = H;
        st.qw = qw;
        st.cw = cw;
        const auto grp = grp_layer(l);
        const char* pre = nm.ckpt("draft.dspark.layers.%d", si);
        const char* ap = nm.ckpt("%s.attention", pre);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, d.kv));

        /* Context-pass key projection uses ctx_n (BF16). */
        const char* nn = nm.f("blk.%d.attn_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.input_layernorm.weight", pre)));
        st.attn_gain = decl_w(b, nn, RAD_F32, { E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        if (!st.attn_gain) return RAD_E_INVAL;
        RAD_ARCH_TRY(st.norm.declare(b, dg, st.attn_gain, d.x, d.act, E));

        const char* qsrc = nm.ckpt("%s.q_b_proj.weight", ap);
        auto part = [&](const char* name, int64_t off, int64_t width) -> int {
            for (int64_t h0 = 0; h0 < dc.heads; h0 += 8) {
                RadNameMap mm = map_base(name, RAD_MAP_ROWS);
                for (int64_t h = h0; h < std::min(h0 + 8, dc.heads); ++h) {
                    mm.src[mm.n_src] = qsrc;
                    mm.src_index[mm.n_src] = (int)(h * qw + off);
                    mm.src_rows[mm.n_src] = width;
                    ++mm.n_src;
                }
                RAD_ARCH_TRY(rad_decl_name_map(b, &mm));
            }
            return RAD_OK;
        };
        RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_rope.weight", l), dc.nope, dc.rope));
        RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_nope.weight", l), 0, dc.nope));
        RAD_ARCH_TRY(st.q_a_proj.declare(b, nm, dg, nm.f("blk.%d.attn_q_a", l), dc.q_lora, E,
                                         RAD_SHARD_NONE, grp,
                                         { nm.ckpt("%s.q_a_proj.weight", ap) }, d.act, d.qa.x));
        const char* qan = nm.f("blk.%d.attn_q_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, qan, nm.ckpt("%s.q_a_layernorm.weight", ap)));
        st.qa_gain = decl_w(b, qan, RAD_F32, { dc.q_lora }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp);
        if (!st.qa_gain) return RAD_E_INVAL;
        RadEncoding qenc{};
        const bool qb_w8h =
            d.qa.q8 && d.qa.s8 &&
            weight_enc(b, nm.f("blk.%d.attn_q_nope.weight", l), &qenc) &&
            linear_is_w8h(qenc) && linear_w8h_group(qenc) == d.qa.g8 &&
            (dc.q_lora % d.qa.g8 == 0) &&
            rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
        if (qb_w8h) {
            d.qa.q8_fed = d.qa.q8_rot = true;
            RAD_ARCH_TRY(st.qa_norm.declare(b, dg, st.qa_gain, d.qa.x, d.qa, dc.q_lora));
        } else {
            st.op_qa_norm = rw(b,
                               RAD_OP(b, "rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", dc.q_lora),
                                                 RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(st.qa_gain)),
                               { d.qa.x }, { d.qa.x });
            if (!st.op_qa_norm) return RAD_E_INVAL;
        }
        st.q_rope_proj.mapped = st.q_nope_proj.mapped = true;
        RAD_ARCH_TRY(st.q_rope_proj.declare(b, nm, dg, nm.f("blk.%d.attn_q_rope", l), H * dc.rope,
                                            dc.q_lora, RAD_SHARD_ROW, grp, { qsrc }, d.qa,
                                            d.q_rope));
        RAD_ARCH_TRY(st.q_nope_proj.declare(b, nm, dg, nm.f("blk.%d.attn_q_nope", l), H * dc.nope,
                                            dc.q_lora, RAD_SHARD_ROW, grp, { qsrc }, d.qa,
                                            d.q_nope));
        if (!st.q_nope_proj.reads_x && !d.qa.q8)
            RAD_ARCH_TRY(st.qa_quant.declare(b, dg, d.qa, dc.q_lora));

        RAD_ARCH_TRY(st.kv_a.declare(b, nm, dg, nm.f("blk.%d.attn_kv_a", l), cw, E, RAD_SHARD_NONE,
                                     grp, { nm.ckpt("%s.kv_a_proj_with_mqa.weight", ap) },
                                     d.act, d.row));
        const char* kvn = nm.f("blk.%d.attn_kv_a_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, kvn, nm.ckpt("%s.kv_a_layernorm.weight", ap)));
        st.kv_gain = decl_w(b, kvn, RAD_F32, { dc.latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp);
        if (!st.kv_gain) return RAD_E_INVAL;
        st.op_kv_norm = rw(b,
                           RAD_OP(b, "rmsnorm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", dc.latent),
                                             RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                  RAD_WEIGHTS(st.kv_gain)),
                           { d.row }, { d.row });
        st.op_q_rope = rw(b, decl_rope(b, g, Q, dc.rope, H, 0, dc.rope, "gptj"),
                          { d.q_rope }, { d.q_rope });
        st.op_k_rope = rw(b, decl_rope(b, g, Q, dc.rope, 1, 0, dc.rope, "gptj"),
                          { d.row }, { d.row });
        st.op_store = rw(b,
                         RAD_OP(b, "kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("head_dim", cw / 2),
                                           RAD_INT("n_head_kv", 1),
                                           RAD_INT("block_size", LingMla::kBlock),
                                           RAD_STR("kv_dtype", dsp_i8 ? "i8" : "bf16")),
                                RAD_NOWEIGHTS),
                         { d.row }, {});
        st.op_ctx_kv_a = rw(b,
                            RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, CT), RAD_INT("N", cw),
                                              RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(st.kv_a.w)),
                            { d.ctx_n }, { d.ctx_row });
        st.op_ctx_kv_norm = rw(b,
                               RAD_OP(b, "rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, CT), RAD_INT("n", dc.latent),
                                                 RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(st.kv_gain)),
                               { d.ctx_row }, { d.ctx_row });
        st.op_ctx_k_rope = rw(b, decl_rope(b, g, CT, dc.rope, 1, 0, dc.rope, "gptj"),
                              { d.ctx_row }, { d.ctx_row });
        st.op_ctx_store = rw(b,
                             RAD_OP(b, "kv_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, CT), RAD_INT("head_dim", cw / 2),
                                               RAD_INT("n_head_kv", 1),
                                               RAD_INT("block_size", LingMla::kBlock),
                                               RAD_STR("kv_dtype", dsp_i8 ? "i8" : "bf16")),
                                    RAD_NOWEIGHTS),
                             { d.ctx_row }, {});
        const char* kbn = nm.f("blk.%d.attn_kv_b.weight", l);
        RAD_ARCH_TRY(map_copy(b, kbn, nm.ckpt("%s.kv_b_proj.weight", ap)));
        st.kv_b = decl_w(b, kbn, RAD_BF16, { H * (dc.nope + dc.v_dim), dc.latent },
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
        if (!st.op_kv_norm || !st.op_q_rope || !st.op_k_rope || !st.op_store ||
            !st.op_ctx_kv_a || !st.op_ctx_kv_norm || !st.op_ctx_k_rope || !st.op_ctx_store ||
            !st.kv_b)
            return RAD_E_INVAL;
        if (rad_kv_block_size(b, d.kv) != LingMla::kBlock) {
            fprintf(stderr, "radiance: bailing_hybrid: DSpark KV block size != %lld\n",
                    (long long)LingMla::kBlock);
            return RAD_E_INVAL;
        }
        st.op_absorb = rw(b,
                          RAD_OP(b, "mla_project",
                                 RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("heads", H),
                                            RAD_INT("head_dim", dc.nope),
                                            RAD_INT("latent_dim", dc.latent),
                                            RAD_STR("mode", "absorb"), RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(st.kv_b)),
                          { d.q_nope }, { d.q_lat });
        RAD_ARCH_TRY(st.g_proj.declare(b, nm, dg, nm.f("blk.%d.attn_head_gate", l), H, E,
                                       RAD_SHARD_ROW, grp, { nm.ckpt("%s.g_proj.weight", ap) },
                                       d.act, d.gate));
        st.op_attn = rw(
            b,
            dsp_i8 ? RAD_OP(b, "mla_attn_paged",
                            RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("heads", H),
                                       RAD_INT("latent_dim", dc.latent),
                                       RAD_INT("rope_dim", dc.rope),
                                       RAD_INT("block_size", LingMla::kBlock),
                                       RAD_INT("window", dc.swa_window),
                                       RAD_INT("anchor", 1),
                                       RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                       RAD_STR("dtype", "bf16"),
                                       RAD_STR("kv_dtype", "i8")),
                            RAD_NOWEIGHTS)
                   : RAD_OP(b, "mla_attn_paged",
                            RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("heads", H),
                                       RAD_INT("latent_dim", dc.latent),
                                       RAD_INT("rope_dim", dc.rope),
                                       RAD_INT("block_size", LingMla::kBlock),
                                       RAD_INT("window", dc.swa_window),
                                       RAD_INT("anchor", 1),
                                       RAD_F64("scale", 1.0 / std::sqrt((double)qw)),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
            { d.q_lat, d.q_rope, d.gate }, { d.attn });
        st.op_expand = rw(b,
                          RAD_OP(b, "mla_project",
                                 RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("heads", H),
                                            RAD_INT("head_dim", dc.v_dim),
                                            RAD_INT("latent_dim", dc.latent),
                                            RAD_STR("mode", "expand"), RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(st.kv_b)),
                          { d.attn }, { d.value.x });
        if (!st.op_absorb || !st.op_attn || !st.op_expand) return RAD_E_INVAL;
        const char* on = nm.f("blk.%d.attn_output", l);
        RAD_ARCH_TRY(st.output.probe(b, nm, dg, on, { nm.ckpt("%s.dense.weight", ap) }));
        if (d.value.q8_fed ? st.output.probed_i8 : !st.output.reads_x)
            RAD_ARCH_TRY(st.value_quant.declare(b, dg, d.value, H * dc.v_dim));
        RAD_ARCH_TRY(st.output.declare(b, nm, dg, on, E, H * dc.v_dim, RAD_SHARD_COL, grp,
                                       { nm.ckpt("%s.dense.weight", ap) }, d.value, d.y));
        st.op_ar = GlmTp::reduce(b, dg, d.y);
        st.op_add = rw(b,
                       RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", E),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { d.x, d.y }, { d.x });
        if ((g.world > 1 && !st.op_ar) || !st.op_add) return RAD_E_INVAL;

        MoeQ::Src ms{};
        ms.cfg = dmc;
        ms.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
        ms.router = nm.ckpt("%s.mlp.gate.weight", pre);
        ms.router_bias = nm.ckpt("%s.mlp.gate.expert_bias", pre);
        ms.experts = nm.ckpt("%s.mlp.experts", pre);
        ms.shared = nm.ckpt("%s.mlp.shared_experts", pre);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &ms.cfg));
        RAD_ARCH_TRY(st.moe.declare(b, nm, dg, l, d.mw, ms, false, true));
    }
    /* Keep transient dspark_taps live through the final context-pass store so multi-chunk
     * context passes (T > kScratchRows) never alias dspark_ctx / dspark_ctx_normed / dspark_ctx_row
     * onto unconsumed tap rows. */
    RAD_ARCH_TRY(rad_op_reads(b, d.st.back().op_ctx_store, &d.taps_buf, 1));

    /* Final norm, gather, shared lm_head. */
    d.op_embed = rw(b,
                    RAD_OP(b, "embed_lookup",
                           RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n_embd", E),
                                      RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                      RAD_INT("vocab_offset", g.vocab_off)),
                           RAD_WEIGHTS(m.token)),
                    {}, { d.x });
    d.op_embed_ar = GlmTp::reduce(b, dg, d.x, true);
    d.op_norm = rw(b,
                   RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", E),
                                     RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(d.final_norm)),
                   { d.x }, { d.fin });
    d.op_gather = rw(b,
                     RAD_OP(b, "gather_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n", E),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     { d.fin }, { d.rows });
    d.op_head = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("n_vocab", g.n_vocab),
                                     RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { d.rows }, { d.logits });
    if (!d.op_embed || (g.world > 1 && !d.op_embed_ar) || !d.op_norm || !d.op_gather || !d.op_head)
        return RAD_E_INVAL;

    /* Markov walk: prefer full-vocabulary `dspark_walk_step` (TP) or `dflash_markov_greedy_f32`
     * (single-rank), falling back to `row_topk` + `dflash_select`. */
    const int64_t S = g.max_seqs;
    bool use_walk = false;
    if (g.world > 1 && rad_op_declared(b, "dspark_walk_step")) {
        const int64_t KR = dc.block * S;
        d.wkeys = decl_b(b, nm.f("dspark_walk_keys"), RAD_F32, { KR, 4 });
        d.wgath = decl_b(b, nm.f("dspark_walk_keys_all"), RAD_F32, { KR, 4 * g.world });
        d.op_wfill = rw(b,
                        RAD_OP(b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, KR), RAD_INT("n", 4),
                                          RAD_STR("dtype", "f32"), RAD_F64("value", 0.0)),
                               RAD_NOWEIGHTS),
                        {}, { d.wkeys });
        d.op_wag = rw(b,
                      RAD_OP(b, "all_gather",
                             RAD_PARAMS(RAD_INT("world_size", g.world), RAD_INT("numel", S * 4),
                                        RAD_STR("dtype", "f32"), RAD_INT("row", 4)),
                             RAD_NOWEIGHTS),
                      { d.wkeys }, { d.wgath });
        use_walk = d.wkeys && d.wgath && d.op_wfill && d.op_wag &&
                   rad_op_resolved(b, d.op_wfill) && rad_op_resolved(b, d.op_wag);
        d.op_wstep.resize((size_t)dc.block + 1, 0);
        for (int64_t l = 0; l <= dc.block && use_walk; ++l) {
            const rad_op wop = RAD_OP(
                b, "dspark_walk_step",
                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("step", l), RAD_INT("steps", dc.block),
                           RAD_INT("rank", dc.rank), RAD_INT("n_vocab", g.n_vocab_all),
                           RAD_INT("N", g.n_vocab), RAD_INT("vocab_off", g.vocab_off),
                           RAD_INT("world", g.world), RAD_INT("anchor_stride", dc.block),
                           RAD_STR("dtype", "f32"), RAD_INT("form", 0),
                           RAD_INT("succ_sharded", 1)),
                RAD_WEIGHTS(d.mk1, d.mk2));
            d.op_wstep[(size_t)l] = rw(b, wop, { d.logits, d.wgath, d.wkeys }, { d.wkeys, d.tokens });
            use_walk = d.op_wstep[(size_t)l] && rad_op_resolved(b, d.op_wstep[(size_t)l]);
        }
        if (!use_walk) {
            d.op_wfill = d.op_wag = 0;
            d.op_wstep.clear();
        }
    } else if (g.world == 1 && rad_op_declared(b, "dflash_markov_greedy_f32")) {
        const int64_t tiles = (g.n_vocab_all + 63) / 64;
        d.wts = decl_b(b, nm.f("dspark_walk_tile_scores"), RAD_F32, { S, tiles });
        d.wtt = decl_b(b, nm.f("dspark_walk_tile_tokens"), RAD_I32, { S, tiles });
        d.op_wmarkov = rw(b,
                          RAD_OP(b, "dflash_markov_greedy_f32",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("steps", dc.block),
                                            RAD_INT("rank", dc.rank),
                                            RAD_INT("n_vocab", g.n_vocab_all),
                                            RAD_INT("anchor_stride", dc.block),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_WEIGHTS(d.mk1, d.mk2)),
                          { d.logits }, { d.wts, d.wtt, d.tokens });
        use_walk = d.wts && d.wtt && d.op_wmarkov && rad_op_resolved(b, d.op_wmarkov);
        if (!use_walk) d.op_wmarkov = 0;
    }
    if (!use_walk) {
        const int64_t R = d.cand;
        d.cand_ = decl_b(b, nm.f("dspark_cand"), RAD_I32, { Q, R });
        d.unary = decl_b(b, nm.f("dspark_unary"), RAD_F32, { Q, R });
        if (g.world > 1) {
            d.pairs = decl_b(b, nm.f("dspark_pairs"), RAD_F32, { Q, R, 2 });
            d.gath = decl_b(b, nm.f("dspark_pairs_all"), RAD_F32, { Q, (int64_t)g.world * R, 2 });
            d.op_topk = rw(b,
                           RAD_OP(b, "row_topk",
                                  RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab),
                                             RAD_INT("R", R), RAD_INT("vocab_off", g.vocab_off),
                                             RAD_STR("dtype", "f32")),
                                  RAD_NOWEIGHTS),
                           { d.logits }, { d.cand_, d.unary, d.pairs });
            d.op_pgather = rw(b,
                              RAD_OP(b, "all_gather",
                                     RAD_PARAMS(RAD_INT("world_size", g.world),
                                                RAD_INT("numel", Q * R * 2),
                                                RAD_STR("dtype", "f32"), RAD_INT("row", R * 2)),
                                     RAD_NOWEIGHTS),
                              { d.pairs }, { d.gath });
            d.op_merge = rw(b,
                            RAD_OP(b, "row_topk_merge",
                                   RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("R", R),
                                              RAD_INT("world_size", g.world),
                                              RAD_STR("dtype", "f32")),
                                   RAD_NOWEIGHTS),
                            { d.gath }, { d.cand_, d.unary });
            if (!d.op_pgather || !d.op_merge) return RAD_E_INVAL;
        } else {
            d.op_topk = rw(b,
                           RAD_OP(b, "row_topk",
                                  RAD_PARAMS(RAD_RANGE("M", 1, Q), RAD_INT("N", g.n_vocab),
                                             RAD_INT("R", R), RAD_STR("dtype", "f32")),
                                  RAD_NOWEIGHTS),
                           { d.logits }, { d.cand_, d.unary });
        }
        d.op_select = rw(b,
                         RAD_OP(b, "dflash_select",
                                RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("steps", dc.block),
                                           RAD_INT("top_k", R), RAD_INT("rank", dc.rank),
                                           RAD_INT("n_vocab", g.n_vocab_all),
                                           RAD_INT("anchor_stride", dc.block),
                                           RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(d.mk1, d.mk2)),
                         { d.cand_, d.unary }, { d.tokens });
        if (!d.op_topk || !d.op_select) return RAD_E_INVAL;
    }

    RadDrafterDecl drf{};
    drf.name = "dspark";
    drf.kind = RAD_DRAFT_BLOCK;
    drf.depth = ctx->max_spec;
    drf.block = dc.block;
    drf.proposal = d.tokens;
    drf.proposal_pitch = dc.block;
    drf.window = dc.swa_window + 1;
    drf.mask_token = (int32_t)dc.mask_token;
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    d.on = true;
    std::string taps_str;
    for (size_t i = 0; i < dc.taps.size(); ++i)
        taps_str += (i ? "," : "") + std::to_string(dc.taps[i]);
    rad_note(b,
             "Ling-3.3 DSpark drafter: %lld stages (blk.%lld..%lld, %lld experts top-%lld), "
             "taps=[%s], block=%lld, mask=%lld, swa=%lld, markov_rank=%lld (%s)",
             (long long)dc.n_stage, (long long)s.n_layer,
             (long long)(s.n_layer + dc.n_stage - 1), (long long)dc.n_expert, (long long)dc.top_k,
             taps_str.c_str(), (long long)dc.block, (long long)dc.mask_token,
             (long long)dc.swa_window, (long long)dc.rank,
             use_walk ? "full-vocab walk" : "top-32 fallback");
    return RAD_OK;
}

/* Layer l's SwiGLU clamp from a per-layer list; 0 (none) past its end or where it says 0. */
static double limit_at(const std::vector<double>& v, int64_t l) {
    return l < (int64_t)v.size() && v[(size_t)l] > 0 ? v[(size_t)l] : 0;
}

/* Per-layer array (`0`=CSA/MLA, `1`=KDA) for Ling-3.3, or legacy scalar `layer_group_size`. */
static bool is_mla(const Shape& s, int64_t l) {
    if (!s.layer_is_mla.empty()) return s.layer_is_mla[(size_t)l] != 0;
    return (l + 1) % s.group_size == 0 || l >= s.n_layer / s.group_size * s.group_size;
}

static int read_shape(const RadModelMeta* meta, Shape& s) {
    s.n_embd = meta->n_embd;
    s.n_layer = meta->n_layers;
    s.heads = cfg(meta, "num_attention_heads", 0);
    s.head_dim = cfg(meta, "head_dim", 0);
    s.nope = cfg(meta, "qk_nope_head_dim", 0);
    s.rope = cfg(meta, "qk_rope_head_dim", 0);
    s.v_dim = cfg(meta, "v_head_dim", 0);
    s.latent = cfg(meta, "kv_lora_rank", 0);
    s.experts = cfg(meta, "num_experts", 0);
    s.top_k = cfg(meta, "num_experts_per_tok", 0);
    s.groups = cfg(meta, "n_group", 1);
    s.topk_groups = cfg(meta, "topk_group", s.groups);
    s.ff_exp = cfg(meta, "moe_intermediate_size", 0);
    s.ff_shared = cfg(meta, "moe_shared_expert_intermediate_size", 0) *
                  cfg(meta, "num_shared_experts", 0);
    s.ff_dense = cfg(meta, "intermediate_size", 0);
    s.dense_layers = cfg(meta, "first_k_dense_replace", 0);
    {
        const std::vector<double> gs = cfg_list(meta, "layer_group_size");
        if (gs.size() == 1) {
            s.group_size = (int64_t)gs[0];
        } else if ((int64_t)gs.size() == s.n_layer && s.n_layer > 0) {
            s.group_size = 0;
            s.layer_is_mla.resize((size_t)s.n_layer, 0);
            for (int64_t i = 0; i < s.n_layer; ++i) {
                if (gs[(size_t)i] != 0.0 && gs[(size_t)i] != 1.0) {
                    fprintf(stderr, "radiance: bailing_hybrid: layer_group_size[%lld] = %g "
                                    "(expected 0 or 1)\n", (long long)i, gs[(size_t)i]);
                    return RAD_E_UNSUPPORTED;
                }
                s.layer_is_mla[(size_t)i] = (gs[(size_t)i] == 0.0) ? 1 : 0;
            }
        } else {
            s.group_size = cfg(meta, "layer_group_size", 0);
        }
    }
    s.idx_ratio = cfg(meta, "index_compress_ratio", 0);
    if (s.idx_ratio > 1) {
        s.has_csa = true;
        s.idx_heads = cfg(meta, "index_n_heads", 32);
        s.idx_dim = cfg(meta, "index_head_dim", 128);
        s.idx_topk = cfg(meta, "index_topk", 2048);
        s.idx_weighted_pool = cfg(meta, "index_weighted_pooling", 1) != 0;
        s.idx_rope_interleave = cfg(meta, "indexer_rope_interleave", 1) != 0;
        s.idx_norm_eps = rad_meta_getf(meta, "index_k_norm_eps", 1e-6);
    }
    s.conv = cfg(meta, "short_conv_kernel_size", 0);
    s.q_lora = cfg(meta, "q_lora_rank", 0);
    s.gguf = cfg(meta, "gguf_source", 0) != 0;
    s.lower = rad_meta_getf(meta, "kda_lower_bound", 0.0);
    s.route_scale = rad_meta_getf(meta, "routed_scaling_factor", 0.0);
    s.lim_exp = cfg_list(meta, "expert_swiglu_limit_list");
    s.lim_shared = cfg_list(meta, "share_expert_swiglu_limit_list");
    const struct {
        const char* what;
        bool ok;
    } need[] = {
        { "head_dim 128 (KDA)", s.head_dim == 128 },
        { "qk_nope_head_dim == v_head_dim (mla_project's head)", s.nope > 0 && s.nope == s.v_dim },
        { "an even qk_rope_head_dim", s.rope > 0 && !(s.rope & 1) },
        { "an even kv_lora_rank + qk_rope_head_dim", s.latent > 0 && !((s.latent + s.rope) & 1) },
        { "q_lora_rank null, 256 (tiny) or 1536 (Ling-3.2)",
          s.q_lora == 0 || s.q_lora == 256 || s.q_lora == 1536 },
        { "the tiny family's query LoRA in a GGUF release (the reader splits its quantised q_b; "
          "a full-rank attn_q has no GGUF path)",
          !s.gguf || s.q_lora != 0 },
        { "no_kda_lora", cfg(meta, "no_kda_lora", 0) != 0 },
        { "kda_safe_gate", cfg(meta, "kda_safe_gate", 1) != 0 },
        { "a negative kda_lower_bound", s.lower < 0 && std::isfinite(s.lower) },
        { "rope_interleave", cfg(meta, "rope_interleave", 1) != 0 },
        { "head-wise gated attention",
          !std::strcmp(rad_meta_gets(meta, "gated_attention_proj_granularity_type", ""),
                       "head_wise") },
        { "sigmoid scoring", !std::strcmp(rad_meta_gets(meta, "score_function",
                                                        rad_meta_gets(meta, "scoring_func", "")),
                                          "sigmoid") },
        { "one shared expert", cfg(meta, "num_shared_experts", 0) == 1 },
        { "a layer group", s.group_size > 1 || !s.layer_is_mla.empty() },
        { "valid CSA indexer geometry",
          !s.has_csa ||
              (s.idx_ratio >= 2 && s.idx_ratio <= 16 && s.idx_dim == 128 && s.idx_heads == 32 &&
               s.idx_topk >= s.idx_ratio && s.idx_topk % s.idx_ratio == 0 &&
               s.idx_weighted_pool && s.idx_rope_interleave && s.q_lora > 0) },
        { "a 4-tap short convolution", s.conv == 4 },
        { "experts, top-k and groups", s.experts > 0 && s.top_k > 0 && s.groups >= 1 &&
                                           s.experts % s.groups == 0 && s.topk_groups >= 1 &&
                                           s.topk_groups <= s.groups },
        { "a positive routed_scaling_factor", s.route_scale > 0 },
    };
    for (const auto& n : need)
        if (!n.ok) {
            fprintf(stderr, "radiance: bailing_hybrid: this plugin serves %s, and the checkpoint "
                            "differs\n", n.what);
            return RAD_E_UNSUPPORTED;
        }
    return RAD_OK;
}

/* A rank's slice of a width of `blocks` 128-column blocks: blocks [lo, hi) in the order of the
 * ranks starting at `first`, the first `blocks % world` ranks of that order one block wider. */
static void slice_of(int64_t blocks, int world, int rank, int first, int64_t* lo, int64_t* hi) {
    const int p = ((rank - first) % world + world) % world;
    const int64_t base = blocks / world, extra = blocks % world;
    *lo = p * base + std::min<int64_t>(p, extra);
    *hi = *lo + base + (p < extra ? 1 : 0);
}

/* ============================== The trunk's buffers ============================== */

/* The activation code pairs follow the trunk's form (the file's head comment). On a rotated int8
 * trunk every pair is int8 at the trunk's group and is declared before the wires are copied, so
 * each block sees whether its producer writes the codes (ActQ::q8_fed): the norms where
 * `norm_fed`, the out projections' quantisers always, the gated products where gated_had_quant_i8g
 * is served (ActQ::declare_pair). A producer whose rotating form is not served keeps an E4M3 pair
 * that no linear reads, and each int8 linear then quantises the bf16 plane itself. */
static int buffers(RadBuilder* b, Model& m, int64_t real_tok) {
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd, H = s.heads / g.world, W = H * s.head_dim;
    const int64_t sub_tok = std::min<int64_t>(T, LingMla::kScratchRows);
    const bool rot = m.trunk_rot;
    const int64_t g8 = m.trunk_g8;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    /* A rotated int8 trunk's pair on `a`, written by its producer (`fed`) or by each int8 linear
     * reading it. */
    auto i8_pair = [&](ActQ& a, const char* n, int64_t width, bool fed, int64_t rows = 0) -> int {
        RAD_ARCH_TRY(a.declare_qs(b, nm, g, n, width, rows, true, false, g8));
        a.q8_fed = a.q8_rot = fed;
        return RAD_OK;
    };
    m.x = bf("residual", { T, E });
    m.y = bf("attn_delta", { T, E });
    m.act.x = bf("normed", { T, E });
    if (rot) {
        RAD_ARCH_TRY(m.act.declare_qs(b, nm, g, "normed", E, 0, true, !m.norm_fed, g8));
        m.act.q8_fed = m.act.q8_rot = m.norm_fed;
    } else {
        RAD_ARCH_TRY(m.act.declare_qs(b, nm, g, "normed", E));
    }
    m.final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, E });
    m.logit_input = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    auto& kw = m.kw;
    kw.input = m.act;
    kw.out = m.fold_ar ? m.act.x : m.y;
    kw.core.qkv = bf("kda_qkv", { sub_tok, 3 * W });
    kw.core.conv = bf("kda_convolved", { sub_tok, 3 * W });
    kw.core.a = bf("kda_forget", { sub_tok, W });
    kw.core.beta = bf("kda_beta", { sub_tok, H });
    kw.core.gate = bf("kda_gate", { sub_tok, W });
    kw.core.out = bf("kda_out", { sub_tok, W });
    kw.core_out.x = kw.core.out;
    if (rot)
        RAD_ARCH_TRY(i8_pair(kw.core_out, "kda_out", W, true, sub_tok));
    else
        RAD_ARCH_TRY(kw.core_out.declare_qs(b, nm, g, "kda_out", W, sub_tok));

    const int64_t mla_tok = mla_chunk_on() ? sub_tok : T;
    m.mla_tok = mla_tok;
    auto& aw = m.aw;
    aw.input = m.act;
    aw.out = m.fold_ar ? m.act.x : m.y;
    aw.q_rope = bf("mla_q_rope", { mla_tok, H * s.rope });
    aw.q_nope = bf("mla_q_nope", { mla_tok, H * s.nope });
    aw.row = bf("mla_row", { mla_tok, s.latent + s.rope });
    aw.q_lat = bf("mla_q_latent", { mla_tok, H * s.latent });
    aw.gate = bf("mla_gate", { mla_tok, H });
    aw.attn = bf("mla_attn_latent", { mla_tok, H * s.latent });
    if (s.q_lora) {
        aw.qa.x = bf("mla_q_a", { mla_tok, s.q_lora });
        if (rot)
            RAD_ARCH_TRY(i8_pair(aw.qa, "mla_q_a", s.q_lora, false, mla_tok));
        else
            RAD_ARCH_TRY(aw.qa.declare_qs(b, nm, g, "mla_q_a", s.q_lora, mla_tok));
    }
    aw.value.x = bf("mla_value", { mla_tok, H * s.v_dim });
    if (rot)
        RAD_ARCH_TRY(i8_pair(aw.value, "mla_value", H * s.v_dim, true, mla_tok));
    else
        RAD_ARCH_TRY(aw.value.declare_qs(b, nm, g, "mla_value", H * s.v_dim, mla_tok));

    const int64_t dense_tok = dense_pass_rows(g, LingMla::kScratchRows);
    m.dense_tok = dense_tok;
    auto& dw = m.dw;
    dw.x = m.x;
    dw.h = m.act;
    dw.gate_up = bf("dense_gate_up", { dense_tok, 2 * g.n_ff });
    dw.ffn.x = bf("dense_ff", { dense_tok, g.n_ff });
    if (rot)
        RAD_ARCH_TRY(dw.ffn.declare_pair(b, nm, g, "dense_ff", g.n_ff, dense_tok, true, g8,
                                         "gated_had_quant_i8g"));
    else
        RAD_ARCH_TRY(dw.ffn.declare_qs(b, nm, g, "dense_ff", g.n_ff, dense_tok));
    if (real_tok > LingMla::kScratchRows || s.has_csa) {
        m.b_tile_i32 = decl_b(b, nm.f("tile_i32"), RAD_I32, { Model::kTileStride });
        m.b_mrope_i32 = decl_b(b, nm.f("mrope_i32"), RAD_I32, { 3, LingMla::kScratchRows });
    }
    if (s.has_csa) {
        auto& c = m.cw_idx;
        const int64_t idx_tok = std::min<int64_t>(T, LingMla::kCsaTileRows);
        const int64_t idx_blocks = (g.max_ctx + s.idx_ratio - 1) / s.idx_ratio + 1;
        const int64_t idx_work = (sub_tok + s.idx_ratio - 1) / s.idx_ratio + g.max_seqs;
        const int64_t topk_blk = s.idx_topk / s.idx_ratio;
        const int64_t max_slots = (topk_blk + 1) * s.idx_ratio;
        c.idx_tok = idx_tok;
        c.idx_blocks = idx_blocks;
        c.idx_work = idx_work;
        c.idx_topk_blk = topk_blk;
        c.idx_max_slots = max_slots;
        c.query = bf("csa_query", { idx_tok, s.idx_heads * s.idx_dim });
        c.q_codes = decl_b(b, nm.f("csa_q_codes"), RAD_F8E4M3, { idx_tok * s.idx_heads, s.idx_dim });
        c.q_scales = decl_b(b, nm.f("csa_q_scales"), RAD_F32, { idx_tok * s.idx_heads, 1 });
        c.gate = decl_b(b, nm.f("csa_head_gate"), RAD_F32, { idx_tok, s.idx_heads });
        c.kg = bf("csa_kg", { mla_tok, 2 * s.idx_dim });
        c.stage = bf("csa_stage", { idx_work * s.idx_ratio, 2 * s.idx_dim });
        c.page = decl_b(b, nm.f("csa_page"), RAD_I32, { idx_work });
        c.bpos1 = decl_b(b, nm.f("csa_bpos1"), RAD_I32, { idx_work });
        c.bpos3 = decl_b(b, nm.f("csa_bpos3"), RAD_I32, { idx_work, 3 });
        c.nc = decl_b(b, nm.f("csa_nc"), RAD_I32, { g.max_seqs }, RAD_BUF_PERSIST);
        c.pooled = decl_b(b, nm.f("csa_pooled"), RAD_F8E4M3, { idx_work, s.idx_dim });
        c.pool_scale = decl_b(b, nm.f("csa_pool_scale"), RAD_F32, { idx_work, 1 });
        c.score = decl_b(b, nm.f("csa_score"), RAD_F32, { idx_tok, idx_blocks });
        c.sel = decl_b(b, nm.f("csa_sel"), RAD_I32, { idx_tok, topk_blk + 1 });
        c.nsel = decl_b(b, nm.f("csa_nsel"), RAD_I32, { idx_tok });
        c.seqused = decl_b(b, nm.f("csa_seqused"), RAD_I32, { idx_tok });
        c.slots = decl_b(b, nm.f("csa_slots"), RAD_I32, { idx_tok, max_slots });
        c.slot_len = decl_b(b, nm.f("csa_slot_len"), RAD_I32, { idx_tok });
    }
    return RAD_OK;
}

/* `shared_g8`: on a rotated int8 trunk, the scale group of the shared expert's stored down weight,
 * which its input codes take. */
static int moe_buffers(RadBuilder* b, Model& m, const MoeQ::Config& mc, int64_t shared_g8) {
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok, TR = mc.rows, E = g.n_embd, F = mc.n_ff_exp, k = mc.top_k;
    auto bf = [&](const char* n, std::initializer_list<int64_t> shape) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, shape);
    };
    auto& mw = m.mw;
    mw.x = m.x;
    mw.h = m.act;
    mw.logits = decl_b(b, nm.f("router_logits"), RAD_F32, { T, mc.n_expert_all });
    mw.ids = decl_b(b, nm.f("expert_ids"), RAD_I32, { T, k });
    mw.ew = decl_b(b, nm.f("expert_weights"), RAD_F32, { T, k });
    mw.eoff = decl_b(b, nm.f("expert_offsets"), RAD_I32, { mc.n_expert + 1 });
    mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { mc.n_expert }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("expert_sorted"), RAD_I32, { TR * k });
    mw.egu = bf("expert_gate_up", { TR * k, 2 * F });
    mw.eff.x = bf("expert_ff", { TR * k, F });
    if (m.trunk_rot) {
        /* The routed arm of a rotated trunk is int8 throughout: the gated product's rotated codes
         * at one scale a 128 of K, which the grouped GEMM's int8 rows read (MoeQ::a8). */
        RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "expert_ff", F, TR * k, true, false,
                                       RAD_SCALE_GROUP));
        mw.eff.q8_fed = mw.eff.q8_rot = true;
    } else {
        RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "expert_ff", F, TR * k));
    }
    mw.edn = bf("expert_down", { TR * k, E });
    if (m.trunk_rot) {
        /* The routed gate_up reads the norm's own codes where it writes them, else a rotated int8
         * copy of the block input that MoeQ writes once a layer (Wire::hr). */
        if (!m.norm_fed) {
            RAD_ARCH_TRY(mw.hr.declare_qs(b, nm, g, "normed_rot", E, 0, true, false,
                                          RAD_SCALE_GROUP));
            mw.hr.q8_fed = mw.hr.q8_rot = true;
        }
    } else if (mc.expert_rot) {
        mw.hr.q = decl_b(b, nm.f("normed_rot.q"), RAD_F8E4M3, { T, E });
        mw.hr.s = decl_b(b, nm.f("normed_rot.s"), RAD_F32, { T, E / RAD_SCALE_GROUP });
        if (!mw.hr.q || !mw.hr.s) return RAD_E_INVAL;
    }
    if (mc.n_ff_shared > 0) {
        const int64_t sh_tok = m.shexp_tok > 0 ? m.shexp_tok : T;
        mw.sgu = bf("shared_gate_up", { sh_tok, 2 * mc.n_ff_shared });
        mw.sff.x = bf("shared_ff", { sh_tok, mc.n_ff_shared });
        if (m.trunk_rot)
            RAD_ARCH_TRY(mw.sff.declare_pair(b, nm, g, "shared_ff", mc.n_ff_shared, sh_tok, true,
                                             shared_g8, "gated_had_quant_i8g"));
        else
            RAD_ARCH_TRY(mw.sff.declare_qs(b, nm, g, "shared_ff", mc.n_ff_shared, sh_tok));
        mw.sout = bf("shared_out", { sh_tok, E });
        mw.sgate = decl_b(b, nm.f("shared_one"), RAD_BF16, { T, 1 }, RAD_BUF_PERSIST);
    }
    return RAD_OK;
}

/* ============================== declare ============================== */

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    /* A sizing declare writes scratch: the step reads g_model, filled by the real declare at the
     * real max_tok (RadBuildCtx::shape_probe). */
    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[rad_build_slot(ctx)];
    if (!ctx->shape_probe && m.tile_i32_h) rad_dev_free(m.tile_i32_h, RAD_MEM_HOST_PINNED);
    m = Model{};
    m.nm = Names(ctx->scope);
    auto& g = m.g;
    auto& s = m.s;
    auto& nm = m.nm;
    RAD_ARCH_TRY(read_shape(meta, s));
    if (world != 1 && world != 2 && world != 4) {
        fprintf(stderr, "radiance: bailing_hybrid: --tp %d; the head and expert splits are built "
                        "for 1, 2 or 4 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    if (s.heads % world || s.ff_exp % RAD_SCALE_GROUP || s.ff_shared % RAD_SCALE_GROUP ||
        s.ff_exp / RAD_SCALE_GROUP < world) {
        fprintf(stderr, "radiance: bailing_hybrid: %lld heads and experts of %lld do not split "
                        "over %d ranks in whole heads and 128-column blocks\n",
                (long long)s.heads, (long long)s.ff_exp, world);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 31) {
        fprintf(stderr, "radiance: bailing_hybrid: the KDA verify pass takes at most 32 rows a "
                        "sequence, so --num-speculative-tokens is at most 31\n");
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_F8E4M3 &&
        ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: bailing_hybrid: the latent cache serves bf16, i8 or fp8_e4m3; "
                        "run with --kv-cache-dtype bf16, i8 or fp8\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    const uint32_t kv_dt = (ctx->kv_dtype == RAD_F8E4M3 || ctx->kv_dtype == RAD_I8)
                               ? ctx->kv_dtype
                               : (uint32_t)RAD_BF16;
    g.kv_dtype = rad_dtype_name(kv_dt);
    m.state_dtype = (ctx->state_dtype == RAD_F16) ? RAD_F16 : RAD_F32;
    RAD_ARCH_TRY(yarn_from(g, meta, "", s.rope));
    g.head_dim = s.head_dim;

    /* ---- the routed experts' slice of this rank: whole at one rank, halves at two, and at four
     * the six 128-column blocks of an expert split 2, 2, 1, 1 over the ranks, rotated by the
     * expert's number mod 4, so every rank carries six blocks per four experts (moe_gemm_q_mod4).
     * The shared expert splits the same way, unrotated. */
    MoeQ::Config mc;
    mc.n_expert = mc.n_expert_all = s.experts;
    mc.top_k = s.top_k;
    mc.sigmoid_router = 1;
    mc.router_fuse = 1;
    mc.route_scale = s.route_scale;
    mc.norm_topk = cfg(meta, "norm_topk_prob", 1) != 0;
    mc.n_group = s.groups;
    mc.topk_group = s.topk_groups;
    mc.shared_ungated = 1;
    mc.swiglu_step = 1;
    mc.swiglu_quant = 1;
    mc.allow_mxfp4 = 1;
    mc.rows = std::min<int64_t>(g.max_tok, LingMla::kScratchRows);
    /* GPTQ calibration (RADIANCE_CALIB_DIR): the tap writes each expert's down Hessian over its
     * whole width, so a calibration run gives every rank whole experts (below). */
    mc.calib = calib_dir() != nullptr ? 1 : 0;
    m.shexp_tok = mc.calib ? g.max_tok : shexp_pass_rows(g, LingMla::kScratchRows);
    if (!mc.calib) mc.rows = std::min<int64_t>(mc.rows, m.shexp_tok);
    mc.probed_expert = (int64_t)g.rank * (s.experts / world);
    const int64_t eb = s.ff_exp / RAD_SCALE_GROUP, sb = s.ff_shared / RAD_SCALE_GROUP;
    if (world == 4) {
        int64_t widest = 0;
        for (int q = 0; q < 4; ++q) {
            int64_t lo, hi;
            slice_of(eb, world, g.rank, q, &lo, &hi);
            mc.ff_lo4[q] = lo * RAD_SCALE_GROUP;
            mc.ff_hi4[q] = hi * RAD_SCALE_GROUP;
            widest = std::max(widest, mc.ff_hi4[q] - mc.ff_lo4[q]);
        }
        mc.n_ff_exp = widest;
    } else if (eb % world == 0) {
        mc.n_ff_exp = s.ff_exp / world;
    } else {
        fprintf(stderr, "radiance: bailing_hybrid: experts of %lld do not halve into 128-column "
                        "blocks\n", (long long)s.ff_exp);
        return RAD_E_UNSUPPORTED;
    }
    if (sb % world == 0) {
        mc.n_ff_shared = s.ff_shared / world;
    } else {
        int64_t lo, hi;
        slice_of(sb, world, g.rank, 0, &lo, &hi);
        mc.shared_lo = lo * RAD_SCALE_GROUP;
        mc.shared_hi = hi * RAD_SCALE_GROUP;
        mc.n_ff_shared = mc.shared_hi - mc.shared_lo;
    }
    if (s.ff_dense % (world * RAD_SCALE_GROUP)) {
        fprintf(stderr, "radiance: bailing_hybrid: the dense feed-forward's %lld columns do not "
                        "split over %d ranks in 128-column blocks\n", (long long)s.ff_dense, world);
        return RAD_E_UNSUPPORTED;
    }
    g.n_ff_all = s.ff_dense;
    g.n_ff = s.ff_dense / world;

    /* ---- each routed layer's expert format, read before any buffer is declared: rotated experts
     * need the rotated activation pair, sized here. The MTP layer follows the trunk's. */
    RAD_ARCH_TRY(read_dspark_cfg(meta, s, m.dsp.cfg));
    const bool want_dspark = m.dsp.cfg.present && rad_ctx_draft_head(ctx);
    if (want_dspark && ctx->max_spec != m.dsp.cfg.block) {
        fprintf(stderr, "radiance: bailing_hybrid: DSpark proposes blocks of %lld tokens "
                        "(draft.dspark_config.block_size), and this serve asked for %d; run "
                        "--num-speculative-tokens %lld (or 0 or auto)\n",
                (long long)m.dsp.cfg.block, ctx->max_spec, (long long)m.dsp.cfg.block);
        return RAD_E_UNSUPPORTED;
    }
    const bool mtp = !m.dsp.cfg.present && rad_ctx_draft_head(ctx) &&
                     cfg(meta, "num_nextn_predict_layers", 0) == 1;
    std::vector<MoeQ::Src> msrc((size_t)s.n_layer + 1);
    for (int l = (int)s.dense_layers; l < (int)s.n_layer + (mtp ? 1 : 0); ++l) {
        const char* pre = nm.ckpt("model.layers.%d", l);
        MoeQ::Src& ms = msrc[(size_t)l];
        ms.cfg = mc;
        ms.cfg.swiglu_limit = limit_at(s.lim_exp, l);
        ms.cfg.shared_swiglu_limit = limit_at(s.lim_shared, l);
        ms.norm = s.gguf ? nm.ckpt("blk.%d.ffn_norm.weight", l)
                         : nm.ckpt("%s.post_attention_layernorm.weight", pre);
        ms.router = s.gguf ? nm.ckpt("blk.%d.ffn_gate_inp.weight", l)
                           : nm.ckpt("%s.mlp.gate.weight", pre);
        ms.router_bias = s.gguf ? nm.ckpt("blk.%d.exp_probs_b.bias", l)
                                : nm.ckpt("%s.mlp.gate.expert_bias", pre);
        if (s.gguf) {
            /* The release GGUF stacks the experts expert-last, the block's split-stacked
             * source slicing one expert off each: [E, ff, emb] gate and up, [E, emb, ff] down. */
            ms.experts_gate = nm.ckpt("blk.%d.ffn_gate_exps.weight", l);
            ms.experts_up   = nm.ckpt("blk.%d.ffn_up_exps.weight", l);
            ms.experts_down = nm.ckpt("blk.%d.ffn_down_exps.weight", l);
        } else {
            ms.experts = nm.ckpt("%s.mlp.experts", pre);
        }
        ms.shared = s.gguf ? nm.ckpt("blk.%d.mlp.shared_experts", l)
                           : nm.ckpt("%s.mlp.shared_experts", pre);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &ms.cfg));
        if (ms.cfg.expert_rot) mc.expert_rot = 1;
        if (ms.cfg.expert_bf16) mc.expert_bf16 = 1;
    }
    /* ---- whole experts per rank for a calibration run and for bf16 experts (a slice of a bf16
     * expert is not one container run), as qwen4exp does: rank r owns experts [r E/W, (r+1) E/W).
     * Served to calibrate and compare, not for decode speed. */
    if (world > 1 && (mc.calib || mc.expert_bf16)) {
        int64_t per = 0;
        RAD_ARCH_TRY(divide_or_fail(s.experts, world, "num_experts", &per));
        for (int l = (int)s.dense_layers; l < (int)s.n_layer + (mtp ? 1 : 0); ++l) {
            auto& c = msrc[(size_t)l].cfg;
            c.n_expert = per;
            c.expert_base = (int64_t)g.rank * per;
            c.n_ff_exp = s.ff_exp;
            for (int q = 0; q < 4; ++q) c.ff_lo4[q] = c.ff_hi4[q] = 0;
        }
        mc.n_expert = per;
        mc.expert_base = (int64_t)g.rank * per;
        mc.n_ff_exp = s.ff_exp;
        rad_note(b, "%s: rank %d owns experts [%lld, %lld) of %lld whole",
                 mc.calib ? "calibration (each expert's Hessian is over its whole width)"
                          : "bf16 experts",
                 g.rank, (long long)mc.expert_base, (long long)(mc.expert_base + per),
                 (long long)s.experts);
    }

    /* ---- the trunk's stored form, read from layer 0's fused q|k|v through that layer's own
     * LinearQ (layer 0 is KDA: the last of each group of `layer_group_size` > 1 is MLA). The
     * activations below carry rotated int8 codes only for a rotated trunk. */
    m.layers.resize((size_t)s.n_layer);
    RAD_ARCH_TRY(m.layers[0].kda.probe_qkv(b, nm, g, s, 0,
                                           nm.ckpt("%s.attention", nm.ckpt("model.layers.%d", 0))));
    {
        RadEncoding enc{};
        m.trunk_rot = weight_enc(b, nm.f("blk.0.attn_qkv.weight"), &enc) &&
                      trunk_rotation(enc, &m.trunk_g8);
        if (!m.trunk_rot && !s.gguf && s.dense_layers > 0) {
            const char* pre0 = nm.ckpt("model.layers.%d", 0);
            RAD_ARCH_TRY(m.layers[0].mlp.gate_up.probe(
                b, nm, g, nm.f("blk.0.ffn_gate_up"),
                { nm.ckpt("%s.mlp.gate_proj.weight", pre0),
                  nm.ckpt("%s.mlp.up_proj.weight", pre0) }));
            m.trunk_rot = weight_enc(b, nm.f("blk.0.ffn_gate_up.weight"), &enc) &&
                          trunk_rotation(enc, &m.trunk_g8);
        }
    }
    int64_t shared_g8 = m.trunk_g8;
    if (m.trunk_rot) {
        /* The routed experts read the trunk's rotated int8 codes (MoeQ::a8), which only a
         * rotated expert meets. A clamped layer clamps, then quantises (GateQuant). */
        for (int l = (int)s.dense_layers; l < (int)s.n_layer + (mtp ? 1 : 0); ++l) {
            const MoeQ::Config& c = msrc[(size_t)l].cfg;
            if (c.expert_bf16 || !c.expert_rot) {
                fprintf(stderr, "radiance: bailing_hybrid: the trunk is rotated int8 and layer %d's "
                                "routed experts are %s; a rotated trunk's experts read its int8 codes "
                                "and are stored rotated (data/recipes/ling-3.0-tiny-iq8r.recipe)\n",
                        l, c.expert_bf16 ? "plain bf16" : "unrotated");
                return RAD_E_UNSUPPORTED;
            }
        }
        m.norm_fed = rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
        /* The shared expert's down projection is a trunk linear whose input codes take the group
         * its own weight is stored at, read from the first routed layer's through that layer's
         * own LinearQ (which MoeQ then does not map again). */
        const int lm = (int)s.dense_layers;
        if (lm < (int)s.n_layer && mc.n_ff_shared > 0) {
            LinearQ& sd = m.layers[(size_t)lm].moe.sh_down;
            RAD_ARCH_TRY(sd.probe(b, nm, g, nm.f("blk.%d.ffn_down_shexp", lm),
                                  { nm.ckpt("%s.down_proj.weight", msrc[(size_t)lm].shared) }));
            if (sd.probed_i8) shared_g8 = sd.probed_g8;
        }
    } else {
        for (int l = (int)s.dense_layers; l < (int)s.n_layer + (mtp ? 1 : 0); ++l) {
            const MoeQ::Config& c = msrc[(size_t)l].cfg;
            if (c.expert_i8 || c.expert_iqr) {
                fprintf(stderr, "radiance: bailing_hybrid: layer %d's routed experts are rotated "
                                "int8 and the trunk is not; they read the trunk's rotated int8 codes, "
                                "so convert the trunk with them "
                                "(data/recipes/ling-3.0-tiny-iq8r.recipe)\n", l);
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    {
        const char* dump_env = std::getenv("RADIANCE_LING_DUMP");
        const bool dump_on = dump_env && *dump_env;
        const char* fold_env = std::getenv("RADIANCE_LING_FOLD");
        const bool fold_off = fold_env && !std::strcmp(fold_env, "0");
        const bool ar_op_ok = g.world != 2 ||
            rad_op_declared(b, m.norm_fed ? "ar_rmsnorm_had_quant_i8g" : "ar_rmsnorm_quant_fp8") != 0;
        m.fold_ar = !dump_on && !fold_off && ar_op_ok;
    }
    const int64_t real_tok = ctx->shape_probe && g_model[rad_build_slot(ctx)].g.max_tok > 0
                                 ? g_model[rad_build_slot(ctx)].g.max_tok
                                 : g.max_tok;
    RAD_ARCH_TRY(buffers(b, m, real_tok));
    RAD_ARCH_TRY(moe_buffers(b, m, mc, shared_g8));
    if (mc.n_ff_shared > 0 && m.mw.sgate) {
        m.op_shared_one = rw(b,
                             RAD_OP(b, "fill",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 1),
                                               RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                                    RAD_NOWEIGHTS),
                             {}, { m.mw.sgate });
        if (!m.op_shared_one) return RAD_E_INVAL;
        for (int l = (int)s.dense_layers; l < (int)s.n_layer + (mtp ? 1 : 0); ++l)
            msrc[(size_t)l].cfg.shared_one_external = 1;
    }

    /* ---- the caches: the MLA layers' latent rows, the KDA layers' state and convolution
     * history. */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = kv_dt;
        d.n_head_kv = 1;
        d.head_dim = (s.latent + s.rope) / 2;
        m.latent = rad_decl_kv_group(b, nm.f("kv_latent"), &d);
        d = {};
        d.kind = RAD_KV_LINEAR;
        d.dtype = m.state_dtype;
        if (m.state_dtype == RAD_F16) rad_note(b, "KDA state cache f16 (--state-cache-dtype f16)");
        d.n_head_kv = s.heads / world;
        d.state_dim[0] = d.state_dim[1] = s.head_dim;
        m.state = rad_decl_kv_group(b, nm.f("kv_kda"), &d);
        d = {};
        d.kind = RAD_KV_CONV;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = 3 * (s.heads / world) * s.head_dim;
        d.conv_width = s.conv;
        m.conv = rad_decl_kv_group(b, nm.f("kv_kda_conv"), &d);
        if (s.has_csa) {
            d = {};
            d.kind = RAD_KV_LINEAR;
            d.dtype = RAD_BF16;
            d.n_head_kv = 1;
            d.state_dim[0] = s.idx_ratio + g.max_spec;
            d.state_dim[1] = 2 * s.idx_dim;
            m.dsa_tail = rad_decl_kv_group(b, nm.f("kv_index_tail"), &d);
            if (!m.dsa_tail) return RAD_E_INVAL;
        }
        if (!m.latent || !m.state || !m.conv) return RAD_E_INVAL;
    }

    /* ---- the embedding, the layers, the final norm and the head. */
    /* The release GGUF already spells the head tensors under the container's names; the first
     * source the container holds wins. */
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("token_embd.weight"), nm.ckpt("model.word_embeddings.weight"),
                              nm.ckpt("token_embd.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("output.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight"),
                              nm.ckpt("output_norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    {
        const char* hn = nm.f("output.weight");
        RadEncoding he{};
        int64_t hs[RAD_MAX_RANK] = {};
        if (rad_weight_encoding(b, hn, &he, hs, nullptr) == RAD_OK)
            if (const char* gone = linear_retired(he)) return linear_refuse_retired(hn, gone);
        m.head = decl_w(b, hn, weight_codes_dtype(b, hn, RAD_BF16), { g.n_vocab, g.n_embd },
                        RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    }
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { g.n_embd },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    {
        const bool no_mproj = rad_meta_geti(meta, "vision_config.disable_merger_proj", 0) != 0;
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)s.n_layer + 64, false,
                                   true, "model.visual", false,
                                   no_mproj ? "linear_proj" : nullptr));
        m.media = m.vit.on;
        if (m.media) {
            RAD_ARCH_TRY(m.mrows.declare(b, g.max_tok, g.n_embd, m.x));
            const char* sec = rad_meta_gets(meta, "mrope_section",
                                            rad_meta_gets(meta, "text_config.mrope_section", ""));
            if (*sec) {
                g.rope_mc = true;
                std::snprintf(g.rope_mode, sizeof g.rope_mode, "bmrope");
                std::snprintf(g.rope_sections, sizeof g.rope_sections, "%s", sec);
            }
        }
    }
    m.embed_ar = GlmTp::reduce(b, g, m.x, true);

    const char* shexp_ov_env = std::getenv("RADIANCE_LING_SHEXP_OVERLAP");
    const bool shexp_overlap =
        !shexp_ov_env || !*shexp_ov_env || std::strcmp(shexp_ov_env, "0") != 0;
    m.layers.resize((size_t)s.n_layer);
    for (int l = 0; l < (int)s.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.mla = is_mla(s, l);
        lay.dense = l < s.dense_layers;
        const char* pre = nm.ckpt("model.layers.%d", l);
        const char* nn = nm.f("blk.%d.attn_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, nn, s.gguf ? nm.ckpt("blk.%d.attn_norm.weight", l)
                                           : nm.ckpt("%s.input_layernorm.weight", pre)));
        lay.gain = decl_w(b, nn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(l));
        const LayerFold f = m.fold_ar
            ? layer_fold(g, l, s.n_layer,
                         want_dspark ? m.dsp.cfg.taps.data() : nullptr,
                         want_dspark ? (int)m.dsp.cfg.taps.size() : 0,
                         m.embed_ar != 0)
            : LayerFold{ false, kArNone, false, true, kArNone, false };
        RAD_ARCH_TRY(lay.norm.declare(b, g, lay.gain, f.mix_fold ? m.act.x : m.x, m.act, g.n_embd,
                                      f.mix_fold ? m.x : 0, 0, f.mix_ar_in));
        const char* ap = nm.ckpt("%s.attention", pre);
        if (lay.mla) {
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, s, l, m.aw, ap, m.latent, real_tok,
                                          s.has_csa ? &m.cw_idx : nullptr, m.dsa_tail,
                                          s.has_csa ? &m.dsa_index : nullptr));
        } else {
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.conv));
            RAD_ARCH_TRY(lay.kda.declare(b, nm, g, s, l, m.kw, ap, m.state, m.conv, m.state_dtype));
        }
        if (!m.fold_ar) {
            lay.op_add = rw(b,
                            RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                            { m.x, m.y }, { m.x });
            if (!lay.op_add) return RAD_E_INVAL;
        }
        if (lay.dense) {
            MlpQ::Src ds{ s.gguf ? nm.ckpt("blk.%d.ffn_norm.weight", l)
                                   : nm.ckpt("%s.post_attention_layernorm.weight", pre),
                           s.gguf ? nm.ckpt("blk.%d.ffn_gate.weight", l)
                                  : nm.ckpt("%s.mlp.gate_proj.weight", pre),
                           s.gguf ? nm.ckpt("blk.%d.ffn_up.weight", l)
                                  : nm.ckpt("%s.mlp.up_proj.weight", pre),
                           s.gguf ? nm.ckpt("blk.%d.ffn_down.weight", l)
                                  : nm.ckpt("%s.mlp.down_proj.weight", pre) };
            RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, l, m.dw, ds, m.fold_ar, f.mlp_add, f.mlp_ar_in,
                                         f.mlp_ar_out));
        } else {
            RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, m.mw, msrc[(size_t)l], m.fold_ar, f.mlp_add,
                                         f.mlp_ar_in, f.mlp_ar_out));
            if (shexp_overlap) {
                lay.moe.sh_router_rows = 16;
                lay.moe.sh_down_first_lo = 1;
                lay.moe.sh_down_first_hi = 16;
            }
        }
        if (want_dspark && l == m.dsp.cfg.taps[0]) {
            const int64_t nt = (int64_t)m.dsp.cfg.taps.size();
            m.dsp.taps_buf = decl_b(b, nm.f("dspark_taps"), RAD_BF16, { g.max_tok, nt * g.n_embd });
            m.dsp.op_tap_copy = rw(b,
                                   RAD_OP(b, "cast",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                     RAD_INT("n", g.n_embd),
                                                     RAD_STR("from", "bf16"),
                                                     RAD_STR("to", "bf16")),
                                          RAD_NOWEIGHTS),
                                   { m.x }, { m.dsp.taps_buf });
            if (!m.dsp.taps_buf || !m.dsp.op_tap_copy) return RAD_E_INVAL;
        }
    }
    for (int l = 0; l + 1 < (int)s.n_layer; ++l) {
        if (!m.layers[(size_t)l].dense && !m.layers[(size_t)(l + 1)].dense)
            m.layers[(size_t)l].moe.xp_next = &m.layers[(size_t)(l + 1)].moe;
    }
    if (g.world > 1 && !ctx->weight_prefetch_off && rad_op_declared(b, "prefetch")) {
        constexpr int64_t kPfBytes = (int64_t)8 << 20;
        for (int l = 0; l < (int)s.n_layer; ++l) {
            Layer& lay = m.layers[(size_t)l];
            const rad_weight pw = lay.dense ? lay.mlp.gate_up.w : lay.moe.w_router;
            if (pw) {
                if (lay.mla) {
                    lay.attn.pf_w = pw;
                    lay.attn.op_pf = decl_prefetch(b, pw, kPfBytes);
                } else {
                    lay.kda.pf_w = pw;
                    lay.kda.op_pf = decl_prefetch(b, pw, kPfBytes);
                }
            }
            if (lay.dense && l + 1 < (int)s.n_layer) {
                const Layer& nxt = m.layers[(size_t)(l + 1)];
                const rad_weight nw = nxt.mla ? nxt.attn.q_a_proj.w : nxt.kda.qkv.w;
                if (nw) {
                    lay.mlp.pf_w = nw;
                    lay.mlp.op_pf = decl_prefetch(b, nw, kPfBytes);
                }
            }
        }
    }
    RAD_ARCH_TRY(rad_kv_group_replicated(b, m.latent));
    m.norm = rw(b,
                RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                  RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(m.final_gain)),
                { m.x }, { m.final_hidden });
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op =
        rw(b,
           RAD_OP(b, "logits_gemm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                             RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", "bf16")),
                  RAD_WEIGHTS(m.head)),
           { m.logit_input }, { m.logits });
    if (!m.embed || !m.norm || !m.gather || !m.head_op) return RAD_E_INVAL;

    /* ---- the drafter: GlmMtp at Ling's width and checkpoint names around one more MLA layer
     * with the routed feed-forward. It shares the trunk's buffers, latent cache, embedding and
     * head. */
    if (mtp) {
        const int l = (int)s.n_layer;
        auto& mt = m.mtp;
        mt.width = g.n_embd;
        mt.prefix = nm.ckpt("model.layers.%d", l);
        mt.layer = l;
        mt.norm_src = "final_layernorm.weight";
        mt.persist_hidden = false;
        mt.coupled = ctx->draft_coupling != 0;
        const GlmMtp::Wire tw{ m.final_hidden, m.logits, m.token, m.head };
        RAD_ARCH_TRY(mt.declare_inputs(b, g, tw, m.media));
        Layer& d = m.draft;
        d.mla = true;
        const char* pre = mt.prefix;
        const char* nn = nm.f("blk.%d.attn_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.input_layernorm.weight", pre)));
        d.gain = decl_w(b, nn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(l));
        RAD_ARCH_TRY(d.norm.declare(b, g, d.gain, mt.x, m.act, g.n_embd));
        LingMla::Wire daw = m.aw;
        daw.out = m.y;
        RAD_ARCH_TRY(d.attn.declare(b, nm, g, s, l, daw, nm.ckpt("%s.attention", pre), m.latent,
                                    real_tok));
        RAD_ARCH_TRY(mt.declare_join(b, m.y));
        auto mw = m.mw;
        mw.x = mt.x;
        m.mtp_fold_moe = m.fold_ar && g.world == 2 && rad_op_declared(b, "ar_rmsnorm") != 0;
        if (m.mtp_fold_moe) d.moe.ar_out_take = kArOutExact;
        RAD_ARCH_TRY(d.moe.declare(b, nm, g, l, mw, msrc[(size_t)l], false, !m.mtp_fold_moe,
                                   kArNone, m.mtp_fold_moe));
        if (shexp_overlap) {
            d.moe.sh_router_rows = 16;
            d.moe.sh_down_first_lo = 1;
            d.moe.sh_down_first_hi = 16;
        }
        RAD_ARCH_TRY(mt.declare_head(b, m.mtp_fold_moe ? m.act.x : 0, m.mtp_fold_moe));
        if (mt.coupled)
            rad_note(b, "Ling-3.0 (bailing_hybrid): MTP coupled enabled (top-%d shortlist, %lld round(s))",
                     GlmMtp::kCoupleTopR, (long long)g.max_spec);
        m.have_mtp = true;
    }
    if (want_dspark) RAD_ARCH_TRY(declare_dspark(b, m, ctx, mc, shared_g8));
    {
        int64_t n_mla = 0;
        for (int64_t l = 0; l < s.n_layer; ++l)
            if (is_mla(s, l)) ++n_mla;
        rad_note(b,
                 "Ling-3.x (bailing_hybrid): TP%d, %lld layers, %lld KDA + %lld %s, %lld experts "
                 "top-%lld in %lld groups (%lld kept), MTP %s, %s trunk",
                 world, (long long)s.n_layer, (long long)(s.n_layer - n_mla), (long long)n_mla,
                 s.has_csa ? "CSA MLA" : "dense MLA", (long long)s.experts, (long long)s.top_k,
                 (long long)s.groups, (long long)s.topk_groups,
                 m.have_mtp ? "enabled" : "not declared",
                 !m.trunk_rot ? "unrotated"
                 : m.trunk_g8 == RAD_I8_GROUP_WIDE ? "IQ8R (rotated int8)" : "rotated int8");
    }
    {
        bool any_decomp = false;
        int64_t mla_slots = 0;
        for (const auto& lay : m.layers)
            if (lay.mla && lay.attn.prefill_decomp) {
                any_decomp = true;
                mla_slots = lay.attn.slots;
                break;
            }
        const int64_t mla_h = s.heads / world;
        if (any_decomp) {
            rad_note(b,
                     "Ling-3.0 (bailing_hybrid): decompressed MLA prefill enabled (%lld slot(s) "
                     "x %lld rows x %lld heads x 512 bf16 = %lld MiB/slot)",
                     (long long)mla_slots, (long long)LingMla::kScratchRows, (long long)mla_h,
                     (long long)(mla_h * LingMla::kScratchRows * 512 * 2 / (1 << 20)));
        } else {
            rad_note(b,
                     "Ling-3.0 (bailing_hybrid): absorbed MLA prefill (decompressed path requires "
                     "max-num-seqs <= %lld and libr4d decompressed MLA ops)",
                     (long long)LingMla::kMaxPrefillSeq);
        }
    }
    rad_note(b,
             "Ling-3.0 (bailing_hybrid): row caps dense=%lld shexp=%lld mla=%lld (max_tok=%lld), "
             "step-local final_hidden/mtp.hidden transient",
             (long long)m.dense_tok, (long long)m.shexp_tok, (long long)m.mla_tok,
             (long long)g.max_tok);
    return RAD_OK;
}

/* ============================== step ============================== */

/* RADIANCE_LING_DUMP=DIR: the residual stream after each layer's attention and feed-forward, every
 * row of every step, as `<DIR>/s<step>.t<rows>.l<layer>.<attn|ffn>.r<rank>.bf16` ([rows, n_embd]
 * bf16). A diagnostic for comparing against a reference model layer by layer; it synchronises the
 * stream. */
static void dump(RadCtx* c, const RadBatch* batch, rad_buf x, int64_t E, int layer,
                 const char* site) {
    static const char* dir = std::getenv("RADIANCE_LING_DUMP");
    if (!dir || !*dir) return;
    const int64_t T = batch->n_tok;
    void* p = rad_buf_ptr(c, x);
    if (!p) return;
    std::vector<uint16_t> h((size_t)(T * E));
    if (rad_memcpy_async(h.data(), p, T * E * 2, rad_stream(c)) < 0) return;
    rad_stream_sync(rad_stream(c));
    char path[512];
    std::snprintf(path, sizeof path, "%s/s%d.t%lld.l%d.%s.r%d.bf16", dir, batch->step,
                  (long long)T, layer, site, rad_rank(c));
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(h.data(), 2, h.size(), f);
        std::fclose(f);
    }
}

/* Build and asynchronously upload all tiled-prefill cu/ql/ctx tuples once per step. */
static bool prepare_tile_plan(RadCtx* c, Model& m, const RadBatch* batch, bool need_kda,
                              TilePlan* tp) {
    *tp = TilePlan{};
    const int64_t T = batch->n_tok, S = batch->n_seq;
    const bool need_csa_cu = m.s.has_csa && T > LingMla::kCsaTileRows;
    if (T <= LingMla::kScratchRows && !need_csa_cu) return true;
    if (!m.b_tile_i32) {
        rad_step_fail(c, "bailing_hybrid tiled prefill buffer tile_i32 was not declared");
        return false;
    }
    if (!m.tile_i32_tried) {
        m.tile_i32_tried = true;
        m.tile_i32_h = static_cast<int32_t*>(rad_dev_alloc(
            (int64_t)Model::kTileSlots * Model::kTileStride * (int64_t)sizeof(int32_t),
            RAD_MEM_HOST_PINNED));
    }
    if (!m.tile_i32_h) {
        rad_step_fail(c, "bailing_hybrid tiled prefill failed to allocate pinned host ring");
        return false;
    }
    int32_t* d = static_cast<int32_t*>(rad_buf_ptr(c, m.b_tile_i32));
    if (!d) {
        rad_step_fail(c, "bailing_hybrid tiled prefill tile_i32 device pointer is null");
        return false;
    }
    int32_t* h = m.tile_i32_h + (m.tile_ring++ % Model::kTileSlots) * Model::kTileStride;
    int32_t used = 0;
    auto push4 = [&](int32_t a, int32_t b, int32_t cc, int32_t dd, int32_t* off_out) -> bool {
        if (used + 4 > Model::kTileStride) {
            rad_step_fail(c, "bailing_hybrid tiled prefill exceeded kTileMaxEntries");
            return false;
        }
        *off_out = used;
        h[used] = a;
        h[used + 1] = b;
        h[used + 2] = cc;
        h[used + 3] = dd;
        used += 4;
        return true;
    };
    int64_t D = 0, DT = 0;
    if (!batch->draft_pass) batch_split(batch, &D, &DT);
    auto ensure_csa_cu = [&](int64_t n) -> bool {
        if (n <= 0) return true;
        for (int i = 0; i < tp->n_csa_cu; ++i)
            if (tp->csa_cu[i].n == n) return true;
        if (tp->n_csa_cu >= TilePlan::kMaxCsaCu) {
            rad_step_fail(c, "bailing_hybrid CSA exceeded kMaxCsaCu");
            return false;
        }
        int32_t off = 0;
        if (!push4(0, (int32_t)n, 0, 0, &off)) return false;
        tp->csa_cu[tp->n_csa_cu++] = { n, off };
        return true;
    };
    if (need_csa_cu) {
        if (S == 1) {
            if (!ensure_csa_cu(LingMla::kCsaTileRows)) return false;
            const int64_t rem = (T > LingMla::kScratchRows)
                ? (T % LingMla::kScratchRows) % LingMla::kCsaTileRows
                : (T % LingMla::kCsaTileRows);
            if (rem > 0 && !ensure_csa_cu(rem)) return false;
        } else if (batch->cu_seqlens_h) {
            for (int64_t s = 0; s < S; ++s) {
                const int64_t sn = (int64_t)batch->cu_seqlens_h[s + 1] - (int64_t)batch->cu_seqlens_h[s];
                if (T > LingMla::kScratchRows && s >= D) {
                    const int64_t sub_rem = sn % LingMla::kScratchRows;
                    if (sn >= LingMla::kCsaTileRows && !ensure_csa_cu(LingMla::kCsaTileRows)) return false;
                    if (sub_rem % LingMla::kCsaTileRows > 0 && !ensure_csa_cu(sub_rem % LingMla::kCsaTileRows))
                        return false;
                } else {
                    if (sn >= LingMla::kCsaTileRows && !ensure_csa_cu(LingMla::kCsaTileRows)) return false;
                    if (sn % LingMla::kCsaTileRows > 0 && !ensure_csa_cu(sn % LingMla::kCsaTileRows))
                        return false;
                }
            }
        } else if (T > LingMla::kScratchRows) {
            rad_step_fail(c, "bailing_hybrid CSA multi-seq tiled prefill requires cu_seqlens_h");
            return false;
        } else {
            rad_step_fail(c, "bailing_hybrid CSA multi-seq batch > kCsaTileRows requires cu_seqlens_h");
            return false;
        }
    }
    if (T > LingMla::kScratchRows && need_kda) {
        if (S > 1 && (!batch->cu_seqlens_h || !batch->ctx_lens_h)) {
            rad_step_fail(c, "bailing_hybrid KDA tiled prefill requires cu_seqlens_h and ctx_lens_h");
            return false;
        }
        const int64_t P = S - D;
        const int64_t ck = batch->ckpt_cut;
        const bool ck_split = P == 1 && D == 0 && ck > 0 && ck < T && batch->ckpt_cu;
        for (int64_t s = D; s < S; ++s) {
            const int64_t seq_lo = batch->cu_seqlens_h ? (int64_t)batch->cu_seqlens_h[s] : 0;
            const int64_t seq_hi = batch->cu_seqlens_h ? (int64_t)batch->cu_seqlens_h[s + 1] : T;
            const int64_t ctx0 = batch->ctx_lens_h ? (int64_t)batch->ctx_lens_h[s]
                               : (batch->positions_h ? (int64_t)batch->positions_h[0]
                                                     : (int64_t)batch->max_ctx_len);
            for (int64_t p = seq_lo; p < seq_hi;) {
                int64_t n = std::min<int64_t>(LingMla::kScratchRows, seq_hi - p);
                if (ck_split && p < ck && ck < p + n) n = ck - p;
                if (tp->n_kda >= TilePlan::kMaxEntries) {
                    rad_step_fail(c, "bailing_hybrid KDA tiled prefill exceeded kTileMaxEntries");
                    return false;
                }
                int32_t off = 0;
                if (!push4(0, (int32_t)n, (int32_t)(ctx0 + (p - seq_lo)), 0, &off)) return false;
                TilePlan::KdaEntry& e = tp->kda[tp->n_kda++];
                e.r0 = p;
                e.n = n;
                e.seq = s;
                e.off = off;
                e.snap_ckpt = ck_split && p + n == ck;
                p += n;
            }
        }
    }
    if (T > LingMla::kScratchRows) {
        const auto* kb = kv_batch(batch, m.latent);
        const int64_t cap = kb && kb->block_table_pitch > 0
                                ? kb->block_table_pitch * LingMla::kBlock
                                : 0;
        if (S == 1) {
            const int64_t raw_base = batch->ctx_lens_h ? (int64_t)batch->ctx_lens_h[0]
                                   : (batch->positions_h ? (int64_t)batch->positions_h[0]
                                   : (batch->max_ctx_len > 0 ? (int64_t)batch->max_ctx_len : 0));
            for (int64_t r0 = 0; r0 < T; r0 += LingMla::kScratchRows) {
                const int64_t sub = std::min<int64_t>(LingMla::kScratchRows, T - r0);
                const int64_t raw_hist = raw_base + r0;
                const int64_t hist = cap > 0 ? std::min<int64_t>(raw_hist, cap) : raw_hist;
                const int64_t seq_used = cap > 0 ? std::min<int64_t>(raw_hist + sub, cap)
                                                 : raw_hist + sub;
                if (tp->n_mla >= TilePlan::kMaxEntries) {
                    rad_step_fail(c, "bailing_hybrid MLA tiled prefill exceeded kTileMaxEntries");
                    return false;
                }
                int32_t off = 0;
                if (!push4(0, (int32_t)sub, (int32_t)hist, (int32_t)seq_used, &off)) return false;
                TilePlan::MlaEntry& e = tp->mla[tp->n_mla++];
                e.r0 = r0;
                e.sub = sub;
                e.hist = hist;
                e.seq = 0;
                e.off = off;
            }
        } else if (S > 1 && mla_chunk_on()) {
            if (!batch->cu_seqlens_h || !batch->ctx_lens_h) {
                rad_step_fail(c, "bailing_hybrid MLA tiled prefill requires cu_seqlens_h and ctx_lens_h");
                return false;
            }
            for (int64_t s = D; s < S; ++s) {
                const int64_t seq_lo = (int64_t)batch->cu_seqlens_h[s];
                const int64_t seq_hi = (int64_t)batch->cu_seqlens_h[s + 1];
                const int64_t ctx0 = (int64_t)batch->ctx_lens_h[s];
                for (int64_t p = seq_lo; p < seq_hi;) {
                    const int64_t sub = std::min<int64_t>(LingMla::kScratchRows, seq_hi - p);
                    const int64_t raw_hist = ctx0 + (p - seq_lo);
                    const int64_t hist = cap > 0 ? std::min<int64_t>(raw_hist, cap) : raw_hist;
                    const int64_t seq_used = cap > 0 ? std::min<int64_t>(raw_hist + sub, cap)
                                                     : raw_hist + sub;
                    if (tp->n_mla >= TilePlan::kMaxEntries) {
                        rad_step_fail(c, "bailing_hybrid MLA tiled prefill exceeded kTileMaxEntries");
                        return false;
                    }
                    int32_t off = 0;
                    if (!push4(0, (int32_t)sub, (int32_t)hist, (int32_t)seq_used, &off)) return false;
                    TilePlan::MlaEntry& e = tp->mla[tp->n_mla++];
                    e.r0 = p;
                    e.sub = sub;
                    e.hist = hist;
                    e.seq = s;
                    e.off = off;
                    p += sub;
                }
            }
        }
    }
    if (used > 0) {
        if (rad_memcpy_async(d, h, (int64_t)used * (int64_t)sizeof(int32_t), rad_stream(c)) != RAD_OK) {
            rad_step_fail(c, "bailing_hybrid tiled prefill async upload failed");
            return false;
        }
    }
    tp->dev = d;
    tp->mrope_dev = m.b_mrope_i32 ? static_cast<int32_t*>(rad_buf_ptr(c, m.b_mrope_i32)) : nullptr;
    return true;
}

/* Chunked dense FFN step when T > dense_tok: keeps w.x/w.h/fold_ar over full T rows,
 * and tiles dense_gate_up / dense_ff at slice-local offset 0. */
static void mlp_step_chunked(RadCtx* c, const MlpQ& mlp, const RadBatch* batch,
                             int64_t dense_tok) {
    const int64_t T = batch->n_tok;
    mlp.nq_h.step(c, T, 0, T);
    for (int64_t r0 = 0; r0 < T; r0 += dense_tok) {
        const int64_t n = std::min<int64_t>(dense_tok, T - r0);
        if (mlp.op_gated && n <= mlp.gated_rows) {
            RAD_ISSUE_N(c, mlp.op_gated, n, brow_slice(mlp.w.h.cq(), r0, n, mlp.g.n_embd),
                        brow_slice(mlp.w.h.cs(), r0, n, mlp.g.n_embd / RAD_SCALE_GROUP),
                        RAD_W(mlp.gate_up.w), RAD_W(mlp.gate_up.ws),
                        brows(mlp.w.ffn.cq(), n),
                        brows(mlp.w.ffn.cs(), n),
                        mlp.gq_ffn.want_x ? brows(mlp.w.ffn.x, n) : RAD_NONE);
        } else {
            mlp.gate_up.step(c, mlp.w.h, mlp.w.gate_up, T, r0, n, 0);
            mlp.gq_ffn.step(c, mlp.w.gate_up, n, 0, n);
        }
        mlp.down.step(c, mlp.w.ffn, mlp.w.h.x, T, 0, n, r0);
    }
    if (mlp.op_pf)
        prefetch_beside(c, mlp.op_pf, mlp.pf_w, batch->phase == RAD_PHASE_DECODE ? T : INT64_MAX);
    mlp.tail(c, 0, T);
}

/* Sliced MoE step when T > shexp_tok: runs lane-0 sequential order (no shared-expert overlap)
 * and addresses shared_gate_up / shared_ff / shared_out at slice-local offset 0. Keeps
 * MoeQ::step() untouched for all T <= shexp_tok steps. */
static void moe_step_shexp_sliced_rows(RadCtx* c_, const MoeQ& mo, int64_t T, int64_t shexp_tok,
                                       const int32_t* vl_mask, int64_t ckpt_cut,
                                       const int32_t* ckpt_cu) {
    if (mo.op_gu_bias || mo.op_dn_bias || mo.op_pgu || mo.op_combine || mo.op_moe_ar ||
        mo.op_shared_ar || mo.op_gram_gu) {
        rad_step_fail(c_, "bailing_hybrid shexp slicing does not support optional MoeQ hooks");
        return;
    }
    mo.vl_mask_ = vl_mask;
    const int64_t ne = mo.c.n_expert, ne_all = mo.c.n_expert_all, k = mo.c.top_k;
    const bool shared = mo.op_sgate != 0;
    const bool rot = mo.c.expert_rot != 0;
    const int64_t stride = std::min<int64_t>(mo.c.rows, shexp_tok);
    const bool cut = ckpt_cut > 0 && ckpt_cut < T && ckpt_cu;
    const bool norm_once = !mo.ext_in && mo.nq_h.takes_ar(T);
    if (norm_once) mo.nq_h.step(c_, T, 0, T);

    auto run_pass = [&](int64_t r0, int64_t rows) {
        if (!mo.ext_in && !norm_once) mo.nq_h.step(c_, T, r0, rows);
        if (mo.xp_next && mo.xp_next->xp.n_parts > 0)
            (void)rad_expert_prefetch(c_, &mo.xp_next->xp, mo.w.h.x, r0, rows, mo.g.n_embd);
        const RadOperand ecnt = mo.w.ecnt_pitch > 0
                                    ? brow_slice(mo.w.ecnt, mo.layer, 1, mo.w.ecnt_pitch)
                                    : brows(mo.w.ecnt, ne);
        const bool sfused = mo.op_sigmoid_scatter && rows <= mo.sigmoid_scatter_rows;
        if (sfused) {
            mo.glm_router.project(c_, r0, rows, r0);
            RAD_ISSUE_N(c_, mo.op_sigmoid_scatter, rows,
                        brow_slice(mo.w.logits, r0, rows, ne_all),
                        RAD_W(mo.glm_router.correction),
                        brow_slice(mo.w.ids, r0, rows, k),
                        brow_slice(mo.w.ew, r0, rows, k),
                        brows(mo.w.sorted, rows * k), brows(mo.w.eoff, ne + 1), ecnt,
                        mo.sigmoid_scatter_gate ? brow_slice(mo.w.sgate, r0, rows, 1) : RAD_NONE,
                        mo.scatter_inv ? brows(mo.w.inv, rows * k) : RAD_NONE);
        } else if (mo.c.sigmoid_router) {
            if (mo.glm_router.masked() && mo.vl_mask_)
                mo.glm_router.step_masked(c_, r0, rows, r0, praw(mo.vl_mask_ + r0, RAD_I32, rows));
            else
                mo.glm_router.step(c_, r0, rows, r0);
            if (mo.scatter_inv)
                RAD_ISSUE_N(c_, mo.op_scatter, rows, brow_slice(mo.w.ids, r0, rows, k),
                            brows(mo.w.sorted, rows * k), brows(mo.w.eoff, ne + 1), ecnt,
                            brows(mo.w.inv, rows * k));
            else
                RAD_ISSUE_N(c_, mo.op_scatter, rows, brow_slice(mo.w.ids, r0, rows, k),
                            brows(mo.w.sorted, rows * k), brows(mo.w.eoff, ne + 1), ecnt);
        } else {
            rad_step_fail(c_, "bailing_hybrid shexp slicing requires sigmoid router");
            return;
        }
        if (mo.op_hq)
            RAD_ISSUE_N(c_, mo.op_hq, rows, brow_slice(mo.w.h.x, r0, rows, mo.g.n_embd),
                        brow_slice(mo.gin_q, r0, rows, mo.g.n_embd),
                        brow_slice(mo.gin_s, r0, rows, mo.g.n_embd / mo.gin_g));
        const int64_t n4[4] = { (mo.n_reg + 3) / 4, (mo.n_reg + 2) / 4,
                                (mo.n_reg + 1) / 4, mo.n_reg / 4 };
        const bool split_on = mo.split_tok && r0 == 0 && rows == T;
        const RadOperand sp = split_on ? praw(mo.split_tok, RAD_I32, 1) : RAD_NONE;
        (void)rad_expert_prefetch_step(c_, mo.layer);
        bool ct_posted = false;
        static const int64_t ct_prefill_max = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_CPU_TAIL_PREFILL_MAX");
            if (!s || !*s) return 256;
            char* end = nullptr;
            const long long n = std::strtoll(s, &end, 10);
            if (end == s || n < 0) return 0;
            return n > 8192 ? 8192 : (int64_t)n;
        }();
        static const int64_t ct_prefill_max_exp_rows = []() -> int64_t {
            const char* s = std::getenv("RADIANCE_CPU_TAIL_PREFILL_MAX_EXPERT_ROWS");
            if (!s || !*s) return 0;
            char* end = nullptr;
            const long long n = std::strtoll(s, &end, 10);
            return (end == s || n <= 0) ? 0 : (int64_t)n;
        }();
        const int64_t ct_rmax =
            ct_prefill_max_exp_rows > 0 ? std::max<int64_t>(256, ct_prefill_max) : 256;
        const int64_t ct_smax = ct_prefill_max_exp_rows > 0 ? 81920 : 2048;
        if (mo.ct_ok && !mo.op_pgu && T <= ct_rmax && rows <= ct_rmax && rows * k <= ct_smax &&
            rad_cpu_tail_on(c_)) {
            RadCpuTail d{};
            d.layer = mo.layer;
            d.r0 = r0; d.rows = rows; d.top_k = k; d.n_reg = mo.n_reg;
            d.n_embd = mo.g.n_embd; d.a_group = mo.gin_g;
            d.wq[0] = mo.ct_wq[0]; d.wq[1] = mo.ct_wq[1]; d.wmax = mo.c.n_ff_exp;
            d.parts = mo.ct_parts.data();
            d.sorted = mo.w.sorted; d.eoff = mo.w.eoff; d.aq = mo.gin_q; d.as = mo.gin_s;
            d.fmt = mo.ct_w4nl64 ? 1 : 0;
            d.swiglu_step = mo.c.swiglu_step;
            d.swiglu_limit = (float)mo.c.swiglu_limit;
            ct_posted = rad_cpu_tail_post(c_, &d) > 0;
        }
        if (mo.act_bf16())
            RAD_ISSUE_N(c_, mo.op_gu, rows, brow_slice(mo.w.h.x, r0, rows, mo.g.n_embd),
                        RAD_WTAB(mo.w_gu[0], ne), brows(mo.w.sorted, rows * k),
                        brows(mo.w.eoff, ne + 1), brows(mo.w.egu, rows * k));
        else if (mo.ncls == 4) {
            const RadOperand o_[] = {
                brow_slice(mo.gin_q, r0, rows, mo.g.n_embd),
                brow_slice(mo.gin_s, r0, rows, mo.g.n_embd / mo.gin_g),
                RAD_WTAB(mo.w_gu[0], n4[0]), RAD_WTAB(mo.w_gus[0], n4[0]),
                brows(mo.w.sorted, rows * k), brows(mo.w.eoff, mo.n_reg + 1),
                RAD_WTAB(mo.w_gu[1], n4[1]), RAD_WTAB(mo.w_gus[1], n4[1]),
                RAD_WTAB(mo.w_gu[2], n4[2]), RAD_WTAB(mo.w_gus[2], n4[2]),
                RAD_WTAB(mo.w_gu[3], n4[3]), RAD_WTAB(mo.w_gus[3], n4[3]),
                brows(mo.w.egu, rows * k), sp };
            rad_issue(c_, mo.op_gu, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
        } else {
            const RadOperand o_[] = {
                brow_slice(mo.gin_q, r0, rows, mo.g.n_embd),
                brow_slice(mo.gin_s, r0, rows, mo.g.n_embd / mo.gin_g),
                RAD_WTAB(mo.w_gu[0], mo.n_reg / 2), RAD_WTAB(mo.w_gus[0], mo.n_reg / 2),
                brows(mo.w.sorted, rows * k), brows(mo.w.eoff, mo.n_reg + 1),
                RAD_WTAB(mo.w_gu[1], mo.n_reg / 2), RAD_WTAB(mo.w_gus[1], mo.n_reg / 2),
                brows(mo.w.egu, rows * k), sp };
            rad_issue(c_, mo.op_gu, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
        }
        if (shared) {
            const bool gate_done = sfused && mo.sigmoid_scatter_gate;
            if (!gate_done && mo.c.shared_ungated) {
                if (mo.gfold && !mo.c.shared_one_external)
                    RAD_ISSUE_N(c_, mo.op_sgate, rows, brows(mo.w.sgate, rows));
            } else if (!gate_done) {
                RAD_ISSUE_N(c_, mo.op_sgate, rows, brow_slice(mo.w.h.x, r0, rows, mo.g.n_embd),
                            RAD_W(mo.w_sgate), brows(mo.w.sgate, rows));
            }
            if (mo.op_sh_gated && rows <= mo.sh_gated_rows)
                RAD_ISSUE_N(c_, mo.op_sh_gated, rows,
                            brow_slice(mo.w.h.cq(), r0, rows, mo.g.n_embd),
                            brow_slice(mo.w.h.cs(), r0, rows, mo.g.n_embd / RAD_SCALE_GROUP),
                            RAD_W(mo.sh_gate_up.w), RAD_W(mo.sh_gate_up.ws),
                            brows(mo.w.sff.cq(), rows), brows(mo.w.sff.cs(), rows),
                            mo.gq_sh.want_x ? brows(mo.w.sff.x, rows) : RAD_NONE);
            else
                mo.sh_gate_up.step(c_, mo.w.h, mo.w.sgu, T, r0, rows, 0);
        }
        mo.gq_exp.step(c_, mo.w.egu, rows * k, 0, rows * k);
        if (shared && !(mo.op_sh_gated && rows <= mo.sh_gated_rows))
            mo.gq_sh.step(c_, mo.w.sgu, rows, 0, rows);
        if (mo.act_bf16())
            RAD_ISSUE_N(c_, mo.op_dn, rows, brows(mo.w.eff.x, rows * k), RAD_WTAB(mo.w_dn[0], ne),
                        brows(mo.w.sorted, rows * k), brows(mo.w.eoff, ne + 1),
                        brows(mo.w.edn, rows * k));
        else if (mo.ncls == 4) {
            const RadOperand o_[] = {
                brows(mo.gq_exp.a.cq(), rows * k), brows(mo.gq_exp.a.cs(), rows * k),
                RAD_WTAB(mo.w_dn[0], n4[0]), RAD_WTAB(mo.w_dns[0], n4[0]),
                brows(mo.w.sorted, rows * k), brows(mo.w.eoff, mo.n_reg + 1),
                RAD_WTAB(mo.w_dn[1], n4[1]), RAD_WTAB(mo.w_dns[1], n4[1]),
                RAD_WTAB(mo.w_dn[2], n4[2]), RAD_WTAB(mo.w_dns[2], n4[2]),
                RAD_WTAB(mo.w_dn[3], n4[3]), RAD_WTAB(mo.w_dns[3], n4[3]),
                brows(mo.w.edn, rows * k), sp };
            rad_issue(c_, mo.op_dn, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
        } else {
            const RadOperand o_[] = {
                brows(mo.gq_exp.a.cq(), rows * k), brows(mo.gq_exp.a.cs(), rows * k),
                RAD_WTAB(mo.w_dn[0], mo.n_reg / 2), RAD_WTAB(mo.w_dns[0], mo.n_reg / 2),
                brows(mo.w.sorted, rows * k), brows(mo.w.eoff, mo.n_reg + 1),
                RAD_WTAB(mo.w_dn[1], mo.n_reg / 2), RAD_WTAB(mo.w_dns[1], mo.n_reg / 2),
                brows(mo.w.edn, rows * k), sp };
            rad_issue(c_, mo.op_dn, o_, (int)(sizeof o_ / sizeof *o_) - (split_on ? 0 : 1), rows);
        }
        if (ct_posted) (void)rad_cpu_tail_merge(c_, mo.w.edn, mo.g.n_embd);
        (void)rad_expert_prefetch_mark(c_);
        if (shared) mo.sh_down.step(c_, mo.w.sff, mo.w.sout, T, 0, rows, 0);
        if (!gather_taken(mo.g, T, mo.gather_out_rows, mo.gather_out_rows6))
            RAD_ISSUE_N(c_, mo.op_gather, rows, brows(mo.w.edn, rows * k),
                        brow_slice(mo.w.ew, r0, rows, k),
                        brows(mo.gather_inv ? mo.w.inv : mo.w.sorted, rows * k),
                        mo.gfold ? brows(mo.w.sout, rows) : RAD_NONE,
                        mo.gfold ? brows(mo.w.sgate, rows) : RAD_NONE,
                        brow_slice(mo.w.h.x, r0, rows, mo.g.n_embd));
        if (mo.issues_ar(T, rows)) mo.issue_ar(c_, r0, rows, false);
        if (mo.op_add)
            RAD_ISSUE_N(c_, mo.op_add, rows, brow_slice(mo.w.x, r0, rows, mo.g.n_embd),
                        brow_slice(mo.w.h.x, r0, rows, mo.g.n_embd),
                        brow_slice(mo.w.x, r0, rows, mo.g.n_embd));
    };
    (void)rot;
    if (cut) {
        for (int64_t a = 0; a < T; a = ckpt_cut > a ? ckpt_cut : T) {
            const int64_t b = ckpt_cut > a ? ckpt_cut : T;
            for (int64_t r0 = a; r0 < b; r0 += stride)
                run_pass(r0, std::min<int64_t>(stride, b - r0));
        }
    } else {
        for (int64_t r0 = 0; r0 < T; r0 += stride)
            run_pass(r0, std::min<int64_t>(stride, T - r0));
    }
    mo.route_report(c_);
}

/* A draft pass as GLM-5.3's (glm5next.cpp): the head's inputs, its MLA layer over every row (a
 * history pass fills the draft layer's latent cache for all of them), then on the proposal rows the
 * residual join, the routed feed-forward and the head. */
static void dspark_context(RadCtx* c, Model& m, const RadBatch* batch, const TilePlan* tp) {
    const auto& d = m.dsp;
    const auto& g = m.g;
    const auto& dc = d.cfg;
    const int64_t T = batch->n_tok, E = g.n_embd, nt = (int64_t)dc.taps.size();
    const int64_t cw = dc.latent + dc.rope;
    if (T <= 0) return;
    const auto* kb = kv_batch(batch, d.kv);
    if (!kb || !kb->slot_mapping) {
        rad_step_fail(c, "bailing_hybrid DSpark context pass missing slot_mapping");
        return;
    }
    for (int64_t r0 = 0; r0 < T; r0 += d.ctx_tok) {
        const int64_t sub = std::min<int64_t>(d.ctx_tok, T - r0);
        const RadOperand pos = (g.rope_mc && batch->rope_pos && batch->rope_mixed)
            ? (r0 == 0 && sub == T ? praw2(batch->rope_pos, RAD_I32, 3, sub)
                                   : mla_tile_pos(c, g, batch, T, r0, sub, tp))
            : praw(batch->positions + r0, RAD_I32, sub);
        if (pos.kind == RAD_OPK_NONE) return;
        const ActQ taps_slice{ d.taps_buf, 0, 0, 0, false, false };
        d.target_proj.step(c, taps_slice, d.ctx, T, r0, sub, 0);
        RAD_ISSUE_N(c, d.op_ctx_norm, sub, brows(d.ctx, sub), RAD_W(d.target_norm),
                    brows(d.ctx_n, sub));
        for (const auto& st : d.st) {
            RAD_ISSUE_N(c, st.op_ctx_kv_a, sub, brows(d.ctx_n, sub), RAD_W(st.kv_a.w),
                        brows(d.ctx_row, sub));
            RAD_ISSUE_N(c, st.op_ctx_kv_norm, sub, bcol(d.ctx_row, 0, dc.latent, sub),
                        RAD_W(st.kv_gain), bcol(d.ctx_row, 0, dc.latent, sub));
            RAD_ISSUE_N(c, st.op_ctx_k_rope, sub, bcol(d.ctx_row, dc.latent, dc.rope, sub), pos);
            RAD_ISSUE_N(c, st.op_ctx_store, sub, bcol(d.ctx_row, 0, cw / 2, sub),
                        bcol(d.ctx_row, cw / 2, cw / 2, sub),
                        praw(kb->slot_mapping + r0, RAD_I32, sub), kv_cache(d.kv, st.layer));
        }
    }
    (void)nt;
    (void)E;
}

static void dspark_query(RadCtx* c, Model& m, const RadBatch* batch) {
    auto& d = m.dsp;
    const auto& g = m.g;
    const auto& dc = d.cfg;
    const int64_t T = batch->n_tok, S = batch->n_seq, E = g.n_embd;
    const int64_t cw = dc.latent + dc.rope;
    if (T <= 0 || S <= 0) return;
    if (T != S * dc.block || T > d.Q) {
        rad_step_fail(c, "bailing_hybrid DSpark query pass shape mismatch");
        return;
    }
    const auto* kb = kv_batch(batch, d.kv);
    if (!kb || !kb->slot_mapping || !kb->block_table || !kb->seqused) {
        rad_step_fail(c, "bailing_hybrid DSpark query pass missing KV metadata");
        return;
    }
    const RadOperand pos = (g.rope_mc && batch->rope_pos && batch->rope_mixed)
        ? praw2(batch->rope_pos, RAD_I32, 3, T)
        : praw(batch->positions, RAD_I32, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE_N(c, d.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token),
                brows(d.x, T));
    if (d.op_embed_ar) RAD_ISSUE_N(c, d.op_embed_ar, T * E, brows(d.x, T), RAD_NONE);
    if (d.op_shared_one) RAD_ISSUE_N(c, d.op_shared_one, T, brows(d.mw.sgate, T));
    for (const auto& st : d.st) {
        st.norm.step(c, T);
        st.q_a_proj.step(c, d.act, d.qa.x, T);
        if (st.qa_norm.fused) {
            st.qa_norm.step(c, T, st.qa_gain, d.qa.x, d.qa);
        } else {
            RAD_ISSUE_N(c, st.op_qa_norm, T, brows(d.qa.x, T), RAD_W(st.qa_gain), brows(d.qa.x, T));
            st.qa_quant.step(c, T);
        }
        st.q_rope_proj.step(c, d.qa, d.q_rope, T);
        st.q_nope_proj.step(c, d.qa, d.q_nope, T);
        st.kv_a.step(c, d.act, d.row, T);
        st.g_proj.step(c, d.act, d.gate, T);
        RAD_ISSUE_N(c, st.op_kv_norm, T, bcol(d.row, 0, dc.latent, T), RAD_W(st.kv_gain),
                    bcol(d.row, 0, dc.latent, T));
        RAD_ISSUE_N(c, st.op_q_rope, T, brows(d.q_rope, T), pos);
        RAD_ISSUE_N(c, st.op_k_rope, T, bcol(d.row, dc.latent, dc.rope, T), pos);
        RAD_ISSUE_N(c, st.op_store, T, bcol(d.row, 0, cw / 2, T), bcol(d.row, cw / 2, cw / 2, T),
                    praw(kb->slot_mapping, RAD_I32, T), kv_cache(d.kv, st.layer));
        RAD_ISSUE_N(c, st.op_absorb, T, brows(d.q_nope, T), RAD_W(st.kv_b), brows(d.q_lat, T));
        RAD_ISSUE_N(c, st.op_attn, T, brows(d.q_lat, T), brows(d.q_rope, T),
                    kv_cache(d.kv, st.layer),
                    praw2(kb->block_table, RAD_I32, S, kb->block_table_pitch),
                    praw(kb->seqused, RAD_I32, S), cu, brows(d.gate, T), brows(d.attn, T));
        RAD_ISSUE_N(c, st.op_expand, T, brows(d.attn, T), RAD_W(st.kv_b), brows(d.value.x, T));
        st.value_quant.step(c, T);
        st.output.step(c, d.value, d.y, T);
        if (st.op_ar) RAD_ISSUE_N(c, st.op_ar, T * E, brows(d.y, T), RAD_NONE);
        RAD_ISSUE_N(c, st.op_add, T, brows(d.x, T), brows(d.y, T), brows(d.x, T));
        st.moe.step_rows(c, T);
    }
    RAD_ISSUE_N(c, d.op_norm, T, brows(d.x, T), RAD_W(d.final_norm), brows(d.fin, T));
    const int64_t N = batch->n_out;
    if (N <= 0) return;
    RAD_ISSUE_N(c, d.op_gather, N, brows(d.fin, T), praw(batch->out_ids, RAD_I32, N),
                brows(d.rows, N));
    RAD_ISSUE_N(c, d.op_head, N, brows(d.rows, N), RAD_W(m.head), brows(d.logits, N));

    const RadOperand anchor = praw(batch->token_ids, RAD_I32, T);
    if (!d.op_wstep.empty()) {
        const int64_t WS = g.max_seqs, GW = 4 * g.world, KR = dc.block * WS;
        RAD_ISSUE_N(c, d.op_wfill, KR, brows(d.wkeys, KR));
        for (int64_t l = 0; l < dc.block; ++l) {
            const int64_t r0 = l * WS;
            RAD_ISSUE_N(c, d.op_wstep[(size_t)l], S, brows(d.logits, N), anchor,
                        l ? brow_slice(d.wgath, (l - 1) * WS, S, GW) : RAD_NONE,
                        RAD_W(d.mk1), RAD_W(d.mk2), brow_slice(d.wkeys, r0, S, 4),
                        brows(d.tokens, S));
            RAD_ISSUE(c, d.op_wag, brow_slice(d.wkeys, r0, S, 4),
                      brow_slice(d.wgath, r0, S, GW));
        }
        RAD_ISSUE_N(c, d.op_wstep[(size_t)dc.block], S, brows(d.logits, N), anchor,
                    brow_slice(d.wgath, (dc.block - 1) * WS, S, GW), RAD_W(d.mk1), RAD_W(d.mk2),
                    RAD_NONE, brows(d.tokens, S));
        return;
    }
    if (d.op_wmarkov) {
        RAD_ISSUE_N(c, d.op_wmarkov, S, brows(d.logits, N), anchor, RAD_W(d.mk1), RAD_W(d.mk2),
                    brows(d.wts, S), brows(d.wtt, S), brows(d.tokens, S));
        return;
    }
    if (d.op_merge) {
        RAD_ISSUE_N(c, d.op_topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N),
                    brows(d.pairs, N));
        RAD_ISSUE(c, d.op_pgather, brows(d.pairs, N), brows(d.gath, N));
        RAD_ISSUE_N(c, d.op_merge, N, brows(d.gath, N), brows(d.cand_, N), brows(d.unary, N));
    } else {
        RAD_ISSUE_N(c, d.op_topk, N, brows(d.logits, N), brows(d.cand_, N), brows(d.unary, N));
    }
    RAD_ISSUE_N(c, d.op_select, S, brows(d.cand_, N), brows(d.unary, N), anchor,
                RAD_W(d.mk1), RAD_W(d.mk2), brows(d.tokens, S));
}

static void draft_pass(RadCtx* c, Model& m, const RadBatch* batch) {
    if (m.dsp.on) {
        const int64_t T = batch->n_tok;
        TilePlan tp{};
        if (batch->draft_pass < 0) {
            if (T > LingMla::kScratchRows && m.g.rope_mc && batch->rope_pos && batch->rope_mixed &&
                !prepare_tile_plan(c, m, batch, /*need_kda=*/false, &tp))
                return;
            dspark_context(c, m, batch, &tp);
        } else {
            dspark_query(c, m, batch);
        }
        return;
    }
    if (!m.have_mtp || batch->draft_pass == 1) {
        rad_step_fail(c, "bailing_hybrid MTP pass is not declared or has invalid round 1");
        return;
    }
    const int64_t T = batch->n_tok;
    TilePlan tp{};
    if (T > LingMla::kScratchRows && !prepare_tile_plan(c, m, batch, /*need_kda=*/false, &tp))
        return;
    m.mtp.step_inputs(c, batch);
    auto& l = m.draft;
    l.norm.step(c, T);
    if (batch->draft_pass < 0 && batch->n_draft_out <= 0) {
        l.attn.step(c, batch, false, /*kv_only=*/true, &tp);
        return;
    }
    l.attn.step(c, batch, false, false, &tp);
    m.mtp.step_join(c, batch, m.y);
    const int64_t hr = GlmMtp::head_rows(batch);
    if (m.op_shared_one) RAD_ISSUE_N(c, m.op_shared_one, hr, brows(m.mw.sgate, hr));
    if (hr > m.shexp_tok)
        moe_step_shexp_sliced_rows(c, l.moe, hr, m.shexp_tok, batch->vl_mask, 0, nullptr);
    else
        l.moe.step_rows(c, hr);
    m.mtp.step_head(c, batch, m.mtp_fold_moe ? m.act.x : 0);
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    const int64_t T = batch->n_tok, E = m.g.n_embd;
    if (batch->enc) {
        if (!m.vit.on) {
            rad_step_fail(c, "bailing_hybrid has no vision tower");
            return;
        }
        m.vit.step(c, batch);
        return;
    }
    if (batch->draft_pass) {
        draft_pass(c, m, batch);
        return;
    }
    TilePlan tp{};
    if ((T > LingMla::kScratchRows || (m.s.has_csa && T > LingMla::kCsaTileRows)) &&
        !prepare_tile_plan(c, m, batch, /*need_kda=*/true, &tp))
        return;
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.media) m.mrows.step(c, batch, m.x, T);
    if (m.embed_ar && (!m.fold_ar || !m.layers[0].norm.takes_ar(T)))
        RAD_ISSUE_N(c, m.embed_ar, T * E, brows(m.x, T), RAD_NONE);
    if (m.op_shared_one) RAD_ISSUE_N(c, m.op_shared_one, T, brows(m.mw.sgate, T));
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const Layer& l = m.layers[i];
        l.norm.step(c, T);
        const bool skip_ar =
            m.fold_ar && (l.dense ? l.mlp.nq_h.takes_ar(T) : l.moe.nq_h.takes_ar(T));
        if (l.mla)
            l.attn.step(c, batch, skip_ar, false, &tp);
        else
            l.kda.step(c, batch, skip_ar, &tp);
        if (l.op_add) RAD_ISSUE_N(c, l.op_add, T, brows(m.x, T), brows(m.y, T), brows(m.x, T));
        dump(c, batch, m.x, E, (int)i, "attn");
        if (l.dense) {
            if (T > m.dense_tok) mlp_step_chunked(c, l.mlp, batch, m.dense_tok);
            else                 l.mlp.step(c, batch);
        } else {
            if (T > m.shexp_tok)
                moe_step_shexp_sliced_rows(c, l.moe, T, m.shexp_tok, batch->vl_mask,
                                           batch->ckpt_cut, batch->ckpt_cu);
            else
                l.moe.step(c, batch);
        }
        dump(c, batch, m.x, E, (int)i, "ffn");
        if (m.dsp.on) {
            const auto& taps = m.dsp.cfg.taps;
            for (size_t k = 0; k < taps.size(); ++k)
                if (taps[k] == (int)i)
                    RAD_ISSUE_N(c, m.dsp.op_tap_copy, T, brows(m.x, T),
                                bcol(m.dsp.taps_buf, (int64_t)k * E, E, T));
        }
    }
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out),
                    RAD_W(m.head), brows(m.logits, batch->n_out));
    }
}

/* The default draft depth for `--num-speculative-tokens auto`: GlmMtp's operating point, when the
 * checkpoint carries its one MTP layer. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    if (const int64_t blk = cfg(meta, "draft.dspark_config.block_size", 0); blk > 0)
        out->draft_depth = (int)blk;
    else if (cfg(meta, "num_nextn_predict_layers", 0) == 1)
        out->draft_depth = GlmMtp::kDepth;
    out->shape_probe_ok = 1;      /* declare() writes scratch under shape_probe */
    out->ckpt_snap_ok = 1;        /* KdaState snapshots linear + conv state at ckpt_cut */
    out->kv_fp8_ok = 1;
    out->state_f16_ok = 1;
    const char* ch = std::getenv("RADIANCE_LING_CHAIN");
    if (!ch || std::strcmp(ch, "0") != 0) out->chain_pays = RAD_CHAIN_ALWAYS;
    return RAD_OK;
}

}  /* namespace bailing_hybrid */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(bailing_hybrid)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(bailing_hybrid, "0.1.0",
                       "Ling-3.0 (bailing_hybrid): KDA and dense latent attention, group-routed experts",
                       { "bailinghybrid", "",              0,                         0 },
                       { "bailinghybrid", "gguf_ftype_7",  RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "bailinghybrid", "gguf_ftype_15", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "bailinghybrid", "gguf_ftype_17", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "bailinghybrid", "gguf_ftype_18", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
                       { "bailinghybrid", "gguf_ftype_25", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
