/* Ling-3.0's declaration and step (arch/bailing_hybrid), without a GPU or checkpoint: the IQ8R
 * container data/recipes/ling-3.0-tiny-iq8r.recipe makes, at one and two ranks, and the bf16 and
 * four-bit containers, tiny and flash (with its MTP layer). */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "rad_plugin.h"
#include "../arch/bailing_hybrid/bailing_hybrid.cpp"

using namespace rad_fake;

namespace {

/* Ling-3.0-tiny's configuration as rad-convert records it. */
MetaKV tiny_meta() {
    RadModelMeta m{};
    m.arch_id = "bailinghybrid";
    m.name = "test-ling-tiny";
    m.quant = "";
    m.n_layers = 24;
    m.n_embd = 1536;
    m.n_head = 16;
    m.n_head_kv = 16;
    m.head_dim = 128;
    m.n_ff = 4608;
    m.n_vocab = 157184;
    m.n_ctx_train = 131072;
    m.rms_eps = 1e-6f;
    m.rope_theta = 6e6f;
    m.n_expert = 128;
    m.n_expert_used = 8;
    MetaKV k(m);
    k.set("num_attention_heads", "16").set("head_dim", "128").set("qk_nope_head_dim", "128")
     .set("qk_rope_head_dim", "64").set("v_head_dim", "128").set("kv_lora_rank", "512")
     .set("num_experts", "128").set("num_experts_per_tok", "8").set("n_group", "8")
     .set("topk_group", "4").set("moe_intermediate_size", "512")
     .set("moe_shared_expert_intermediate_size", "512").set("num_shared_experts", "1")
     .set("intermediate_size", "4608").set("first_k_dense_replace", "1")
     .set("layer_group_size", "4").set("short_conv_kernel_size", "4").set("q_lora_rank", "256")
     .set("kda_lower_bound", "-5").set("routed_scaling_factor", "2.5").set("no_kda_lora", "1")
     .set("kda_safe_gate", "1").set("rope_interleave", "1")
     .set("gated_attention_proj_granularity_type", "head_wise").set("score_function", "sigmoid")
     .set("num_nextn_predict_layers", "0").set("norm_topk_prob", "1");
    return k;
}

/* Ling-3.0-flash's: 42 layers of 2560, MLA every sixth with no query LoRA, two dense layers, 512
 * experts of 768, the SwiGLU clamped in the last layers, one MTP layer. */
MetaKV flash_meta() {
    MetaKV k = tiny_meta();
    k.m.name = "test-ling-flash";
    k.m.n_layers = 42;
    k.m.n_embd = 2560;
    k.m.n_head = 32;
    k.m.n_head_kv = 32;
    k.m.n_ff = 6144;
    k.m.n_expert = 512;
    std::string routed, shared;
    for (int l = 0; l < 42; ++l) {
        routed += std::string(l ? "," : "") + (l >= 35 ? "4" : "0");
        shared += std::string(l ? "," : "") + (l >= 40 ? "7" : l >= 34 ? "5" : "0");
    }
    k.set("num_attention_heads", "32").set("num_experts", "512")
     .set("moe_intermediate_size", "768").set("moe_shared_expert_intermediate_size", "768")
     .set("intermediate_size", "6144").set("first_k_dense_replace", "2")
     .set("layer_group_size", "6").set("q_lora_rank", "0").set("num_nextn_predict_layers", "1")
     .set("expert_swiglu_limit_list", routed.c_str())
     .set("share_expert_swiglu_limit_list", shared.c_str());
    return k;
}

/* IQ8R as libquant states it: int8 codes rotated by fwht128, a u8 scale per [1 x 256] of K under
 * a bf16 scale a row. */
RadEncoding iq8r() {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* Int8 rotated by fwht128 at a bf16 scale a (row, 128 of K): the experts' form. */
RadEncoding i8h() {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

const RadEncoding kI4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);

/* data/recipes/ling-3.0-tiny-iq8r.recipe's encodings by declared name, every other weight plain
 * bf16. `attn_gate.weight` is the KDA output gate; the MLA's head gate is `attn_head_gate`. */
void iq8r_encs(RadBuilder* b) {
    b->encs.clear();
    for (const char* t : { "ffn_gate_up_exps", "ffn_down_exps", "ffn_down_shexp" })
        b->encs.push_back({ t, i8h() });
    for (const char* t : { "attn_qkv.weight", "attn_forget.weight", "attn_gate.weight",
                           "attn_output.weight", "ffn_gate_up.weight", "ffn_down.weight",
                           "ffn_gate_up_shexp" })
        b->encs.push_back({ t, iq8r() });
    b->encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

/* data/recipes/ling-3.0-flash-iq8r-w4nl64.recipe's: the IQ8R trunk of iq8r_encs with the routed
 * experts as rotated four-bit codes into the w4nl codebook, an E4M3 scale a (row, 64 of K) under
 * one f32. */
void flash_w4nl64_encs(RadBuilder* b) {
    iq8r_encs(b);
    RadEncoding w4{};
    rad_enc_clear(&w4);
    rad_enc_copy_str(w4.scheme, "affine");
    rad_enc_add_plane(&w4, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&w4, "scale", RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&w4, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&w4, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(w4.transform, "fwht128");
    for (auto& e : b->encs)
        if (e.first == "ffn_gate_up_exps" || e.first == "ffn_down_exps") e.second = w4;
}

/* data/recipes/ling3-w4a8-rtn.recipe's: four-bit routed experts, everything else bf16. */
void w4_encs(RadBuilder* b) {
    b->encs.clear();
    b->encs.push_back({ "ffn_gate_up_exps", kI4 });
    b->encs.push_back({ "ffn_down_exps", kI4 });
    b->encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

/* The bf16 checkpoint. */
void bf16_encs(RadBuilder* b) {
    b->encs.clear();
    b->encs.push_back({ "", rad_enc_plain(RAD_BF16) });
}

bool is_mla(int l) { return (l + 1) % 4 == 0; }

const std::string& wname(const RadBuilder& b, rad_weight w) { return b.weights[w - 1].name; }

/* The buffer a name declared, 0 if none. */
rad_buf buf(const RadBuilder& b, const char* n) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == n) return (rad_buf)(i + 1);
    return 0;
}

/* graph_hash with the name maps in declared-name order (stable, so maps that extend one name keep
 * theirs): where among the other declarations a map is made (the trunk probe maps layer 0's
 * q|k|v ahead of the buffers) is not part of what the core builds from it. */
uint64_t graph_hash_maps_by_name(const RadBuilder& b0) {
    RadBuilder b = b0;
    std::stable_sort(b.maps.begin(), b.maps.end(),
                     [](const RecMap& x, const RecMap& y) { return x.declared < y.declared; });
    return graph_hash(b);
}

/* The MLA prefill's scratch holds four sequence slots; the tests declare the largest servable
 * deployment. */
RadBuildCtx ling_ctx(int rank = 0, int world = 1) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_seqs = 4;
    return c;
}

/* A decode step, a prefill of two prompts and a mixed step, each pass clean. */
void steps_lint_clean(RadBuilder& b, int rank, int world) {
    const auto dc = kit(b, { 1, 1, 1 }, {});
    const auto pf = kit(b, {}, { 64, 100 }, 0);
    const auto mx = kit(b, { 1, 1 }, { 120 }, 300);
    for (const Kit* k : { dc.get(), pf.get(), mx.get() }) {
        auto v = run_passes(b, bailing_hybrid::step, { k }, rank, world);
        CHECK_PASSES(b, v);
    }
}

}  /* namespace */

/* The IQ8R container at one rank and both ranks of two: every trunk linear the recipe quantises is
 * one gemm_nt_q at i8a8h, its N and K this rank's, reading the codes of the producer that feeds it
 * at that producer's group; the linears the recipe keeps bf16 are gemm_nt over the norm's bf16
 * output; the grouped GEMMs are the int8 rows. No E4M3 code and no unrotated int8 quantiser
 * exist, and no linear quantises its own input. */
TEST(iq8r_container_declares_the_rotated_int8_trunk) {
    for (int world : { 1, 2 })
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = tiny_meta();
            RadBuilder b;
            iq8r_encs(&b);
            RadBuildCtx ctx = ling_ctx(rank, world);
            REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
            const bailing_hybrid::Model& m = bailing_hybrid::g_model[rank];
            CHECK(m.trunk_rot);
            CHECK(m.norm_fed);
            CHECK_EQ(m.trunk_g8, 256);
            const int64_t H = 16 / world, W = 128 * H, FF = 4608 / world, SH = 512 / world,
                          EX = 512 / world;
            const rad_buf normed = buf(b, "normed"), nq = buf(b, "normed.q8"),
                          ns = buf(b, "normed.s8"), kq = buf(b, "kda_out.q8"),
                          vq = buf(b, "mla_value.q8"), dq = buf(b, "dense_ff.q8"),
                          sq = buf(b, "shared_ff.q8"), eq = buf(b, "expert_ff.q8"),
                          qa = buf(b, "mla_q_a");
            REQUIRE(normed && nq && ns && kq && vq && dq && sq && eq && qa);
            CHECK_EQ(m.act.q8, (uint32_t)nq);

            /* ---- each quantised linear: N, K, group, the codes it reads. */
            struct Want { int64_t N, K, group; rad_buf in; int n; };
            std::map<std::string, Want> want;
            for (int l = 0; l < 24; ++l) {
                char n[96];
                if (is_mla(l)) {
                    std::snprintf(n, sizeof n, "blk.%d.attn_output.weight", l);
                    want[n] = { 1536, H * 128, 256, vq, 0 };
                } else {
                    std::snprintf(n, sizeof n, "blk.%d.attn_qkv.weight", l);
                    want[n] = { 3 * W, 1536, 256, nq, 0 };
                    std::snprintf(n, sizeof n, "blk.%d.attn_forget.weight", l);
                    want[n] = { W, 1536, 256, nq, 0 };
                    std::snprintf(n, sizeof n, "blk.%d.attn_gate.weight", l);
                    want[n] = { W, 1536, 256, nq, 0 };
                    std::snprintf(n, sizeof n, "blk.%d.attn_output.weight", l);
                    want[n] = { 1536, W, 256, kq, 0 };
                }
                if (l == 0) {
                    want["blk.0.ffn_gate_up.weight"] = { 2 * FF, 1536, 256, nq, 0 };
                    want["blk.0.ffn_down.weight"] = { 1536, FF, 256, dq, 0 };
                } else {
                    std::snprintf(n, sizeof n, "blk.%d.ffn_gate_up_shexp.weight", l);
                    want[n] = { 2 * SH, 1536, 256, nq, 0 };
                    std::snprintf(n, sizeof n, "blk.%d.ffn_down_shexp.weight", l);
                    want[n] = { 1536, SH, 128, sq, 0 };
                }
            }
            int q = 0;
            for (const auto& o : b.ops) {
                if (o.op != "gemm_nt_q") continue;
                ++q;
                CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
                REQUIRE(!o.w.empty());
                auto it = want.find(wname(b, o.w[0]));
                REQUIRE(it != want.end());
                Want& x = it->second;
                ++x.n;
                CHECK_EQ(pint(&o, "N"), x.N);
                CHECK_EQ(pint(&o, "K"), x.K);
                CHECK_EQ(pint(&o, "group"), x.group);
                CHECK(in(o.reads, x.in));
            }
            CHECK_EQ(q, 18 * 4 + 6 + 2 + 23 * 2);
            for (const auto& [name, x] : want) CHECK_EQ(x.n, 1);

            /* ---- the linears the recipe keeps bf16, over the norm's bf16 output (the query parts
             * over the LoRA's normed latent). */
            int keep = 0;
            for (const auto& o : b.ops) {
                if (o.op != "gemm_nt" || o.w.empty()) continue;
                const std::string& n = wname(b, o.w[0]);
                const bool lora = n.find("attn_q_rope") != std::string::npos ||
                                  n.find("attn_q_nope") != std::string::npos;
                if (n.find("attn_beta") == std::string::npos &&
                    n.find("attn_q_a.") == std::string::npos &&
                    n.find("attn_kv_a.") == std::string::npos &&
                    n.find("attn_head_gate") == std::string::npos && !lora)
                    continue;
                ++keep;
                CHECK_EQ(pstr(&o, "dtype"), std::string("bf16"));
                CHECK(in(o.reads, lora ? qa : normed));
                CHECK(!in(o.reads, nq));
            }
            CHECK_EQ(keep, 18 + 6 * 5);

            /* ---- the producers and their groups. */
            int norms = 0, outq = 0, dense = 0, shared = 0, routed = 0;
            for (const auto& o : b.ops) {
                if (o.op == "rmsnorm_had_quant_i8g") {
                    ++norms;
                    CHECK_EQ(pint(&o, "group"), 256);
                    CHECK_EQ(pint(&o, "n"), 1536);
                    CHECK(in(o.writes, nq) && in(o.writes, ns) && in(o.writes, normed));
                } else if (o.op == "had_quant_act_i8g" ||
                           o.op == "gdn_gated_rmsnorm_had_quant_i8g") {
                    ++outq;
                    CHECK_EQ(pint(&o, "group"), 256);
                    const bool kda = in(o.writes, kq);
                    CHECK(kda || in(o.writes, vq));
                    CHECK_EQ(pint(&o, "n"), kda ? W : H * 128);
                } else if (o.op == "gated_had_quant_i8g") {
                    if (in(o.writes, dq)) {
                        ++dense;
                        CHECK_EQ(pint(&o, "group"), 256);
                        CHECK_EQ(pint(&o, "n"), FF);
                    } else if (in(o.writes, sq)) {
                        ++shared;
                        CHECK_EQ(pint(&o, "group"), 128);
                        CHECK_EQ(pint(&o, "n"), SH);
                    } else {
                        CHECK(in(o.writes, eq));
                        ++routed;
                        CHECK_EQ(pint(&o, "group"), 128);
                        CHECK_EQ(pint(&o, "n"), EX);
                    }
                }
            }
            CHECK_EQ(norms, 48);
            CHECK_EQ(outq, 18 + 6);
            CHECK_EQ(dense, 1);
            CHECK_EQ(shared, 23);
            CHECK_EQ(routed, 23);
            CHECK_EQ(count_op(b, "ar_rmsnorm_had_quant_i8g"), world == 2 ? 48 : 0);
            for (const char* op : { "rmsnorm_quant_fp8", "ar_rmsnorm_quant_fp8",
                                    "quant_act_fp8", "quant_act_i8g",
                                    "gated_quant_fp8", "had_quant_act_fp8", "gated_had_quant_fp8",
                                    "swiglu_step", "silu_mul" })
                CHECK_EQ(count_op(b, op), 0);
            for (const char* n : { "normed.q", "kda_out.q", "mla_value.q", "mla_q_a.q",
                                   "dense_ff.q", "shared_ff.q", "expert_ff.q", "normed_rot.q",
                                   "normed_rot.q8" })
                CHECK(find_b(b, n) == nullptr);

            /* ---- the routed experts: rotated int8 rows, gate_up over the norm's codes at 256,
             * down over the gated product's at 128, each rank a slice of every expert. */
            int gu = 0, dn = 0;
            for (const auto& o : b.ops) {
                if (o.op != "moe_gemm_q") continue;
                CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
                const bool token = pstr(&o, "a_order") == "token";
                CHECK_EQ(pint(&o, "a_group"), token ? 256 : 128);
                CHECK(in(o.reads, token ? nq : eq));
                CHECK_EQ(pint(&o, "N"), token ? 2 * EX : 1536);
                CHECK_EQ(pint(&o, "K"), token ? 1536 : EX);
                CHECK_EQ(pint(&o, "n_expert"), 128);
                (token ? gu : dn) += 1;
            }
            CHECK_EQ(gu, 23);
            CHECK_EQ(dn, 23);
            const RecWeight* e0 = find_w(b, "blk.1.ffn_gate_up_exps.127.weight");
            REQUIRE(e0 != nullptr);
            CHECK_EQ(e0->d.dtype, (uint32_t)RAD_I8);
            CHECK_EQ((int)e0->d.shard, (int)RAD_SHARD_ROW);
            steps_lint_clean(b, rank, world);
        }
}

/* The IQ8R container shards as the bf16 one does: every weight both declare outside the routed
 * experts is split the same way, and the collectives are the same standalone all-reduces (the plugin's norms take no
 * collective, so no `ar_` norm is declared at two ranks). */
TEST(iq8r_container_follows_the_plugins_sharding) {
    for (int world : { 1, 2 }) {
        MetaKV mk = tiny_meta();
        RadBuilder q, f;
        iq8r_encs(&q);
        bf16_encs(&f);
        RadBuildCtx cq = ling_ctx(0, world), cf = ling_ctx(0, world);
        cf.slot_base = 4;
        REQUIRE_EQ(bailing_hybrid::declare(&q, mk.meta(), &cq), RAD_OK);
        REQUIRE_EQ(bailing_hybrid::declare(&f, mk.meta(), &cf), RAD_OK);
        int same = 0;
        for (const RecWeight& w : q.weights) {
            const RecWeight* o = find_w(f, w.name);
            if (!o || w.name.find("_exps.") != std::string::npos) continue;
            ++same;
            CHECK_EQ(w.d.shard, o->d.shard);
            CHECK_EQ(w.d.n_row_parts, o->d.n_row_parts);
        }
        CHECK(same > 300);
        CHECK_EQ(count_op(q, "all_reduce"), count_op(f, "all_reduce"));
        CHECK_EQ(count_op(q, "all_reduce"), world == 2 ? 1 + 24 + 24 : 0);
        /* Rotated int8 experts are a slice of every expert on each rank, where bf16 ones are
         * whole on one. */
        CHECK(find_w(q, "blk.1.ffn_gate_up_exps.0.weight") != nullptr);
        CHECK(find_w(q, "blk.1.ffn_gate_up_exps.127.weight") != nullptr);
    }
}

/* Where no loaded library serves the rotating norm (a CPU-only engine), the norms write E4M3
 * codes no linear reads, every int8 trunk linear quantises the norm's bf16 output itself at the
 * trunk's group, and the routed gate_up reads a rotated int8 copy written once a layer at 128. */
TEST(iq8r_container_without_the_rotating_norm_quantises_each_input) {
    for (int world : { 1, 2 }) {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        b.undeclared.insert("rmsnorm_had_quant_i8g");
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, world);
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK(bailing_hybrid::g_model[0].trunk_rot);
        CHECK(!bailing_hybrid::g_model[0].norm_fed);
        CHECK_EQ(count_op(b, "rmsnorm_quant_fp8"), 48);
        const rad_buf normed = buf(b, "normed"), hr = buf(b, "normed_rot.q8");
        REQUIRE(hr != 0);
        int own = 0, copy = 0;
        for (const auto& o : b.ops) {
            if (o.op == "had_quant_act_i8g" && in(o.reads, normed)) {
                const bool c = in(o.writes, hr);
                (c ? copy : own) += 1;
                CHECK_EQ(pint(&o, "group"), c ? 128 : 256);
            }
            if (o.op == "moe_gemm_q" && pstr(&o, "a_order") == "token") {
                CHECK_EQ(pint(&o, "a_group"), 128);
                CHECK(in(o.reads, hr));
            }
        }
        /* q|k|v, forget and gate on 18 layers, the dense gate_up, 23 shared gate_ups. */
        CHECK_EQ(own, 18 * 3 + 1 + 23);
        CHECK_EQ(copy, 23);
        steps_lint_clean(b, 0, world);
    }
}

/* A shared expert whose down projection is stored IQ8R too takes its input codes at 256. */
TEST(iq8r_shared_down_sets_its_inputs_group) {
    MetaKV mk = tiny_meta();
    RadBuilder b;
    iq8r_encs(&b);
    b.encs.insert(b.encs.begin(), { "ffn_down_shexp", iq8r() });
    RadBuildCtx ctx = ling_ctx();
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const rad_buf sq = buf(b, "shared_ff.q8");
    int n = 0;
    for (const auto& o : b.ops)
        if (o.op == "gated_had_quant_i8g" && in(o.writes, sq)) {
            CHECK_EQ(pint(&o, "group"), 256);
            ++n;
        }
    CHECK_EQ(n, 23);
    CHECK_EQ(find_b(b, "shared_ff.s8")->d.shape[1], 2);
}

/* The bf16 and four-bit containers at one rank and both ranks of two, tiny and flash (with its
 * MTP layer under speculation), pinned by their graphs' fingerprints: no int8 op, E4M3 codes from
 * the norms, and the four-bit experts reading the norm's E4M3 pair at w4a8. */
TEST(bf16_and_four_bit_containers_keep_their_graphs) {
    struct Case { bool flash, w4; int world, rank; uint64_t hash; };
    /* Hash pins reflect Step 2A LayerFold + ar_rmsnorm fusion + shared_one_external +
     * mw.ecnt RAD_BUF_PERSIST + world=2 decode decl_prefetch beside all-reduce +
     * native BF16 glm_router.weight with w_dtype="bf16" when stored BF16 +
     * Subtask 2B router_fuse = 1 (router_sigmoid_group_topk_scatter) +
     * v3.4.0 mw.sgate RAD_BUF_PERSIST + GlmMtp op_copy removal + RADIANCE_MTP_EH_SHARD=1 +
     * L72 d.moe AR+RMSNorm fold into mt.op_norm +
     * v3.5.0 step-local final_hidden and mtp.hidden declared RAD_BUF_TRANSIENT. */
    const Case cases[] = {
        { false, false, 1, 0, 1810042226454931521ull },
        { false, false, 2, 0, (uint64_t)-6347880323009095430LL },
        { false, false, 2, 1, 4899483579004136406ull },
        { false, true,  1, 0, 836352296637736074ull },
        { false, true,  2, 0, (uint64_t)-5349260780499004398LL },
        { false, true,  2, 1, 1454700104480209846ull },
        { true,  false, 1, 0, 8053079499890442881ull },
        { true,  false, 2, 0, 2627782988976076319ull },
        { true,  false, 2, 1, 5633025942188800161ull },
        { true,  true,  1, 0, 1729522443370732462ull },
        { true,  true,  2, 0, (uint64_t)-7334877056842169528LL },
        { true,  true,  2, 1, (uint64_t)-3800832845097007980LL },
    };
    for (const Case& c : cases) {
        MetaKV mk = c.flash ? flash_meta() : tiny_meta();
        RadBuilder b;
        if (c.w4) w4_encs(&b); else bf16_encs(&b);
        RadBuildCtx ctx = ling_ctx(c.rank, c.world);
        if (c.flash) ctx.max_spec = 3;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        const bailing_hybrid::Model& m = bailing_hybrid::g_model[c.rank];
        CHECK(!m.trunk_rot);
        CHECK_EQ(m.have_mtp, c.flash);
        CHECK_EQ(graph_hash_maps_by_name(b), c.hash);
        for (const auto& lay : m.layers)
            if (lay.mla && lay.attn.op_expand_paged && lay.attn.op_attn_partial_noncausal)
                CHECK(lay.attn.op_expand_paged < lay.attn.op_attn_partial_noncausal);
        CHECK(count_op(b, "rmsnorm_quant_fp8") > 0);
        for (const char* op : { "rmsnorm_had_quant_i8g", "had_quant_act_i8g",
                                "gated_had_quant_i8g", "gemm_nt_q" })
            CHECK_EQ(count_op(b, op), 0);
        if (c.w4) {
            const rad_buf nq = buf(b, "normed.q");
            int moe = 0;
            for (const auto& o : b.ops)
                if (o.op == "moe_gemm_q") {
                    CHECK_EQ(pstr(&o, "dtype"), std::string("w4a8"));
                    if (pstr(&o, "a_order") == "token") CHECK(in(o.reads, nq));
                    ++moe;
                }
            CHECK_EQ(moe, 2 * (c.flash ? 41 : 23));
        }
        if (!c.flash) steps_lint_clean(b, c.rank, c.world);
    }
}

/* What the plugin refuses by name: a rotated trunk over unrotated experts, rotated int8 experts
 * under an unrotated trunk, and the tiny IQ8R trunk at four ranks, whose 1152-column dense slice
 * cuts a 256-column scale group. */
TEST(refuses_mismatched_forms) {
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        iq8r_encs(&b);
        for (auto& e : b.encs)
            if (e.first == "ffn_gate_up_exps" || e.first == "ffn_down_exps") e.second = kI4;
        RadBuildCtx ctx = ling_ctx();
        CHECK_EQ(stderr_of_rc([&] { return bailing_hybrid::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        w4_encs(&b);
        for (auto& e : b.encs)
            if (e.first == "ffn_gate_up_exps" || e.first == "ffn_down_exps") e.second = i8h();
        RadBuildCtx ctx = ling_ctx();
        CHECK_EQ(stderr_of_rc([&] { return bailing_hybrid::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 4);
        CHECK_EQ(stderr_of_rc([&] { return bailing_hybrid::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
}

/* Decompressed MLA prefill enables when max-num-seqs <= 4 and all decomp ops are declared,
 * passing scale = 1/sqrt(192) to attn_partial and in_dim = 256 to mla_gate_slice. Above 4
 * sequences or when a backend lacks decomp ops (libr3d, libhalo, libref), the plugin falls back
 * cleanly to absorbed mla_attn_paged without declaring decomp ops. */
TEST(decomp_prefill_gating_and_fallback) {
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx();
        ctx.max_seqs = 5;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const auto& lay : bailing_hybrid::g_model[0].layers)
            if (lay.mla) CHECK(!lay.attn.prefill_decomp);
        CHECK_EQ(count_op(b, "mla_q_pack"), 0);
        CHECK_EQ(count_op(b, "attn_partial"), 0);
        steps_lint_clean(b, 0, 1);
    }
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx();
        ctx.max_tok = 8193;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        int mla_layers = 0;
        for (const auto& lay : bailing_hybrid::g_model[0].layers)
            if (lay.mla) {
                CHECK(lay.attn.prefill_decomp);
                ++mla_layers;
            }
        CHECK_EQ(mla_layers, 6);
        CHECK_EQ(count_op(b, "mla_q_pack"), 6);
        CHECK_EQ(count_op(b, "attn_partial"), 12);
        const RecBuf* qp = find_b(b, "blk.3.mla_q_padded");
        REQUIRE(qp != nullptr);
        CHECK_EQ(qp->d.shape[0], 8192);
        steps_lint_clean(b, 0, 1);
    }
    {
        MetaKV mk = tiny_meta();
        RadBuilder b;
        b.undeclared.insert("mla_q_pack");
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx();
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const auto& lay : bailing_hybrid::g_model[0].layers)
            if (lay.mla) CHECK(!lay.attn.prefill_decomp);
        CHECK_EQ(count_op(b, "mla_q_pack"), 0);
        CHECK_EQ(count_op(b, "attn_partial"), 0);
        steps_lint_clean(b, 0, 1);
    }
    for (int world : { 1, 2, 4 }) {
        MetaKV mk = flash_meta();
        RadBuilder b;
        w4_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, world);
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        int mla_layers = 0;
        for (const auto& lay : bailing_hybrid::g_model[0].layers)
            if (lay.mla) {
                CHECK(lay.attn.prefill_decomp);
                ++mla_layers;
            }
        CHECK_EQ(mla_layers, 7);
        CHECK_EQ(count_op(b, "mla_q_pack"), 7);
        CHECK_EQ(count_op(b, "attn_partial"), 14);
        CHECK_EQ(count_op(b, "mla_gate_slice"), 7);
        const double want_scale = 1.0 / std::sqrt(192.0);
        for (const auto& o : b.ops) {
            if (o.op == "attn_partial") {
                const RecParam* sc = param(&o, "scale");
                REQUIRE(sc != nullptr);
                CHECK(std::fabs(sc->dval - want_scale) < 1e-12);
            }
            if (o.op == "mla_gate_slice") {
                const RecParam* id = param(&o, "in_dim");
                REQUIRE(id != nullptr);
                CHECK_EQ(id->ival, 256LL);
            }
        }
        steps_lint_clean(b, 0, world);
        /* A pure decode/verify pass with T >= 64 must stay on absorbed mla_attn_paged, while a
         * mixed pass with history uses decompressed prefill and passes a 2-element [offset, rows]
         * host pair to mla_expand_paged. */
        {
            MetaKV mk_v = flash_meta();
            mk_v.drop("num_nextn_predict_layers");
            RadBuilder bv;
            w4_encs(&bv);
            RadBuildCtx ctx_v = ling_ctx(0, world);
            ctx_v.max_spec = 15;
            REQUIRE_EQ(bailing_hybrid::declare(&bv, mk_v.meta(), &ctx_v), RAD_OK);
            const auto dc64 = kit(bv, { 16, 16, 16, 16 }, {});
            auto vd = run_passes(bv, bailing_hybrid::step, { dc64.get() }, 0, world);
            CHECK_PASSES(bv, vd);
            int dc_qpack = 0;
            for (const auto& is : vd[0]->issues)
                if (is.op > 0 && bv.ops[is.op - 1].op == "mla_q_pack") ++dc_qpack;
            CHECK_EQ(dc_qpack, 0);
        }

        const auto mx = kit(b, { 1, 1 }, { 120 }, 300);
        auto vm = run_passes(b, bailing_hybrid::step, { mx.get() }, 0, world);
        CHECK_PASSES(b, vm);
        int mx_qpack = 0, mx_exp = 0;
        for (const auto& is : vm[0]->issues) {
            if (is.op <= 0) continue;
            const std::string& opname = b.ops[is.op - 1].op;
            if (opname == "mla_q_pack") ++mx_qpack;
            if (opname == "mla_expand_paged") {
                ++mx_exp;
                REQUIRE(is.opd.size() >= 6);
                CHECK_EQ(is.opd[5].kind, (uint8_t)RAD_OPK_RAW);
                CHECK_EQ(is.opd[5].dtype, (uint32_t)RAD_I32);
                CHECK_EQ(is.opd[5].rows, 2LL);
                CHECK_EQ(is.opd[5].cols, 0LL);
            }
        }
        CHECK_EQ(mx_qpack, 7);
        CHECK_EQ(mx_exp, 7);
    }
}

/* Flash's IQ8R trunk with the clamp lists cut declares, MTP layer included: the drafter's MLA and
 * routed feed-forward read the trunk's codes like any trunk layer. */
TEST(flash_iq8r_without_clamps_declares_its_drafter_on_the_int8_trunk) {
    for (int world : { 1, 2 }) {
        MetaKV mk = flash_meta();
        mk.drop("expert_swiglu_limit_list").drop("share_expert_swiglu_limit_list");
        RadBuilder b;
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, world);
        ctx.max_spec = 3;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
        CHECK(m.trunk_rot);
        CHECK(m.have_mtp);
        const RecWeight* d = find_w(b, "blk.42.attn_output.weight");
        REQUIRE(d != nullptr);
        CHECK_EQ(d->d.dtype, (uint32_t)RAD_I8);
        /* 40 routed layers and the drafter's; two norms a layer. */
        CHECK_EQ(count_op(b, "moe_gemm_q"), 2 * 41);
        CHECK_EQ(count_op(b, "rmsnorm_had_quant_i8g"), 2 * 43);
    }
}

/* Flash's IQ8R trunk with its clamp lists declares at one, two and four ranks. Each clamped gated
 * product (routed in layers 35-41, shared in 34-41) is two launches: the clamp into the bf16 plane
 * (swiglu_step) and the rotating int8 quantiser reading it (had_quant_act_i8g, at the 128-column
 * group of the int8 down projection that reads the codes). Against the same container without
 * the clamp lists, those 15 gated_had_quant_i8g become 15 such pairs and no other op changes; no
 * unrotated int8 and no E4M3 quantiser exists, and the steps run lint-clean. */
TEST(flash_iq8r_clamps_its_gated_products_then_quantises_them_rotated) {
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV plain = flash_meta();
            plain.drop("expert_swiglu_limit_list").drop("share_expert_swiglu_limit_list");
            RadBuilder b0;
            iq8r_encs(&b0);
            RadBuildCtx c0 = ling_ctx(rank, world);
            REQUIRE_EQ(bailing_hybrid::declare(&b0, plain.meta(), &c0), RAD_OK);
            MetaKV mk = flash_meta();
            RadBuilder b;
            iq8r_encs(&b);
            RadBuildCtx ctx = ling_ctx(rank, world);
            REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
            CHECK(bailing_hybrid::g_model[0].trunk_rot);
            CHECK_EQ(count_op(b, "swiglu_step"), 0);
            CHECK_EQ(count_op(b, "had_quant_act_i8g"), count_op(b0, "had_quant_act_i8g"));
            CHECK_EQ(count_op(b, "gated_had_quant_i8g"), count_op(b0, "gated_had_quant_i8g"));
            CHECK_EQ(b.ops.size(), b0.ops.size());
            CHECK_EQ(count_op(b, "quant_act_i8g"), 0);
            CHECK_EQ(count_op(b, "quant_act_fp8"), 0);
            CHECK_EQ(count_op(b, "swiglu_clamped"), 0);
            int fused_step = 0;
            for (const RecOp& o : b.ops) {
                if (o.op != "gated_had_quant_i8g" || pstr(&o, "act") != "silu_step") continue;
                ++fused_step;
                const RecParam* g = param(&o, "group");
                const RecParam* gc = param(&o, "gate_cap");
                const RecParam* uc = param(&o, "up_cap");
                REQUIRE(g && gc && uc);
                CHECK_EQ(g->ival, 128LL);
                CHECK(gc->dval > 0.0 && gc->dval == uc->dval);
            }
            CHECK_EQ(fused_step, 15);
            steps_lint_clean(b, rank, world);
        }
    }
    /* When gated_had_quant_i8g is undeclared, clamped layers fall back to swiglu_step +
     * quantiser (had_quant_act_i8g for the 7 routed layers, quant_act_fp8 for the 8 shared). */
    {
        MetaKV mk = flash_meta();
        RadBuilder b;
        b.undeclared.insert("gated_had_quant_i8g");
        iq8r_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 1);
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "swiglu_step"), 15);
        int fb_i8 = 0, fb_fp8 = 0;
        for (size_t i = 0; i + 1 < b.ops.size(); ++i) {
            if (b.ops[i].op != "swiglu_step") continue;
            if (b.ops[i + 1].op == "had_quant_act_i8g") ++fb_i8;
            else if (b.ops[i + 1].op == "quant_act_fp8") ++fb_fp8;
        }
        CHECK_EQ(fb_i8, 7);
        CHECK_EQ(fb_fp8, 8);
    }
}

/* The flash recipe's own container: the routed experts are the w4nl codebook at 64 of K, read
 * against the trunk's rotated int8 codes (moe_gemm_q or moe_gemm_q_mod4 at w4nl64a8i8h). The
 * clamped layers take the fused gated_had_quant_i8g(act="silu_step") at every rank of
 * one, two and four. */
TEST(flash_iq8r_with_w4nl64_experts_declares_with_its_clamps) {
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = flash_meta();
            RadBuilder b;
            flash_w4nl64_encs(&b);
            REQUIRE(rad_enc_valid(&b.encs[0].second));
            RadBuildCtx ctx = ling_ctx(rank, world);
            REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
            CHECK(bailing_hybrid::g_model[0].trunk_rot);
            int routed = 0, fused_step = 0;
            for (const RecOp& o : b.ops) {
                /* moe_gemm_q, and its four-class form where a rank holds a quarter of K. */
                if (o.op.rfind("moe_gemm_q", 0) == 0) {
                    CHECK_EQ(pstr(&o, "dtype"), std::string("w4nl64a8i8h"));
                    ++routed;
                }
                if (o.op == "gated_had_quant_i8g" && pstr(&o, "act") == "silu_step") ++fused_step;
            }
            CHECK(routed > 0);
            CHECK_EQ(count_op(b, "swiglu_step"), 0);
            CHECK_EQ(fused_step, 15);
            CHECK_EQ(count_op(b, "quant_act_i8g"), 0);
            CHECK_EQ(count_op(b, "quant_act_fp8"), 0);
            steps_lint_clean(b, rank, world);
        }
    }
}

/* Per-instance state lives in the declaring instance's slot, so a second engine in the process
 * leaves the first one's model alone. */
TEST(declares_into_its_own_slot) {
    MetaKV mk = tiny_meta();
    RadBuilder b0, b1;
    iq8r_encs(&b0);
    w4_encs(&b1);
    RadBuildCtx c0 = ling_ctx();
    RadBuildCtx c1 = ling_ctx();
    c1.slot_base = 4;
    REQUIRE_EQ(bailing_hybrid::declare(&b0, mk.meta(), &c0), RAD_OK);
    REQUIRE_EQ(bailing_hybrid::declare(&b1, mk.meta(), &c1), RAD_OK);
    CHECK(bailing_hybrid::g_model[0].trunk_rot);
    CHECK(!bailing_hybrid::g_model[4].trunk_rot);
    CHECK_EQ(bailing_hybrid::g_model[4].s.n_layer, 24);
}

/* Ling-3.2-VL (72 layers + L72 MTP, q_lora=1536, group=8, first_k_dense=4, linear_proj.{0,2},
 * bmrope "8 12 12", clamps on layers 64-71). */
static MetaKV ling32_meta() {
    MetaKV k = flash_meta();
    k.m.name = "test-ling-3.2";
    k.m.n_layers = 72;
    k.m.n_embd = 4096;
    k.m.n_head = 64;
    k.m.n_head_kv = 64;
    k.m.head_dim = 128;
    k.m.n_ff = 10240;
    k.m.n_vocab = 157184;
    k.m.n_expert = 512;
    std::string lim;
    for (int i = 0; i < 72; ++i) {
        if (i) lim += ' ';
        lim += (i >= 64) ? "10" : "0";
    }
    k.drop("expert_swiglu_limit_list").drop("share_expert_swiglu_limit_list");
    k.set("num_hidden_layers", "72")
     .set("hidden_size", "4096")
     .set("intermediate_size", "10240")
     .set("moe_intermediate_size", "1280")
     .set("moe_shared_expert_intermediate_size", "1280")
     .set("num_attention_heads", "64")
     .set("num_key_value_heads", "64")
     .set("first_k_dense_replace", "4")
     .set("layer_group_size", "8")
     .set("q_lora_rank", "1536")
     .set("vocab_size", "157184")
     .set("rope_theta", "6000000")
     .set("rope_interleave", "1")
     .set("text_config.mrope_section", "8 12 12")
     .set("expert_swiglu_limit_list", lim.c_str())
     .set("share_expert_swiglu_limit_list", lim.c_str())
     .set("vision_config.depth", "27")
     .set("vision_config.hidden_size", "1152")
     .set("vision_config.intermediate_size", "4304")
     .set("vision_config.num_heads", "16")
     .set("vision_config.patch_size", "16")
     .set("vision_config.temporal_patch_size", "2")
     .set("vision_config.spatial_merge_size", "2")
     .set("vision_config.in_channels", "3")
     .set("vision_config.num_position_embeddings", "2304")
     .set("vision_config.out_hidden_size", "4608")
     .set("vision_config.disable_merger_proj", "1");
    return k;
}

TEST(ling32_vl_declares_72_layers_mtp_vit_bmrope_and_linear_proj) {
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = ling32_meta();
            RadBuilder b;
            flash_w4nl64_encs(&b);
            RadBuildCtx ctx = ling_ctx(rank, world);
            ctx.max_spec = 3;
            ctx.max_enc_patches = 256;
            REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
            const bailing_hybrid::Model& m = bailing_hybrid::g_model[rank];
            CHECK(m.trunk_rot);
            CHECK(m.norm_fed);
            CHECK(m.have_mtp);
            CHECK(m.media);
            CHECK(m.vit.on);
            CHECK_EQ(m.s.n_layer, 72);
            CHECK_EQ(m.s.groups, 8);
            CHECK_EQ(m.s.dense_layers, 4);
            CHECK_EQ(m.s.q_lora, 1536);
            CHECK(m.g.rope_mc);
            CHECK_EQ(std::string(m.g.rope_mode), std::string("bmrope"));
            CHECK_EQ(std::string(m.g.rope_sections), std::string("8 12 12"));

            const RecWeight* fc1 = find_w(b, "v.merger.fc1.weight");
            const RecWeight* fc2 = find_w(b, "v.merger.fc2.weight");
            REQUIRE(fc1 != nullptr && fc2 != nullptr);
            CHECK_EQ(fc1->d.shape[0], 4096LL);
            CHECK_EQ(fc1->d.shape[1], 4608LL);
            CHECK_EQ(fc2->d.shape[0], 4096LL);
            CHECK_EQ(fc2->d.shape[1], 4096LL);
            bool saw_lp0 = false, saw_lp2 = false;
            for (const RecMap& mp : b.maps) {
                if (mp.declared == "v.merger.fc1.weight" && mp.src.size() == 1 &&
                    mp.src[0] == "linear_proj.0.weight")
                    saw_lp0 = true;
                if (mp.declared == "v.merger.fc2.weight" && mp.src.size() == 1 &&
                    mp.src[0] == "linear_proj.2.weight")
                    saw_lp2 = true;
            }
            CHECK(saw_lp0);
            CHECK(saw_lp2);

            int bm_ropes = 0;
            for (const RecOp& o : b.ops) {
                if (o.op != "rope") continue;
                if (pstr(&o, "mode") == "bmrope") {
                    CHECK_EQ(pstr(&o, "sections"), std::string("8 12 12"));
                    ++bm_ropes;
                }
            }
            CHECK_EQ(bm_ropes, (9 + 1) * 2);
            CHECK_EQ(count_op(b, "scatter_rows"), 2);
            CHECK_EQ(count_op(b, "swiglu_step"), 0);
            int ling32_step = 0;
            for (const RecOp& o : b.ops)
                if (o.op == "gated_had_quant_i8g" && pstr(&o, "act") == "silu_step") ++ling32_step;
            CHECK_EQ(ling32_step, 16);
            steps_lint_clean(b, rank, world);
        }
    }
}

TEST(ling32_bf16_kda_with_iq8r_dense_trunk_probe) {
    MetaKV mk = ling32_meta();
    RadBuilder b;
    b.encs.clear();
    b.encs.push_back({ "ffn_gate_up_exps", i8h() });
    b.encs.push_back({ "ffn_down_exps", i8h() });
    b.encs.push_back({ "ffn_down_shexp", i8h() });
    b.encs.push_back({ "ffn_gate_up.weight", iq8r() });
    b.encs.push_back({ "ffn_down.weight", iq8r() });
    b.encs.push_back({ "ffn_gate_up_shexp", iq8r() });
    b.encs.push_back({ "blk.7.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.15.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.23.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.31.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.39.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.47.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.55.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.63.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.71.attn_output.weight", iq8r() });
    b.encs.push_back({ "blk.72.attn_output.weight", iq8r() });
    b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_spec = 3;
    ctx.max_enc_patches = 256;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
    CHECK(m.trunk_rot);
    CHECK(m.norm_fed);
    CHECK_EQ(m.trunk_g8, 256);

    int bf16_kda = 0, iq8r_ffn_or_mla = 0;
    for (const RecOp& o : b.ops) {
        if (o.op == "prefetch" || o.w.empty()) continue;
        const std::string& wn = wname(b, o.w[0]);
        if (wn.find("attn_qkv.") != std::string::npos ||
            wn.find("blk.0.attn_output.") != std::string::npos) {
            CHECK_EQ(o.op, std::string("gemm_nt"));
            CHECK_EQ(pstr(&o, "dtype"), std::string("bf16"));
            ++bf16_kda;
        }
        if (wn == "blk.0.ffn_gate_up.weight" || wn == "blk.7.attn_output.weight") {
            CHECK_EQ(o.op, std::string("gemm_nt_q"));
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
            ++iq8r_ffn_or_mla;
        }
    }
    CHECK_EQ(bf16_kda, 64);
    CHECK_EQ(iq8r_ffn_or_mla, 2);
    steps_lint_clean(b, 0, 2);
}

TEST(ling32_fp8_kv_f16_state_and_probe) {
    MetaKV mk = ling32_meta();
    RadArchProbe pb{};
    REQUIRE_EQ(bailing_hybrid::probe(mk.meta(), &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
    CHECK_EQ(pb.state_f16_ok, 1);

    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.kv_dtype = RAD_F8E4M3;
    ctx.state_dtype = RAD_F16;
    ctx.max_spec = 3;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
    CHECK_EQ(std::string(m.g.kv_dtype), std::string("fp8_e4m3"));
    CHECK_EQ(m.state_dtype, (uint32_t)RAD_F16);

    int store_fp8 = 0, paged_fp8 = 0, exp_fp8 = 0, kda_f16 = 0;
    for (const RecOp& o : b.ops) {
        if (o.op == "kv_store" && pstr(&o, "kv_dtype") == "fp8_e4m3") ++store_fp8;
        if (o.op == "mla_attn_paged" && pstr(&o, "kv_dtype") == "fp8_e4m3") ++paged_fp8;
        if (o.op == "mla_expand_paged" && pstr(&o, "kv_dtype") == "fp8_e4m3") ++exp_fp8;
        if (o.op == "kda_update" && param(&o, "state_fp16") != nullptr) ++kda_f16;
    }
    CHECK_EQ(store_fp8, 10);
    CHECK_EQ(paged_fp8, 10);
    CHECK_EQ(exp_fp8, 10);
    CHECK_EQ(kda_f16, 63 * 2);
    steps_lint_clean(b, 0, 2);
}

TEST(ling32_i8_kv_declare) {
    MetaKV mk = ling32_meta();
    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.kv_dtype = RAD_I8;
    ctx.max_spec = 3;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
    CHECK_EQ(std::string(m.g.kv_dtype), std::string("i8"));

    int store_i8 = 0, paged_i8 = 0, exp_i8 = 0;
    for (const RecOp& o : b.ops) {
        if (o.op == "kv_store" && pstr(&o, "kv_dtype") == "i8") ++store_i8;
        if (o.op == "mla_attn_paged" && pstr(&o, "kv_dtype") == "i8") ++paged_i8;
        if (o.op == "mla_expand_paged" && pstr(&o, "kv_dtype") == "i8") ++exp_i8;
    }
    CHECK_EQ(store_i8, 10);
    CHECK_EQ(paged_i8, 10);
    CHECK_EQ(exp_i8, 10);
    steps_lint_clean(b, 0, 2);
}

TEST(ling32_ud_iq5kda_mixed_iqr_and_i8_head_declare) {
    MetaKV mk = ling32_meta();

    RadEncoding w4{};
    rad_enc_clear(&w4);
    rad_enc_copy_str(w4.scheme, "affine");
    rad_enc_add_plane(&w4, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&w4, "scale", RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&w4, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&w4, "table", RAD_F32, 1, 16);
    rad_enc_copy_str(w4.transform, "fwht128");

    RadEncoding iq6r = rad_enc_affine(RAD_U6, RAD_BF16, 1, 128);
    rad_enc_add_plane(&iq6r, "zero", RAD_U6, 1, 128);
    rad_enc_copy_str(iq6r.transform, "fwht128");

    RadEncoding iq5r = rad_enc_affine(RAD_U5, RAD_BF16, 1, 128);
    rad_enc_add_table(&iq5r, "table", RAD_I8, 1, 32);
    rad_enc_copy_str(iq5r.transform, "fwht128");

    RadEncoding head_i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);

    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        b.encs.push_back({ "ffn_gate_up_exps", w4 });
        b.encs.push_back({ "ffn_down_exps", w4 });
        b.encs.push_back({ "attn_q_a.weight", i8h() });
        b.encs.push_back({ "attn_q_rope.weight", i8h() });
        b.encs.push_back({ "attn_q_nope.weight", i8h() });
        b.encs.push_back({ "attn_forget.weight", i8h() });
        for (int ml : { 7, 15, 23, 31, 39, 47, 55, 63, 71, 72 })
            b.encs.push_back({ "blk." + std::to_string(ml) + ".attn_output.weight", i8h() });
        for (int pl : { 0, 1 }) {
            for (const char* suf : { ".attn_qkv.weight", ".attn_gate.weight", ".attn_output.weight",
                                     ".ffn_gate_up.weight", ".ffn_down.weight" })
                b.encs.push_back({ "blk." + std::to_string(pl) + suf, i8h() });
        }
        for (int pl : { 68, 69, 70 }) {
            for (const char* suf : { ".attn_qkv.weight", ".attn_gate.weight", ".attn_output.weight",
                                     ".ffn_gate_up_shexp.weight", ".ffn_down_shexp.weight" })
                b.encs.push_back({ "blk." + std::to_string(pl) + suf, i8h() });
        }
        for (int pl : { 71, 72 }) {
            for (const char* suf : { ".ffn_gate_up_shexp.weight", ".ffn_down_shexp.weight" })
                b.encs.push_back({ "blk." + std::to_string(pl) + suf, i8h() });
        }
        b.encs.push_back({ "attn_output.weight", iq6r });
        /* After attn_output.weight: arch_fakes.h matches substrings, so "output.weight" would
         * otherwise catch "*.attn_output.weight". */
        b.encs.push_back({ "output.weight", head_i8 });
        b.encs.push_back({ "ffn_down_shexp.weight", i8h() });
        for (const char* suf : { "attn_qkv.weight", "attn_gate.weight", "ffn_gate_up.weight",
                                 "ffn_down.weight", "ffn_gate_up_shexp.weight" })
            b.encs.push_back({ suf, iq5r });
        b.encs.push_back({ "glm_router.weight", rad_enc_plain(RAD_BF16) });
        b.encs.push_back({ "", rad_enc_plain(RAD_BF16) });

        RadBuildCtx ctx = ling_ctx(rank, 2);
        ctx.kv_dtype = RAD_I8;
        ctx.max_spec = 3;
        ctx.max_enc_patches = 256;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        const bailing_hybrid::Model& m = bailing_hybrid::g_model[rank];
        CHECK(m.trunk_rot);
        CHECK_EQ(m.trunk_g8, 128);

        const RecWeight* hw = find_w(b, "output.weight");
        REQUIRE(hw != nullptr);
        CHECK_EQ(hw->d.dtype, (uint32_t)RAD_I8);

        const RecWeight* rw0 = find_w(b, "blk.4.glm_router.weight");
        REQUIRE(rw0 != nullptr);
        CHECK_EQ(rw0->d.dtype, (uint32_t)RAD_BF16);

        int gated_iqr = 0, bf16_routers = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "gemm_nt_q_gated") ++gated_iqr;
            if (o.op == "gemm_nt_f32") {
                CHECK_EQ(pstr(&o, "w_dtype"), std::string("bf16"));
                ++bf16_routers;
            }
        }
        CHECK(gated_iqr > 0);
        CHECK(bf16_routers > 0);

        steps_lint_clean(b, rank, 2);
    }
}

TEST(tiled_prefill_24576_and_router_fuse) {
    MetaKV mk = ling32_meta();
    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_tok = 24576;
    ctx.max_seqs = 4;
    ctx.max_spec = 3;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];

    /* All pass-tall KDA, MLA-decomp, and MoE buffers stay capped at kScratchRows (8192). */
    const int64_t K = 8192;
    for (const char* n : { "kda_qkv", "kda_convolved", "kda_forget", "kda_beta",
                           "kda_gate", "kda_out", "kda_out.q8" }) {
        const RecBuf* rb = find_b(b, n);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->d.shape[0], K);
    }
    for (const char* n : { "blk.7.mla_q_padded", "blk.7.mla_run", "blk.7.mla_blk",
                           "blk.7.mla_out" }) {
        const RecBuf* rb = find_b(b, n);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->d.shape[0], K);
    }
    for (const char* n : { "expert_sorted", "expert_gate_up", "expert_ff", "expert_down" }) {
        const RecBuf* rb = find_b(b, n);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->d.shape[0], K * 8);
    }

    int moe_layers = 0, fused_routers = 0;
    for (const auto& lay : m.layers) {
        if (lay.mla) CHECK(lay.attn.prefill_decomp);
        if (!lay.dense) {
            ++moe_layers;
            CHECK_EQ(lay.moe.c.router_fuse, 1);
            CHECK_EQ(lay.moe.c.rows, K);
            if (lay.moe.op_sigmoid_scatter) {
                ++fused_routers;
                CHECK(!lay.moe.sigmoid_scatter_gate);
            }
        }
    }
    CHECK_EQ(moe_layers, 68);
    CHECK_EQ(fused_routers, 68);
    CHECK_EQ(count_op(b, "router_sigmoid_group_topk_scatter"), 69); /* 68 trunk + 1 MTP */

    const auto pf1 = kit(b, {}, { 24576 }, 0);
    const auto pf2 = kit(b, {}, { 12000, 12576 }, 0);
    const auto pf_hist = kit(b, {}, { 16384 }, 9000);
    for (const Kit* k : { pf1.get(), pf2.get(), pf_hist.get() }) {
        auto v = run_passes(b, bailing_hybrid::step, { k }, 0, 2);
        CHECK_PASSES(b, v);
    }
}

TEST(router_sigmoid_group_topk_scatter_fallback) {
    MetaKV mk = tiny_meta();
    RadBuilder b;
    b.undeclared.insert("router_sigmoid_group_topk_scatter");
    iq8r_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 1);
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK_EQ(count_op(b, "router_sigmoid_group_topk_scatter"), 0);
    CHECK_EQ(count_op(b, "router_sigmoid_group_topk"), 23);
    CHECK_EQ(count_op(b, "moe_scatter"), 23);
    steps_lint_clean(b, 0, 1);
}

TEST(tiled_shape_probe_matches_real_declare_and_32768_plans) {
    MetaKV mk = ling32_meta();
    RadBuilder real_b;
    flash_w4nl64_encs(&real_b);
    RadBuildCtx real_ctx = ling_ctx(0, 2);
    real_ctx.max_tok = 32768;
    real_ctx.max_seqs = 4;
    real_ctx.max_spec = 3;
    REQUIRE_EQ(bailing_hybrid::declare(&real_b, mk.meta(), &real_ctx), RAD_OK);
    REQUIRE(find_b(real_b, "tile_i32") != nullptr);

    std::vector<std::string> real_names;
    real_names.reserve(real_b.bufs.size());
    for (const RecBuf& rb : real_b.bufs) real_names.push_back(rb.name);

    /* Every sizing probe level used by probe_arena_levels() must declare the exact same buffers
     * (including tile_i32) so plan_level() accepts every level when real max_tok > 8192. */
    for (int64_t probe_tok : { 32, 256, 1024, 4096, 8192 }) {
        RadBuilder pb;
        flash_w4nl64_encs(&pb);
        RadBuildCtx pctx = real_ctx;
        pctx.max_tok = probe_tok;
        pctx.shape_probe = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&pb, mk.meta(), &pctx), RAD_OK);
        REQUIRE_EQ(pb.bufs.size(), real_b.bufs.size());
        REQUIRE(find_b(pb, "tile_i32") != nullptr);
        for (size_t i = 0; i < real_b.bufs.size(); ++i)
            CHECK_EQ(pb.bufs[i].name, real_names[i]);
    }

    /* T=32768 tiled prefill across 130K context positions plus an interior ckpt_cut split. */
    for (int64_t ctx0 : { 0, 32768, 65536, 98304 }) {
        auto k = kit(real_b, {}, { 32768 }, ctx0);
        auto v = run_passes(real_b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(real_b, v);
    }
    {
        auto k = kit(real_b, {}, { 32768 }, 32768);
        int32_t ckpt_cu[3] = { 0, 12345, 32768 };
        k->b.ckpt_cut = 12345;
        k->b.ckpt_cu = ckpt_cu;
        auto v = run_passes(real_b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(real_b, v);
    }

    /* real max_tok <= 8192 must keep tile_i32 and mrope_i32 undeclared. */
    {
        RadBuilder small_b;
        flash_w4nl64_encs(&small_b);
        RadBuildCtx small_ctx = real_ctx;
        small_ctx.max_tok = 8192;
        REQUIRE_EQ(bailing_hybrid::declare(&small_b, mk.meta(), &small_ctx), RAD_OK);
        CHECK(find_b(small_b, "tile_i32") == nullptr);
        CHECK(find_b(small_b, "mrope_i32") == nullptr);
    }
}

TEST(chunked_32k_and_step_local_transient_hidden) {
    /* Default GlmMtp keeps persist_hidden=true for other callers (glm5next). */
    CHECK(rad::arch::GlmMtp{}.persist_hidden);

    MetaKV mk = ling32_meta();
    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_tok = 32768;
    ctx.max_seqs = 4;
    ctx.max_spec = 3;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
    CHECK_EQ(m.dense_tok, 8192LL);
    CHECK_EQ(m.shexp_tok, 8192LL);
    CHECK_EQ(m.mla_tok, 8192LL);

    /* Step-local final_hidden and mtp.hidden are transient; only ecnt and shared_one persist. */
    const RecBuf* fh = find_b(b, "final_hidden");
    const RecBuf* mh = find_b(b, "mtp.hidden");
    const RecBuf* ec = find_b(b, "expert_counts");
    const RecBuf* sg = find_b(b, "shared_one");
    REQUIRE(fh && mh && ec && sg);
    CHECK_EQ(fh->d.kind, (int)RAD_BUF_TRANSIENT);
    CHECK_EQ(mh->d.kind, (int)RAD_BUF_TRANSIENT);
    CHECK_EQ(ec->d.kind, (int)RAD_BUF_PERSIST);
    CHECK_EQ(sg->d.kind, (int)RAD_BUF_PERSIST);

    /* Dense FFN, shared expert, and all 9 MLA buffers stay capped at 8192 rows at max_tok=32768. */
    for (const char* n : { "dense_gate_up", "dense_ff", "dense_ff.q8",
                           "shared_gate_up", "shared_ff", "shared_ff.q8", "shared_out",
                           "mla_q_a", "mla_q_rope", "mla_q_nope", "mla_row",
                           "mla_q_latent", "mla_gate", "mla_attn_latent",
                           "mla_value", "mla_value.q8" }) {
        const RecBuf* rb = find_b(b, n);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->d.shape[0], 8192LL);
    }
    REQUIRE(find_b(b, "mrope_i32") != nullptr);

    /* Single-seq 32K, multi-seq 32K, tail-1 slice (16385), mixed M-RoPE 32K, and MTP kv_only. */
    {
        auto pf1 = kit(b, {}, { 32768 }, 0);
        auto pf2 = kit(b, {}, { 16384, 16384 }, 0);
        auto pf_tail = kit(b, {}, { 16385 }, 4096);
        for (const Kit* k : { pf1.get(), pf2.get(), pf_tail.get() }) {
            auto v = run_passes(b, bailing_hybrid::step, { k }, 0, 2);
            CHECK_PASSES(b, v);
        }
    }
    {
        auto pf_mr = kit(b, {}, { 16384 }, 0);
        std::vector<int32_t> rpos(3 * 16384, 0);
        pf_mr->b.rope_pos = rpos.data();
        pf_mr->b.rope_mixed = 1;
        auto v = run_passes(b, bailing_hybrid::step, { pf_mr.get() }, 0, 2);
        CHECK_PASSES(b, v);
    }
    {
        auto mtp_kv = kit(b, {}, { 16384 }, 0);
        mtp_kv->b.draft_pass = -1;
        mtp_kv->b.n_draft_out = 0;
        mtp_kv->b.n_out = 0;
        auto v = run_passes(b, bailing_hybrid::step, { mtp_kv.get() }, 0, 2);
        CHECK_PASSES(b, v);
    }

    /* Env overrides: custom 4096 dense/shexp caps and MLA chunking disabled. */
    {
        setenv("RADIANCE_LING_DENSE_PASS_ROWS", "4096", 1);
        setenv("RADIANCE_LING_SHEXP_PASS_ROWS", "4096", 1);
        setenv("RADIANCE_LING_MLA_CHUNK", "0", 1);
        RadBuilder cb;
        flash_w4nl64_encs(&cb);
        REQUIRE_EQ(bailing_hybrid::declare(&cb, mk.meta(), &ctx), RAD_OK);
        unsetenv("RADIANCE_LING_DENSE_PASS_ROWS");
        unsetenv("RADIANCE_LING_SHEXP_PASS_ROWS");
        unsetenv("RADIANCE_LING_MLA_CHUNK");
        const bailing_hybrid::Model& cm = bailing_hybrid::g_model[0];
        CHECK_EQ(cm.dense_tok, 4096LL);
        CHECK_EQ(cm.shexp_tok, 4096LL);
        CHECK_EQ(cm.mla_tok, 32768LL);
        CHECK_EQ(find_b(cb, "dense_gate_up")->d.shape[0], 4096LL);
        CHECK_EQ(find_b(cb, "shared_out")->d.shape[0], 4096LL);
        CHECK_EQ(find_b(cb, "mla_q_latent")->d.shape[0], 32768LL);
        CHECK_EQ(find_b(cb, "mla_attn_latent")->d.shape[0], 32768LL);
        CHECK_EQ(cm.layers[4].moe.c.rows, 4096LL);
        auto pf = kit(cb, {}, { 16384 }, 0);
        auto v = run_passes(cb, bailing_hybrid::step, { pf.get() }, 0, 2);
        CHECK_PASSES(cb, v);
    }
}

TEST(ling32_mtp_coupled_declare_and_step) {
    MetaKV mk = ling32_meta();

    /* Uncoupled default declares zero coupled MTP ops or planes. */
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_spec = 3;
        ctx.draft_coupling = 0;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 0);
        CHECK_EQ(count_op(b, "row_topk"), 0);
        CHECK_EQ(count_op(b, "row_topk_merge"), 0);
        CHECK(find_b(b, "mtp.mtp_couple_draws") == nullptr);
        CHECK(find_b(b, "mtp.mtp_couple_state") == nullptr);
        CHECK(find_b(b, "mtp.didx") == nullptr);
        CHECK_EQ(b.drafter.proposal, (rad_buf)0);
    }

    /* TP=1 coupled MTP: row_topk (f32, R=8, no merge), mtp_couple_propose x max_spec, persistent planes. */
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 1);
        ctx.max_spec = 3;
        ctx.draft_coupling = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
        CHECK(m.mtp.coupled);
        CHECK_EQ(count_op(b, "row_topk"), 1);
        CHECK_EQ(count_op(b, "all_gather"), 0);
        CHECK_EQ(count_op(b, "row_topk_merge"), 0);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 3);
        const RecOp* topk = find_op(b, "row_topk");
        REQUIRE(topk != nullptr);
        CHECK_EQ(pstr(topk, "dtype"), std::string("f32"));
        CHECK_EQ(param(topk, "R")->ival, 8);
        for (int i = 0; i < 3; ++i) {
            const RecOp* cp = find_op(b, "mtp_couple_propose", i);
            REQUIRE(cp != nullptr);
            CHECK_EQ(param(cp, "n_vocab")->ival, m.g.n_vocab_all);
            CHECK_EQ(param(cp, "round")->ival, i + 1);
            CHECK_EQ(param(cp, "max_rounds")->ival, 3);
        }
        const RecBuf* didx = find_b(b, "mtp.didx");
        const RecBuf* draws = find_b(b, "mtp.mtp_couple_draws");
        const RecBuf* state = find_b(b, "mtp.mtp_couple_state");
        REQUIRE(didx && draws && state);
        CHECK_EQ(didx->d.kind, (int)RAD_BUF_PERSIST);
        CHECK_EQ(draws->d.kind, (int)RAD_BUF_PERSIST);
        CHECK_EQ(state->d.kind, (int)RAD_BUF_PERSIST);
        CHECK_EQ(b.drafter.proposal, m.mtp.didx);
        CHECK_EQ(b.drafter.proposal_pitch, 8);
    }

    /* TP=2 coupled MTP at max_spec=3 and max_spec=7 (covers --draft-suffix on), plus shape_probe parity. */
    for (int max_spec : { 3, 7 }) {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_spec = max_spec;
        ctx.draft_coupling = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        const bailing_hybrid::Model& m = bailing_hybrid::g_model[0];
        CHECK_EQ(count_op(b, "row_topk"), 1);
        CHECK_EQ(count_op(b, "row_topk_merge"), 1);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), max_spec);
        const RecOp* topk = find_op(b, "row_topk");
        const RecOp* merge = find_op(b, "row_topk_merge");
        REQUIRE(topk && merge);
        CHECK(param(topk, "vocab_off") != nullptr);
        CHECK_EQ(pstr(merge, "dtype"), std::string("f32"));
        bool found_ag16 = false;
        for (const RecOp& o : b.ops)
            if (o.op == "all_gather" && param(&o, "row") && param(&o, "row")->ival == 16)
                found_ag16 = true;
        CHECK(found_ag16);
        CHECK_EQ(b.drafter.proposal, m.mtp.didx);
        CHECK_EQ(b.drafter.proposal_pitch, 8);

        /* shape_probe buffer-list parity for TP=2 coupled MTP. */
        RadBuilder pb;
        flash_w4nl64_encs(&pb);
        RadBuildCtx pctx = ctx;
        pctx.max_tok = 32;
        pctx.shape_probe = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&pb, mk.meta(), &pctx), RAD_OK);
        REQUIRE_EQ(pb.bufs.size(), b.bufs.size());
        for (size_t i = 0; i < b.bufs.size(); ++i) CHECK_EQ(pb.bufs[i].name, b.bufs[i].name);

        if (max_spec == 3) {
            for (int rk = 0; rk < 2; ++rk) {
                RadBuilder br;
                flash_w4nl64_encs(&br);
                RadBuildCtx rctx = ling_ctx(rk, 2);
                rctx.max_spec = 3;
                rctx.draft_coupling = 1;
                REQUIRE_EQ(bailing_hybrid::declare(&br, mk.meta(), &rctx), RAD_OK);
                std::vector<int32_t> sids = { 0 };
                std::vector<int32_t> out_ids = { 0 };
                std::vector<int32_t> d_out_ids = { 0 };
                auto trunk = kit(br, {}, { 4 }, 0);
                auto hist = kit(br, {}, { 4 }, 0);
                hist->b.draft_pass = -1;
                hist->b.n_out = 1;
                hist->b.out_ids = out_ids.data();
                hist->b.n_draft_out = 1;
                hist->b.draft_out_ids = d_out_ids.data();
                hist->b.seq_ids = sids.data();
                auto dr2 = kit(br, { 1 }, {}, 4);
                dr2->b.draft_pass = 2;
                dr2->b.seq_ids = sids.data();
                auto dr3 = kit(br, { 1 }, {}, 5);
                dr3->b.draft_pass = 3;
                dr3->b.seq_ids = sids.data();
                auto v = run_passes(br, bailing_hybrid::step,
                                    { trunk.get(), hist.get(), dr2.get(), dr3.get() }, rk, 2);
                CHECK_PASSES(br, v);
            }
        }
    }

    /* Negative guards: depth > RAD_MTP_COUPLE_MAX_ROUNDS and missing mtp_couple_propose. */
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_spec = RAD_MTP_COUPLE_MAX_ROUNDS + 1;
        ctx.draft_coupling = 1;
        CHECK_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        b.undeclared.insert("mtp_couple_propose");
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_spec = 3;
        ctx.draft_coupling = 1;
        CHECK_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
}

/* Ling-3.3-flash / bailing_moe_v3_vl: 72 layers, array layer_group_size (0 at MLA layers
 * {7,15,23,31,39,47,55,63,71}, 1 at KDA layers), no MTP, CSA sparse indexer (ratio=4, topk=2048,
 * 32 heads x 128), rope_theta=2e7. */
static MetaKV ling33_meta() {
    MetaKV k = ling32_meta();
    k.m.name = "test-ling-3.3";
    k.m.rope_theta = 20000000.0f;
    k.drop("expert_swiglu_limit_list").drop("share_expert_swiglu_limit_list");
    std::string gs;
    for (int i = 0; i < 72; ++i) {
        if (i) gs += ' ';
        gs += ((i + 1) % 8 == 0) ? "0" : "1";
    }
    k.set("layer_group_size", gs.c_str())
     .set("num_nextn_predict_layers", "0")
     .set("rope_theta", "20000000")
     .set("index_n_heads", "32")
     .set("index_head_dim", "128")
     .set("index_topk", "2048")
     .set("index_compress_ratio", "4")
     .set("index_weighted_pooling", "1")
     .set("index_k_norm_type", "LayerNorm")
     .set("index_k_norm_eps", "1e-6")
     .set("indexer_rope_interleave", "1")
     .set("q_lora_rank", "1536")
     .set("kv_lora_rank", "512")
     .set("qk_nope_head_dim", "128")
     .set("qk_rope_head_dim", "64")
     .set("v_head_dim", "128")
     .set("num_attention_heads", "64")
     .set("num_key_value_heads", "64")
     .set("first_k_dense_replace", "4");
    return k;
}

TEST(ling33_csa_declare_tp_and_shape_probe) {
    auto find_kv = [](const RadBuilder& b, const char* name) -> std::pair<rad_kvgroup, const RecKV*> {
        for (size_t i = 0; i < b.kv_groups.size(); ++i)
            if (b.kv_groups[i].name == name) return { (rad_kvgroup)(i + 1), &b.kv_groups[i] };
        return { 0, nullptr };
    };

    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV mk = ling33_meta();
            RadBuilder b;
            bf16_encs(&b);
            RadBuildCtx ctx = ling_ctx(rank, world);
            REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
            const bailing_hybrid::Model& m = bailing_hybrid::g_model[rank];
            CHECK(m.s.has_csa);
            CHECK(!m.have_mtp);
            CHECK_EQ(m.s.n_layer, 72);
            CHECK_EQ(m.s.idx_ratio, 4);
            CHECK_EQ(m.s.idx_heads, 32);
            CHECK_EQ(m.s.idx_dim, 128);
            CHECK_EQ(m.s.idx_topk, 2048);

            /* KV groups: kv_dsa_index (FULL, U8, head_dim=17, block_size=4) and kv_index_tail. */
            auto [ig, ikv] = find_kv(b, "kv_dsa_index");
            auto [tg, tkv] = find_kv(b, "kv_index_tail");
            REQUIRE(ig != 0 && ikv != nullptr);
            REQUIRE(tg != 0 && tkv != nullptr);
            CHECK_EQ((int)ikv->d.kind, (int)RAD_KV_FULL);
            CHECK_EQ(ikv->d.dtype, (uint32_t)RAD_U8);
            CHECK_EQ(ikv->d.head_dim, 17);
            CHECK_EQ(ikv->d.n_head_kv, 1);
            CHECK_EQ(rad_kv_block_size(&b, ig), 4LL);
            CHECK_EQ((int)tkv->d.kind, (int)RAD_KV_LINEAR);
            CHECK_EQ(tkv->d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(tkv->d.n_head_kv, 1);
            CHECK_EQ(tkv->d.state_dim[0], 4 + ctx.max_spec);
            CHECK_EQ(tkv->d.state_dim[1], 256);

            /* csa_nc must be persistent across key-side and query-side ops. */
            const rad_buf nc = buf(b, "csa_nc");
            const rad_buf qlat = buf(b, "mla_q_latent");
            const rad_buf qrope = buf(b, "mla_q_rope");
            const rad_buf gate = buf(b, "mla_gate");
            REQUIRE(nc && qlat && qrope && gate);
            CHECK_EQ(find_b(b, "csa_nc")->d.kind, (int)RAD_BUF_PERSIST);

            /* Every MLA layer declares index_query and dsa_query AFTER qsa_tail_store. */
            std::vector<size_t> tail_pos, idx_q_pos, dsa_q_pos;
            int sparse_gates = 0;
            for (size_t i = 0; i < b.ops.size(); ++i) {
                const RecOp& o = b.ops[i];
                if (o.op == "qsa_tail_store") tail_pos.push_back(i);
                if (o.op == "dsa_query") dsa_q_pos.push_back(i);
                if (!o.w.empty() && wname(b, o.w[0]).find(".index_query.weight") != std::string::npos)
                    idx_q_pos.push_back(i);
                if (o.op == "mla_gate_slice") {
                    const RecParam* id = param(&o, "in_dim");
                    if (id && id->ival == 128) {
                        ++sparse_gates;
                        CHECK(in(o.reads, nc));
                        CHECK(in(o.reads, qlat));
                        CHECK(in(o.reads, qrope));
                        CHECK(in(o.reads, gate));
                    }
                }
            }
            REQUIRE_EQ(tail_pos.size(), 9u);
            REQUIRE_EQ(idx_q_pos.size(), 9u);
            REQUIRE_EQ(dsa_q_pos.size(), 9u);
            CHECK_EQ(sparse_gates, 9);
            for (size_t i = 0; i < 9; ++i) {
                CHECK(idx_q_pos[i] > tail_pos[i]);
                CHECK(dsa_q_pos[i] > tail_pos[i]);
            }

            steps_lint_clean(b, rank, world);
        }
    }

    /* shape_probe buffer and KV-group parity against real declare() at max_tok=16384. */
    MetaKV mk = ling33_meta();
    RadBuilder real_b;
    bf16_encs(&real_b);
    RadBuildCtx real_ctx = ling_ctx(0, 2);
    real_ctx.max_tok = 16384;
    real_ctx.max_seqs = 4;
    REQUIRE_EQ(bailing_hybrid::declare(&real_b, mk.meta(), &real_ctx), RAD_OK);
    REQUIRE(find_b(real_b, "tile_i32") != nullptr);
    for (int64_t probe_tok : { 32, 256, 1024, 4096, 8192 }) {
        RadBuilder pb;
        bf16_encs(&pb);
        RadBuildCtx pctx = real_ctx;
        pctx.max_tok = probe_tok;
        pctx.shape_probe = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&pb, mk.meta(), &pctx), RAD_OK);
        REQUIRE_EQ(pb.bufs.size(), real_b.bufs.size());
        for (size_t i = 0; i < real_b.bufs.size(); ++i)
            CHECK_EQ(pb.bufs[i].name, real_b.bufs[i].name);
        REQUIRE_EQ(pb.kv_groups.size(), real_b.kv_groups.size());
        for (size_t i = 0; i < real_b.kv_groups.size(); ++i) {
            CHECK_EQ(pb.kv_groups[i].name, real_b.kv_groups[i].name);
            CHECK_EQ((int)pb.kv_groups[i].d.kind, (int)real_b.kv_groups[i].d.kind);
            CHECK_EQ(pb.kv_groups[i].d.dtype, real_b.kv_groups[i].d.dtype);
            CHECK_EQ(pb.kv_groups[i].d.head_dim, real_b.kv_groups[i].d.head_dim);
        }
    }
}

TEST(ling33_csa_dense_sparse_and_tiled_prefill_steps) {
    MetaKV mk = ling33_meta();
    RadBuilder b;
    bf16_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_tok = 16384;
    ctx.max_seqs = 4;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const rad_buf tile_b = buf(b, "tile_i32");
    REQUIRE(tile_b != 0);

    auto count_issued = [&](const RadCtx& rc, const char* opname) {
        int n = 0;
        for (const auto& is : rc.issues)
            if (is.op > 0 && b.ops[is.op - 1].op == opname) ++n;
        return n;
    };

    /* Dense step (T=12, hist=0): below sparse threshold (2052), stays on dense MLA. */
    {
        auto k = kit(b, {}, { 12 }, 0);
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_issued(*v[0], "dsa_score"), 0);
        CHECK_EQ(count_issued(*v[0], "mla_attn_sparse"), 0);
        CHECK_EQ(count_issued(*v[0], "mla_attn_paged"), 9);
    }

    /* Sparse CSA steps (hist=2400, T=1 and T=32). */
    for (bool is_dec : { true, false }) {
        const int64_t T = is_dec ? 1 : 32;
        auto k = is_dec ? kit(b, { 1 }, {}, 2400) : kit(b, {}, { 32 }, 2400);
        if (is_dec) {
            k->ctxl[0] = 2400;
            k->pos[0] = 2400;
            k->used[0] = 2401;
            k->b.max_ctx_len = 2401;
        }
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_issued(*v[0], "dsa_score"), 9);
        CHECK_EQ(count_issued(*v[0], "qsa_select"), 9);
        CHECK_EQ(count_issued(*v[0], "csa_blocks_to_slots"), 9);
        CHECK_EQ(count_issued(*v[0], "mla_attn_sparse"), 9);
        CHECK_EQ(count_issued(*v[0], "mla_gate_slice"), 9);
        for (const auto& is : v[0]->issues) {
            if (is.op > 0 && b.ops[is.op - 1].op == "mla_attn_sparse") CHECK_EQ(is.n, T);
        }
    }

    /* Tiled prefill (T=10240 > 8192): 20 chunks of kCsaTileRows=512 per MLA layer (180 total),
     * using csa_cu_off inside tile_i32. */
    {
        auto k = kit(b, {}, { 10240 }, 0);
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_issued(*v[0], "mla_attn_sparse"), 9 * 20);
        CHECK_EQ(count_issued(*v[0], "dsa_score"), 9 * 20);
        bool saw_tile_copy = false;
        for (const auto& cp : v[0]->copies)
            if (cp.second == tile_b) saw_tile_copy = true;
        CHECK(saw_tile_copy);
        const auto* base = static_cast<const int32_t*>(rad_buf_ptr(nullptr, tile_b));
        std::set<int64_t> cu_offs;
        for (const auto& is : v[0]->issues) {
            if (is.op <= 0) continue;
            const std::string& name = b.ops[is.op - 1].op;
            if (name == "mla_attn_sparse") CHECK_EQ(is.n, 512LL);
            if (name == "dsa_score") {
                REQUIRE(is.opd.size() > 6);
                CHECK_EQ(is.opd[6].kind, (uint8_t)RAD_OPK_RAW);
                CHECK_EQ(fake_buf_of(is.opd[6].raw, (int)b.bufs.size()), tile_b);
                cu_offs.insert(static_cast<const int32_t*>(is.opd[6].raw) - base);
            }
        }
        CHECK_EQ(cu_offs.size(), 1u);
    }

    /* Tiled prefill with remainder (T=10300: 10300%8192=2108, 2108%512=60): verifies both
     * csa_cu_off (180 chunks of 512) and csa_cu_tail_off (9 chunks of 60). */
    {
        auto k = kit(b, {}, { 10300 }, 0);
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        int n512 = 0, n60 = 0;
        const auto* base = static_cast<const int32_t*>(rad_buf_ptr(nullptr, tile_b));
        std::set<int64_t> off512, off60;
        for (const auto& is : v[0]->issues) {
            if (is.op <= 0) continue;
            const std::string& name = b.ops[is.op - 1].op;
            if (name == "mla_attn_sparse") {
                if (is.n == 512) ++n512;
                else if (is.n == 60) ++n60;
            }
            if (name == "dsa_score") {
                REQUIRE(is.opd.size() > 6);
                CHECK_EQ(fake_buf_of(is.opd[6].raw, (int)b.bufs.size()), tile_b);
                const int64_t off = static_cast<const int32_t*>(is.opd[6].raw) - base;
                if (is.n == 512) off512.insert(off);
                else if (is.n == 60) off60.insert(off);
            }
        }
        CHECK_EQ(n512, 9 * 20);
        CHECK_EQ(n60, 9);
        CHECK_EQ(off512.size(), 1u);
        CHECK_EQ(off60.size(), 1u);
        CHECK(*off512.begin() != *off60.begin());
    }

    /* Multi-seq CSA sparse prefill (S=2, seq0=600, seq1=40 -> T=640 > kCsaTileRows=512):
     * verifies per-sequence tiling into {512, 88, 40} chunks with zero step error and exact
     * match against single-sequence chunk sizes and offsets. */
    {
        auto k = kit(b, {}, { 600, 40 }, 2400);
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        int n512 = 0, n88 = 0, n40 = 0;
        const auto* base = static_cast<const int32_t*>(rad_buf_ptr(nullptr, tile_b));
        std::set<int64_t> off512, off88, off40;
        for (const auto& is : v[0]->issues) {
            if (is.op <= 0) continue;
            const std::string& name = b.ops[is.op - 1].op;
            if (name == "mla_attn_sparse") {
                if (is.n == 512) ++n512;
                else if (is.n == 88) ++n88;
                else if (is.n == 40) ++n40;
            }
            if (name == "dsa_score") {
                REQUIRE(is.opd.size() > 6);
                CHECK_EQ(fake_buf_of(is.opd[6].raw, (int)b.bufs.size()), tile_b);
                const int64_t off = static_cast<const int32_t*>(is.opd[6].raw) - base;
                if (is.n == 512) off512.insert(off);
                else if (is.n == 88) off88.insert(off);
                else if (is.n == 40) off40.insert(off);
                CHECK_EQ(is.opd[7].rows, 1);
            }
        }
        CHECK_EQ(n512, 9);
        CHECK_EQ(n88, 9);
        CHECK_EQ(n40, 9);
        CHECK_EQ(off512.size(), 1u);
        CHECK_EQ(off88.size(), 1u);
        CHECK_EQ(off40.size(), 1u);
        CHECK(*off512.begin() != *off88.begin());
        CHECK(*off512.begin() != *off40.begin());
        CHECK(*off88.begin() != *off40.begin());
    }
}

/* Native Ling-3.3 DSpark MLA/MoE drafter (LingV3ForCausalLMDSparkMLA):
 * verifies config parsing, tap capture at layers [55, 63, 71], replicated BF16 SWA KV group,
 * context pass tiling, query pass non-causal windowed MLA (window=2048, anchor=1), shared
 * lm_head, Markov walk, and backward-compatible max_spec=0 mode. */
TEST(ling33_dspark_declare_context_and_query_steps) {
    MetaKV mk = ling33_meta();
    mk.set("draft.dspark_config.architectures", "LingV3ForCausalLMDSparkMLA")
      .set("draft.dspark_config.num_hidden_layers", "3")
      .set("draft.dspark_config.block_size", "5")
      .set("draft.dspark_config.mask_token_id", "156894")
      .set("draft.dspark_config.markov_rank", "256")
      .set("draft.dspark_config.swa_window_size", "2048")
      .set("draft.dspark_config.num_experts", "128")
      .set("draft.dspark_config.num_experts_per_tok", "4")
      .set("draft.dspark_config.q_lora_rank", "1536")
      .set("draft.dspark_config.kv_lora_rank", "512")
      .set("draft.dspark_config.qk_nope_head_dim", "128")
      .set("draft.dspark_config.qk_rope_head_dim", "64")
      .set("draft.dspark_config.v_head_dim", "128")
      .set("draft.dspark_config.num_attention_heads", "64")
      .set("draft.dspark_config.target_layer_ids", "55,63,71");

    auto has_w = [](const RadBuilder& rb, const char* name) {
        for (const auto& w : rb.weights)
            if (w.name == name) return true;
        return false;
    };
    auto has_kv = [](const RadBuilder& rb, const char* name) {
        for (const auto& kv : rb.kv_groups)
            if (kv.name == name) return true;
        return false;
    };
    auto count_op = [](const RadBuilder& rb, const RadCtx& rc, const char* opname) {
        int n = 0;
        for (const auto& is : rc.issues)
            if (is.op > 0 && rb.ops[is.op - 1].op == opname) ++n;
        return n;
    };

    /* probe() advertises block_size=5 as default draft_depth. */
    RadArchProbe pr{};
    REQUIRE_EQ(bailing_hybrid::probe(mk.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.draft_depth, 5);

    /* Wrong max_spec (e.g. 4 != 5) is refused with RAD_E_UNSUPPORTED. */
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_tok = 16384;
        ctx.max_seqs = 2;
        ctx.max_spec = 4;
        ctx.max_ctx = 262144;
        CHECK_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_E_UNSUPPORTED);
    }

    /* max_spec=0 disables DSpark cleanly. */
    {
        RadBuilder b;
        flash_w4nl64_encs(&b);
        RadBuildCtx ctx = ling_ctx(0, 2);
        ctx.max_tok = 16384;
        ctx.max_seqs = 2;
        ctx.max_spec = 0;
        ctx.max_ctx = 262144;
        REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(b.drafter.depth, 0);
    }

    /* Full TP=2 declare + trunk tap capture + context pass + query pass (with dspark_walk_step). */
    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_tok = 16384;
    ctx.max_seqs = 2;
    ctx.max_spec = 5;
    ctx.max_ctx = 262144;
    ctx.max_enc_patches = 256;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    CHECK(bailing_hybrid::g_model[0].g.rope_mc);
    CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, 5);
    CHECK_EQ(b.drafter.window, 2049);
    CHECK_EQ(b.drafter.mask_token, 156894);
    const rad_buf taps_b = buf(b, "dspark_taps");
    CHECK(taps_b != 0);
    CHECK(buf(b, "dspark_tokens") != 0);
    CHECK(has_kv(b, "kv_dspark"));
    CHECK(has_w(b, "dspark.target_proj.weight"));
    CHECK(has_w(b, "dspark.markov_w1.weight"));
    CHECK(has_w(b, "dspark.markov_w2.weight"));
    CHECK(has_w(b, "blk.72.attn_output.weight"));
    CHECK(has_w(b, "blk.74.attn_output.weight"));

    /* Trunk step captures all 3 tapped layers (55, 63, 71). */
    {
        auto k = kit(b, {}, { 128 }, 0);
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        int tap_copies = 0;
        for (const auto& is : v[0]->issues) {
            if (is.op <= 0) continue;
            if (b.ops[is.op - 1].op == "cast" && !is.opd.empty() &&
                is.opd.back().kind == RAD_OPK_BUF && is.opd.back().handle == taps_b)
                ++tap_copies;
        }
        CHECK_EQ(tap_copies, 3);
    }

    /* Context pass (T=10000 > 8192) tiles target_proj + kv_store across 3 draft stages
     * following the trunk pass that populates transient dspark_taps. */
    {
        auto k_tr = kit(b, {}, { 10000 }, 0);
        auto k = kit(b, {}, { 10000 }, 0);
        k->b.draft_pass = -1;
        auto v = run_passes(b, bailing_hybrid::step, { k_tr.get(), k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_op(b, *v[1], "kv_store"), 2 * 3);
    }

    /* Context pass with Vision M-RoPE (rope_mixed=1) at small T=44 (<= kScratchRows, where
     * prepare_tile_plan is skipped) and tiled T=10000 (> kScratchRows). */
    {
        auto k_tr = kit(b, {}, { 44 }, 0);
        auto k = kit(b, {}, { 44 }, 0);
        std::vector<int32_t> rpos(3 * 44, 0);
        k_tr->b.rope_pos = rpos.data();
        k_tr->b.rope_mixed = 1;
        k->b.rope_pos = rpos.data();
        k->b.rope_mixed = 1;
        k->b.draft_pass = -1;
        auto v = run_passes(b, bailing_hybrid::step, { k_tr.get(), k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        int rope_3x44 = 0;
        for (const auto& is : v[1]->issues) {
            if (is.op <= 0 || b.ops[is.op - 1].op != "rope") continue;
            if (is.opd.size() >= 2 && is.opd[1].kind == RAD_OPK_RAW &&
                is.opd[1].rows == 3 && is.opd[1].cols == 44)
                ++rope_3x44;
        }
        CHECK_EQ(rope_3x44, 3);
    }
    {
        auto k_tr = kit(b, {}, { 10000 }, 0);
        auto k = kit(b, {}, { 10000 }, 0);
        std::vector<int32_t> rpos(3 * 10000, 0);
        k_tr->b.rope_pos = rpos.data();
        k_tr->b.rope_mixed = 1;
        k->b.rope_pos = rpos.data();
        k->b.rope_mixed = 1;
        k->b.draft_pass = -1;
        auto v = run_passes(b, bailing_hybrid::step, { k_tr.get(), k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_op(b, *v[1], "kv_store"), 2 * 3);
    }

    /* Query pass (S=2, block=5 -> T=10) runs 3 windowed non-causal MLA+MoE stages + walk. */
    {
        auto k = kit(b, {}, { 5, 5 }, 64);
        k->b.draft_pass = 1;
        k->b.n_out = 10;
        auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
        CHECK_PASSES(b, v);
        CHECK_EQ(count_op(b, *v[0], "mla_attn_paged"), 3);
        CHECK_EQ(count_op(b, *v[0], "logits_gemm"), 1);
        CHECK_EQ(count_op(b, *v[0], "dspark_walk_step"), 6);
    }

    /* Multi-pass {trunk, context, query} lint check with transient dspark_taps. */
    {
        auto k_trunk = kit(b, {}, { 128 }, 0);
        auto k_ctx = kit(b, {}, { 128 }, 0);
        k_ctx->b.draft_pass = -1;
        auto k_qry = kit(b, {}, { 5, 5 }, 64);
        k_qry->b.draft_pass = 1;
        k_qry->b.n_out = 10;
        auto v = run_passes(b, bailing_hybrid::step, { k_trunk.get(), k_ctx.get(), k_qry.get() },
                            0, 2);
        CHECK_PASSES(b, v);
    }

    /* shape_probe at decode max_tok=32 shrinks transient dspark_taps cleanly (768 MiB -> 0.75 MiB
     * at 32K) while keeping identical buffer count and trailing extents. */
    {
        RadBuilder pb;
        flash_w4nl64_encs(&pb);
        RadBuildCtx pctx = ctx;
        pctx.max_tok = 32;
        pctx.shape_probe = 1;
        REQUIRE_EQ(bailing_hybrid::declare(&pb, mk.meta(), &pctx), RAD_OK);
        REQUIRE_EQ(pb.bufs.size(), b.bufs.size());
        const rad_buf p_taps = buf(pb, "dspark_taps");
        REQUIRE(p_taps != 0);
        REQUIRE_EQ(p_taps, taps_b);
        CHECK_EQ((int)b.bufs[taps_b - 1].d.kind, (int)RAD_BUF_TRANSIENT);
        CHECK_EQ(b.bufs[taps_b - 1].d.shape[0], 16384LL);
        CHECK_EQ(pb.bufs[p_taps - 1].d.shape[0], 32LL);
        CHECK_EQ(pb.bufs[p_taps - 1].d.shape[1], b.bufs[taps_b - 1].d.shape[1]);
    }

    /* kv_dspark follows trunk kv_dtype: RAD_I8 (580 B/tok) for "i8", RAD_BF16 (1152 B/tok) for
     * "bf16". */
    auto find_kv = [](const RadBuilder& rb, const char* name) -> const RecKV* {
        for (const auto& kv : rb.kv_groups)
            if (kv.name == name) return &kv;
        return nullptr;
    };
    {
        RadBuilder ib;
        flash_w4nl64_encs(&ib);
        RadBuildCtx ictx = ctx;
        ictx.kv_dtype = RAD_I8;
        REQUIRE_EQ(bailing_hybrid::declare(&ib, mk.meta(), &ictx), RAD_OK);
        const RecKV* ikv = find_kv(ib, "kv_dspark");
        REQUIRE(ikv != nullptr);
        CHECK_EQ((int)ikv->d.dtype, (int)RAD_I8);
        CHECK_EQ(ikv->d.head_dim, 288LL);
        CHECK_EQ(rad_kv_group_row_elems(&ikv->d), 580LL);
        CHECK_EQ(rad_dtype_bytes(ikv->d.dtype, rad_kv_group_row_elems(&ikv->d)), 580LL);
        int dsp_store_i8 = 0, dsp_attn_i8 = 0, trunk_store_i8 = 0;
        for (size_t oi = 0; oi < ib.ops.size(); ++oi) {
            const RecOp& o = ib.ops[oi];
            if (o.op == "kv_store" && pstr(&o, "kv_dtype") == "i8" &&
                pint(&o, "head_dim") == 288) {
                if (oi >= ikv->decl_op) ++dsp_store_i8;
                else ++trunk_store_i8;
            }
            if (o.op == "mla_attn_paged" && pstr(&o, "kv_dtype") == "i8" &&
                pint(&o, "window") == 2048 && pint(&o, "anchor") == 1)
                ++dsp_attn_i8;
        }
        /* 3 draft stages x (query store + context store) = 6; 3 windowed draft attention ops. */
        CHECK_EQ(trunk_store_i8, 9);
        CHECK_EQ(dsp_store_i8, 6);
        CHECK_EQ(dsp_attn_i8, 3);
    }
    {
        const RecKV* bkv = find_kv(b, "kv_dspark");
        REQUIRE(bkv != nullptr);
        CHECK_EQ((int)bkv->d.dtype, (int)RAD_BF16);
        CHECK_EQ(bkv->d.head_dim, 288LL);
        CHECK_EQ(rad_kv_group_row_elems(&bkv->d), 576LL);
        CHECK_EQ(rad_dtype_bytes(bkv->d.dtype, rad_kv_group_row_elems(&bkv->d)), 1152LL);
        int dsp_store_bf16 = 0, dsp_attn_i8 = 0, dsp_attn_bf16 = 0;
        for (size_t oi = bkv->decl_op; oi < b.ops.size(); ++oi) {
            const RecOp& o = b.ops[oi];
            if (o.op == "kv_store" && pstr(&o, "kv_dtype") == "bf16" &&
                pint(&o, "head_dim") == 288)
                ++dsp_store_bf16;
            if (o.op == "mla_attn_paged" && pint(&o, "window") == 2048 &&
                pint(&o, "anchor") == 1) {
                if (pstr(&o, "kv_dtype") == "i8") ++dsp_attn_i8;
                else ++dsp_attn_bf16;
            }
        }
        CHECK_EQ(dsp_store_bf16, 6);
        CHECK_EQ(dsp_attn_i8, 0);
        CHECK_EQ(dsp_attn_bf16, 3);
    }

    /* Regression: op_shared_one must stay deterministic across batch growth for tape replay/audit. */
    {
        auto q5 = kit(b, {}, { 5 }, 64);
        q5->b.draft_pass = 1;
        q5->b.n_out = 5;
        auto q10a = kit(b, {}, { 5, 5 }, 64);
        q10a->b.draft_pass = 1;
        q10a->b.n_out = 10;
        auto q10b = kit(b, {}, { 5, 5 }, 64);
        q10b->b.draft_pass = 1;
        q10b->b.n_out = 10;
        auto vq = run_passes(b, bailing_hybrid::step, { q5.get(), q10a.get(), q10b.get() }, 0, 2);
        CHECK_PASSES(b, vq);
        REQUIRE_EQ(vq[1]->issues.size(), vq[2]->issues.size());
        for (size_t i = 0; i < vq[1]->issues.size(); ++i) {
            CHECK_EQ(vq[1]->issues[i].op, vq[2]->issues[i].op);
            if (vq[1]->issues[i].op > 0)
                CHECK_EQ(b.ops[vq[1]->issues[i].op - 1].op, b.ops[vq[2]->issues[i].op - 1].op);
        }

        auto t6 = kit(b, { 6 }, {});
        auto t12a = kit(b, { 6, 6 }, {});
        auto t12b = kit(b, { 6, 6 }, {});
        auto vt = run_passes(b, bailing_hybrid::step, { t6.get(), t12a.get(), t12b.get() }, 0, 2);
        CHECK_PASSES(b, vt);
        REQUIRE_EQ(vt[1]->issues.size(), vt[2]->issues.size());
        for (size_t i = 0; i < vt[1]->issues.size(); ++i) {
            CHECK_EQ(vt[1]->issues[i].op, vt[2]->issues[i].op);
            if (vt[1]->issues[i].op > 0)
                CHECK_EQ(b.ops[vt[1]->issues[i].op - 1].op, b.ops[vt[2]->issues[i].op - 1].op);
        }
    }
}

/* Regression: Ling-3.3 CSA sparse prefill and tiled MLA paths with M-RoPE (rope_pos [3, T])
 * across all batch-size bands (T=74 <= 512 where prepare_tile_plan skips, T=1024 multi-chunk
 * CSA, and T=9000 > 8192 multi-tile MLA+CSA+DSpark) and both rope_mixed=1 and rope_mixed=0. */
TEST(ling33_csa_mrope_tile_pos_all_bands) {
    MetaKV mk = ling33_meta();
    mk.set("draft.dspark_config.architectures", "LingV3ForCausalLMDSparkMLA")
      .set("draft.dspark_config.num_hidden_layers", "3")
      .set("draft.dspark_config.block_size", "5")
      .set("draft.dspark_config.mask_token_id", "156894")
      .set("draft.dspark_config.markov_rank", "256")
      .set("draft.dspark_config.swa_window_size", "2048")
      .set("draft.dspark_config.num_experts", "128")
      .set("draft.dspark_config.num_experts_per_tok", "4")
      .set("draft.dspark_config.q_lora_rank", "1536")
      .set("draft.dspark_config.kv_lora_rank", "512")
      .set("draft.dspark_config.qk_nope_head_dim", "128")
      .set("draft.dspark_config.qk_rope_head_dim", "64")
      .set("draft.dspark_config.v_head_dim", "128")
      .set("draft.dspark_config.num_attention_heads", "64")
      .set("draft.dspark_config.target_layer_ids", "55,63,71");

    RadBuilder b;
    flash_w4nl64_encs(&b);
    RadBuildCtx ctx = ling_ctx(0, 2);
    ctx.max_tok = 16384;
    ctx.max_seqs = 2;
    ctx.max_spec = 5;
    ctx.max_ctx = 262144;
    ctx.max_enc_patches = 256;
    REQUIRE_EQ(bailing_hybrid::declare(&b, mk.meta(), &ctx), RAD_OK);
    const rad_buf mrope_b = buf(b, "mrope_i32");
    REQUIRE(mrope_b != 0);

    for (int mixed : { 1, 0 }) {
        /* (a) T=74 with max_ctx=4096 -> csa_sparse=true, T <= kCsaTileRows (512). */
        {
            std::vector<int32_t> rpos(3 * 74, 0);
            auto k_tr = kit(b, {}, { 74 }, 4096);
            k_tr->b.rope_pos = rpos.data();
            k_tr->b.rope_mixed = mixed;
            auto k_ctx = kit(b, {}, { 74 }, 4096);
            k_ctx->b.rope_pos = rpos.data();
            k_ctx->b.rope_mixed = mixed;
            k_ctx->b.draft_pass = -1;
            auto v = run_passes(b, bailing_hybrid::step, { k_tr.get(), k_ctx.get() }, 0, 2);
            CHECK_PASSES(b, v);
        }
        /* (b) T=1024 with max_ctx=4096 -> 512 < T <= 8192 multi-chunk CSA sparse. */
        {
            std::vector<int32_t> rpos(3 * 1024, 0);
            auto k = kit(b, {}, { 1024 }, 4096);
            k->b.rope_pos = rpos.data();
            k->b.rope_mixed = mixed;
            auto v = run_passes(b, bailing_hybrid::step, { k.get() }, 0, 2);
            CHECK_PASSES(b, v);
            bool saw_mrope_copy = false;
            for (const auto& cp : v[0]->copies)
                if (cp.second == mrope_b) saw_mrope_copy = true;
            CHECK(saw_mrope_copy);
        }
        /* (c) T=9000 -> T > 8192 multi-tile trunk + DSpark context + query pass. */
        {
            std::vector<int32_t> rpos(3 * 9000, 0);
            auto k_tr = kit(b, {}, { 9000 }, 0);
            k_tr->b.rope_pos = rpos.data();
            k_tr->b.rope_mixed = mixed;
            auto k_ctx = kit(b, {}, { 9000 }, 0);
            k_ctx->b.rope_pos = rpos.data();
            k_ctx->b.rope_mixed = mixed;
            k_ctx->b.draft_pass = -1;
            auto v = run_passes(b, bailing_hybrid::step, { k_tr.get(), k_ctx.get() }, 0, 2);
            CHECK_PASSES(b, v);

            std::vector<int32_t> qpos(3 * 5, 0);
            auto k_qry = kit(b, {}, { 5 }, 4096);
            k_qry->b.draft_pass = 1;
            k_qry->b.n_out = 5;
            k_qry->b.rope_pos = qpos.data();
            k_qry->b.rope_mixed = mixed;
            auto vq = run_passes(b, bailing_hybrid::step, { k_qry.get() }, 0, 2);
            CHECK_PASSES(b, vq);
        }
    }
}

RAD_TEST_MAIN()
