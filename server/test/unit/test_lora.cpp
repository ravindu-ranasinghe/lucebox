// Unit tests for GGUF LoRA adapter validation, loading, numerical application,
// and end-to-end synthetic Qwen3.5 forward-pass parity (CPU backend, no GPU).

#include "CppUnitTestFramework.hpp"
#include "common/lora.h"
#include "placement/device_select.h"
#include "server/http_server.h"
#include "qwen35_tiny_gdn_target.h"
#include "qwen35/graph_builders.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace CppUnitTestFramework;
using namespace luce::common;

namespace {

struct TempFile {
    std::string path;

    explicit TempFile(const char * tag) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
#if !defined(_WIN32)
        const unsigned long pid = (unsigned long)getpid();
#else
        const unsigned long pid = 0;
#endif
        path = (std::filesystem::temp_directory_path() /
                ("luce_test_lora_" + std::string(tag) + "_" +
                 std::to_string(pid) + "_" + std::to_string(seq) + ".gguf"))
                   .string();
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    TempFile(const TempFile &) = delete;
    TempFile & operator=(const TempFile &) = delete;
};

struct TensorSpec {
    std::string        name;
    ggml_type          type = GGML_TYPE_F32;
    int64_t            ne0  = 0;
    int64_t            ne1  = 0;
    std::vector<float> values_f32;
};

struct SyntheticLoraDesc {
    bool        write_general_type         = true;
    std::string general_type               = "adapter";
    bool        write_adapter_type         = true;
    std::string adapter_type               = "lora";
    bool        write_general_adapter_type = false;
    std::string general_adapter_type       = "lora";
    bool        write_arch                 = true;
    std::string arch                       = "qwen35";
    bool        write_alpha                = true;
    float       alpha                      = 8.0f;
    bool        write_alora_invocation     = false;
    std::vector<TensorSpec> tensors;
};

bool write_synthetic_lora_gguf(const std::string & path,
                               const SyntheticLoraDesc & desc) {
    gguf_context * gctx = gguf_init_empty();
    if (!gctx) return false;

    if (desc.write_general_type) {
        gguf_set_val_str(gctx, "general.type", desc.general_type.c_str());
    }
    if (desc.write_adapter_type) {
        gguf_set_val_str(gctx, "adapter.type", desc.adapter_type.c_str());
    }
    if (desc.write_general_adapter_type) {
        gguf_set_val_str(gctx, "general.adapter.type", desc.general_adapter_type.c_str());
    }
    if (desc.write_arch) {
        gguf_set_val_str(gctx, "general.architecture", desc.arch.c_str());
    }
    if (desc.write_alpha) {
        gguf_set_val_f32(gctx, "adapter.lora.alpha", desc.alpha);
    }
    if (desc.write_alora_invocation) {
        const int32_t inv[] = {1, 2, 3};
        gguf_set_arr_data(gctx, "adapter.alora.invocation_tokens", GGUF_TYPE_INT32, inv, 3);
    }

    // Allocate ggml tensors in a backing host context so gguf_write_to_file
    // serializes their data payload.
    size_t data_bytes = 0;
    for (const TensorSpec & ts : desc.tensors) {
        data_bytes += ggml_row_size(ts.type, ts.ne0) * (size_t)ts.ne1 + 64;
    }
    ggml_init_params ip{};
    ip.mem_size = (desc.tensors.size() + 8) * ggml_tensor_overhead() + data_bytes + 4096;
    ip.no_alloc = false;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    for (const TensorSpec & ts : desc.tensors) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, ts.type, ts.ne0, ts.ne1);
        ggml_set_name(t, ts.name.c_str());
        const int64_t n = ts.ne0 * ts.ne1;
        if (ts.type == GGML_TYPE_F32) {
            std::memcpy(t->data, ts.values_f32.data(), (size_t)n * sizeof(float));
        } else if (ts.type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(ts.values_f32.data(),
                                  reinterpret_cast<ggml_fp16_t *>(t->data), n);
        } else if (ts.type == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(ts.values_f32.data(),
                                   reinterpret_cast<ggml_bf16_t *>(t->data), n);
        }
        gguf_add_tensor(gctx, t);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), /*only_meta=*/false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

std::vector<float> make_deterministic(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float & x : v) x = dist(rng);
    return v;
}

// Compute y = W @ x + sum_k eff_scale_k * (B_k @ (A_k @ x)) in double precision.
// W is [in_dim, out_dim], x is [in_dim, n_tok], out is [out_dim, n_tok].
std::vector<float> ref_linear(
    int64_t in_dim, int64_t out_dim, int64_t n_tok,
    const std::vector<float> & W,
    const std::vector<float> & X) {
    std::vector<float> Y((size_t)(out_dim * n_tok), 0.0f);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int64_t i = 0; i < in_dim; ++i) {
                acc += (double)W[(size_t)(o * in_dim + i)] *
                       (double)X[(size_t)(t * in_dim + i)];
            }
            Y[(size_t)(t * out_dim + o)] = (float)acc;
        }
    }
    return Y;
}

void ref_add_lora(
    int64_t in_dim, int64_t rank, int64_t out_dim, int64_t n_tok,
    const std::vector<float> & A,
    const std::vector<float> & B,
    float eff_scale,
    const std::vector<float> & X,
    std::vector<float> & Y) {
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<double> mid((size_t)rank, 0.0);
        for (int64_t r = 0; r < rank; ++r) {
            double acc = 0.0;
            for (int64_t i = 0; i < in_dim; ++i) {
                acc += (double)A[(size_t)(r * in_dim + i)] *
                       (double)X[(size_t)(t * in_dim + i)];
            }
            mid[(size_t)r] = acc;
        }
        for (int64_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int64_t r = 0; r < rank; ++r) {
                acc += (double)B[(size_t)(o * rank + r)] * mid[(size_t)r];
            }
            Y[(size_t)(t * out_dim + o)] += (float)(acc * (double)eff_scale);
        }
    }
}

void merge_lora_into_f32_weight(
    ggml_tensor * base,
    int64_t rank,
    const std::vector<float> & A,
    const std::vector<float> & B,
    float eff_scale) {
    const int64_t in_dim  = base->ne[0];
    const int64_t out_dim = base->ne[1];
    std::vector<float> W((size_t)(in_dim * out_dim));
    ggml_backend_tensor_get(base, W.data(), 0, W.size() * sizeof(float));
    for (int64_t o = 0; o < out_dim; ++o) {
        for (int64_t r = 0; r < rank; ++r) {
            const double br = (double)B[(size_t)(o * rank + r)] * (double)eff_scale;
            for (int64_t i = 0; i < in_dim; ++i) {
                W[(size_t)(o * in_dim + i)] +=
                    (float)(br * (double)A[(size_t)(r * in_dim + i)]);
            }
        }
    }
    ggml_backend_tensor_set(base, W.data(), 0, W.size() * sizeof(float));
}

struct LoraUnitFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

}  // namespace

TEST_CASE(LoraUnitFixture, test_lora_metadata_and_schema_validation) {
    // 1. Valid adapter using standard adapter.type = "lora".
    {
        TempFile f("valid_std");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 16, 4, make_deterministic(64, 1)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 32, make_deterministic(128, 2)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(inspect_lora_gguf(f.path, info, err));
        CHECK(err.empty());
        CHECK(info.arch == "qwen35");
        CHECK(info.has_alpha);
        CHECK(info.alpha == 8.0f);
        CHECK(info.pairs.size() == 1);
        CHECK(info.pairs[0].base_name == "blk.0.attn_q.weight");
        CHECK(info.pairs[0].in_dim == 16);
        CHECK(info.pairs[0].rank == 4);
        CHECK(info.pairs[0].out_dim == 32);

        CHECK(validate_lora_adapter_for_arch({f.path, 1.0f}, "qwen35", err));
        CHECK(!validate_lora_adapter_for_arch({f.path, 1.0f}, "qwen3", err));
        CHECK(err.find("does not match base model architecture") != std::string::npos);
    }

    // 2. Valid adapter using general.adapter.type = "lora" (fallback key).
    {
        TempFile f("valid_gen_type");
        SyntheticLoraDesc d;
        d.write_adapter_type = false;
        d.write_general_adapter_type = true;
        d.general_adapter_type = "lora";
        d.write_alpha = false;
        d.tensors.push_back({"blk.0.attn_k.weight.lora_a", GGML_TYPE_F16, 16, 4, make_deterministic(64, 3)});
        d.tensors.push_back({"blk.0.attn_k.weight.lora_b", GGML_TYPE_F16, 4, 8, make_deterministic(32, 4)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(inspect_lora_gguf(f.path, info, err));
        CHECK(!info.has_alpha);
    }

    // 3. Reject wrong general.type.
    {
        TempFile f("bad_general_type");
        SyntheticLoraDesc d;
        d.general_type = "model";
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 5)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 6)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("general.type") != std::string::npos);
    }

    // 4. Reject missing/conflicting adapter.type.
    {
        TempFile f("conflict_adapter_type");
        SyntheticLoraDesc d;
        d.write_adapter_type = true;
        d.adapter_type = "lora";
        d.write_general_adapter_type = true;
        d.general_adapter_type = "control_vector";
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 7)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 8)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("conflicting") != std::string::npos);
    }

    // 5. Reject missing general.architecture.
    {
        TempFile f("no_arch");
        SyntheticLoraDesc d;
        d.write_arch = false;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 9)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 10)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("general.architecture") != std::string::npos);
    }

    // 6. Reject unpaired lora_a, unknown suffix, empty adapter, and rank mismatch.
    {
        TempFile f("unpaired");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 11)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("incomplete") != std::string::npos);
    }
    {
        TempFile f("bad_suffix");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.dora_m", GGML_TYPE_F32, 8, 2, make_deterministic(16, 12)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("unsupported tensor") != std::string::npos);
    }
    {
        TempFile f("empty");
        SyntheticLoraDesc d;
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("no lora_a/lora_b") != std::string::npos);
    }
    {
        TempFile f("rank_mismatch");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 13)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 8, make_deterministic(32, 14)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("rank mismatch") != std::string::npos);
    }
    {
        TempFile f("neg_alpha");
        SyntheticLoraDesc d;
        d.alpha = -4.0f;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 15)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 16)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("alpha") != std::string::npos);
    }

    // 7. Reject truncated file.
    {
        TempFile f("truncated");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 32, 4, make_deterministic(128, 17)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 4, 32, make_deterministic(128, 18)});
        CHECK(write_synthetic_lora_gguf(f.path, d));
        const auto sz = std::filesystem::file_size(f.path);
        std::filesystem::resize_file(f.path, sz - 16);

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("exceeds file size") != std::string::npos);
    }

    // 8. Reject activated LoRA (aLoRA) adapters with invocation tokens.
    {
        TempFile f("alora");
        SyntheticLoraDesc d;
        d.write_alora_invocation = true;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, 8, 2, make_deterministic(16, 19)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, 2, 8, make_deterministic(16, 20)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraGgufInfo info;
        std::string err;
        CHECK(!inspect_lora_gguf(f.path, info, err));
        CHECK(err.find("aLoRA") != std::string::npos);
    }
}

TEST_CASE(LoraUnitFixture, test_lora_load_validation_and_exact_math_cpu) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    constexpr int64_t kIn   = 32;
    constexpr int64_t kOut  = 24;
    constexpr int64_t kTok  = 5;
    constexpr int64_t kR1   = 4;
    constexpr int64_t kR2   = 6;

    ggml_init_params wip{};
    wip.mem_size = 16 * ggml_tensor_overhead();
    wip.no_alloc = true;
    ggml_context * wctx = ggml_init(wip);
    ggml_tensor * W = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, kIn, kOut);
    ggml_set_name(W, "blk.0.attn_q.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    CHECK(wbuf != nullptr);

    const std::vector<float> W_vals = make_deterministic((size_t)(kIn * kOut), 101);
    ggml_backend_tensor_set(W, W_vals.data(), 0, W_vals.size() * sizeof(float));

    const std::unordered_map<std::string, const ggml_tensor *> targets = {
        {"blk.0.attn_q.weight", W},
    };

    // Unmatched tensor name fails fast.
    {
        TempFile f("unmatched");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.99.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, make_deterministic((size_t)(kIn * kR1), 102)});
        d.tensors.push_back({"blk.99.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, make_deterministic((size_t)(kR1 * kOut), 103)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraWeights loaded;
        std::string err;
        CHECK(!load_lora_adapters({{f.path, 1.0f}}, "qwen35", targets, cpu, loaded, err));
        CHECK(err.find("no matching LoRA-enabled base weight") != std::string::npos);
        CHECK(loaded.empty());
    }

    // Shape mismatch against base tensor fails fast.
    {
        TempFile f("bad_shape");
        SyntheticLoraDesc d;
        d.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn + 4, kR1, make_deterministic((size_t)((kIn + 4) * kR1), 104)});
        d.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, make_deterministic((size_t)(kR1 * kOut), 105)});
        CHECK(write_synthetic_lora_gguf(f.path, d));

        LoraWeights loaded;
        std::string err;
        CHECK(!load_lora_adapters({{f.path, 1.0f}}, "qwen35", targets, cpu, loaded, err));
        CHECK(err.find("shape mismatch") != std::string::npos);
        CHECK(loaded.empty());
    }

    // Write two valid adapters (F32 with alpha=8, and BF16 without alpha) and
    // verify stacked additive composition against FP64 reference.
    TempFile f1("math_a1");
    TempFile f2("math_a2");
    const std::vector<float> A1 = make_deterministic((size_t)(kIn * kR1), 201);
    const std::vector<float> B1 = make_deterministic((size_t)(kR1 * kOut), 202);
    const std::vector<float> A2 = make_deterministic((size_t)(kIn * kR2), 203);
    const std::vector<float> B2 = make_deterministic((size_t)(kR2 * kOut), 204);

    {
        SyntheticLoraDesc d1;
        d1.alpha = 8.0f;
        d1.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        d1.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f1.path, d1));

        SyntheticLoraDesc d2;
        d2.write_alpha = false;  // No alpha => scale applied directly without / rank
        d2.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_BF16, kIn, kR2, A2});
        d2.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_BF16, kR2, kOut, B2});
        CHECK(write_synthetic_lora_gguf(f2.path, d2));
    }

    auto run_eval = [&](const LoraWeights * lora, const std::vector<float> & X) {
        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kIn, kTok);
        ggml_set_input(x);
        ggml_tensor * y = lora_apply(gctx, lora, W, x, ggml_mul_mat(gctx, W, x));
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(x, X.data(), 0, X.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> out((size_t)(kOut * kTok));
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);
        return out;
    };

    const std::vector<float> X = make_deterministic((size_t)(kIn * kTok), 301, 1.0f);
    const std::vector<float> y_base = run_eval(nullptr, X);

    // Zero scale produces bit-identical output to no-LoRA, allocates zero
    // device bytes, and leaves base weight unregistered so fused paths stay active.
    {
        LoraWeights zero_lora;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, 0.0f}}, "qwen35", targets, cpu, zero_lora, err));
        CHECK(zero_lora.buffer_bytes() == 0);
        CHECK(!zero_lora.has(W));
        CHECK(zero_lora.content_digests.size() == 1);
        const std::vector<float> y_zero = run_eval(&zero_lora, X);
        CHECK(y_zero == y_base);
    }

    // Explicit alpha == 0 matches llama.cpp fallback: scale applied directly (NOT suppressed).
    {
        TempFile f_a0("alpha_zero");
        SyntheticLoraDesc d0;
        d0.write_alpha = true;
        d0.alpha = 0.0f;
        d0.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        d0.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_a0.path, d0));

        LoraWeights loaded_a0;
        std::string err;
        CHECK(load_lora_adapters({{f_a0.path, 0.5f}}, "qwen35", targets, cpu, loaded_a0, err));
        CHECK(loaded_a0.has(W));
        const std::vector<float> y_got = run_eval(&loaded_a0, X);
        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, 0.5f, X, y_ref);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(y_got[i] - y_ref[i]));
        }
        CHECK(max_diff < 1e-4f);
    }

    // Duplicate alias spellings (with and without .weight) within one adapter fail fast.
    {
        TempFile f_dup("dup_alias");
        SyntheticLoraDesc dd;
        dd.tensors.push_back({"blk.0.attn_q.lora_a",        GGML_TYPE_F32, kIn, kR1, A1});
        dd.tensors.push_back({"blk.0.attn_q.lora_b",        GGML_TYPE_F32, kR1, kOut, B1});
        dd.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        dd.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_dup.path, dd));

        LoraWeights loaded_dup;
        std::string err;
        CHECK(!load_lora_adapters({{f_dup.path, 1.0f}}, "qwen35", targets, cpu, loaded_dup, err));
        CHECK(err.find("duplicate target weight") != std::string::npos);
        CHECK(loaded_dup.empty());
    }

    // Effective scale computed in double precision: representable scale*alpha/rank
    // succeeds without intermediate overflow, while true float32 overflow fails fast.
    {
        TempFile f_big("scale_overflow");
        SyntheticLoraDesc db;
        db.alpha = (float)kR1;  // alpha / rank == 1.0
        db.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        db.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_big.path, db));

        LoraWeights loaded_ok;
        std::string err;
        CHECK(load_lora_adapters({{f_big.path, 3e38f}}, "qwen35", targets, cpu, loaded_ok, err));

        // alpha=8, rank=4 -> 3e38 * 2 = 6e38 > FLT_MAX -> rejected.
        LoraWeights loaded_ovf;
        CHECK(!load_lora_adapters({{f1.path, 3e38f}}, "qwen35", targets, cpu, loaded_ovf, err));
        CHECK(err.find("overflows float32") != std::string::npos);
    }

    // Reload digest check: unchanged file succeeds, mutated file fails fast.
    {
        TempFile f_mut("digest_check");
        SyntheticLoraDesc dm;
        dm.tensors.push_back({"blk.0.attn_q.weight.lora_a", GGML_TYPE_F32, kIn, kR1, A1});
        dm.tensors.push_back({"blk.0.attn_q.weight.lora_b", GGML_TYPE_F32, kR1, kOut, B1});
        CHECK(write_synthetic_lora_gguf(f_mut.path, dm));

        LoraWeights first;
        std::string err;
        CHECK(load_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu, first, err));
        CHECK(first.content_digests.size() == 1);

        LoraWeights same;
        CHECK(load_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu, same, err,
                                 &first.content_digests));

        // Rewrite with different tensor data (same size) -> digest mismatch.
        dm.tensors[0].values_f32[0] += 1.0f;
        CHECK(write_synthetic_lora_gguf(f_mut.path, dm));
        LoraWeights changed;
        CHECK(!load_lora_adapters({{f_mut.path, 1.0f}}, "qwen35", targets, cpu, changed, err,
                                  &first.content_digests));
        CHECK(err.find("changed on disk") != std::string::npos);
    }

    // Half-precision (F16) activation input to lora_apply casts cleanly to F32.
    {
        LoraWeights single;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, 0.5f}}, "qwen35", targets, cpu, single, err));

        ggml_init_params gip{};
        gip.mem_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead() + 4096;
        gip.no_alloc = true;
        ggml_context * gctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * x_f16 = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, kIn, kTok);
        ggml_set_input(x_f16);
        ggml_tensor * x_f32 = ggml_cast(gctx, x_f16, GGML_TYPE_F32);
        ggml_tensor * base_y = ggml_mul_mat(gctx, W, x_f32);
        ggml_tensor * y = lora_apply(gctx, &single, W, x_f16, base_y);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        std::vector<ggml_fp16_t> X_f16(X.size());
        ggml_fp32_to_fp16_row(X.data(), X_f16.data(), (int64_t)X.size());
        ggml_backend_tensor_set(x_f16, X_f16.data(), 0, X_f16.size() * sizeof(ggml_fp16_t));
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> y_got((size_t)(kOut * kTok));
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(gctx);

        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, 0.5f * 8.0f / (float)kR1, X, y_ref);
        float max_diff = 0.0f;
        for (size_t i = 0; i < y_got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(y_got[i] - y_ref[i]));
        }
        CHECK(max_diff < 5e-3f);
    }

    // Stacked adapters match double-precision reference.
    {
        const float scale1 = 0.6f;
        const float scale2 = -0.35f;
        LoraWeights stacked;
        std::string err;
        CHECK(load_lora_adapters({{f1.path, scale1}, {f2.path, scale2}},
                                 "qwen35", targets, cpu, stacked, err));
        CHECK(stacked.total_pairs() == 2);
        CHECK(stacked.count_for(W) == 2);

        const std::vector<float> y_got = run_eval(&stacked, X);
        std::vector<float> y_ref = ref_linear(kIn, kOut, kTok, W_vals, X);
        ref_add_lora(kIn, kR1, kOut, kTok, A1, B1, scale1 * 8.0f / (float)kR1, X, y_ref);
        ref_add_lora(kIn, kR2, kOut, kTok, A2, B2, scale2, X, y_ref);

        float max_diff = 0.0f;
        for (size_t i = 0; i < y_got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(y_got[i] - y_ref[i]));
        }
        // BF16 rounding tolerance on A2/B2.
        CHECK(max_diff < 5e-3f);
    }

    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(cpu);
}

TEST_CASE(LoraUnitFixture, test_qwen35_synthetic_forward_matches_merged_weights) {
    // End-to-end Qwen3.5 (GDN layer 0 + full-attention layer 1 + SwiGLU FFN +
    // lm_head) parity test: graph-side LoRA application on a synthetic GGUF
    // adapter must match explicitly merged base weights to FP32 tolerance, and
    // scale=0 must be bit-identical to unadapted base weights.
    auto make_target = []() {
        return std::make_unique<luce_test::TinyGdnTarget>(
            ggml_backend_cpu_init(), /*state_dim=*/16, /*raw_gates=*/false);
    };
    auto t_base   = make_target();
    auto t_lora   = make_target();
    auto t_merged = make_target();
    CHECK(t_base->ok && t_lora->ok && t_merged->ok);

    constexpr int64_t kRank = 4;
    constexpr float kAlpha  = 8.0f;
    constexpr float kScale  = 0.75f;
    constexpr float kEff    = kScale * kAlpha / (float)kRank;

    struct TargetEntry {
        std::string   name;
        ggml_tensor * merged_w;
        uint32_t      seed;
    };
    std::vector<TargetEntry> adapted = {
        {"blk.0.attn_qkv.weight",    t_merged->w.layers[0].wqkv,      401},
        {"blk.0.attn_gate.weight",   t_merged->w.layers[0].wqkv_gate, 402},
        {"blk.0.ssm_beta.weight",    t_merged->w.layers[0].ssm_beta,  403},
        {"blk.0.ssm_alpha.weight",   t_merged->w.layers[0].ssm_alpha, 404},
        {"blk.0.ssm_out.weight",     t_merged->w.layers[0].ssm_out,   405},
        {"blk.0.ffn_gate.weight",    t_merged->w.layers[0].w_gate,    406},
        {"blk.0.ffn_up.weight",      t_merged->w.layers[0].w_up,      407},
        {"blk.0.ffn_down.weight",    t_merged->w.layers[0].w_down,    408},
        {"blk.1.attn_q.weight",      t_merged->w.layers[1].wq,        409},
        {"blk.1.attn_k.weight",      t_merged->w.layers[1].wk,        410},
        {"blk.1.attn_v.weight",      t_merged->w.layers[1].wv,        411},
        {"blk.1.attn_output.weight", t_merged->w.layers[1].wo,        412},
        {"blk.1.ffn_gate.weight",    t_merged->w.layers[1].w_gate,    413},
        {"blk.1.ffn_up.weight",      t_merged->w.layers[1].w_up,      414},
        {"blk.1.ffn_down.weight",    t_merged->w.layers[1].w_down,    415},
        {"output.weight",            t_merged->w.output,              416},
    };

    TempFile adapter_file("qwen35_e2e");
    SyntheticLoraDesc desc;
    desc.arch  = "qwen35";
    desc.alpha = kAlpha;
    for (const TargetEntry & te : adapted) {
        const int64_t in_dim  = te.merged_w->ne[0];
        const int64_t out_dim = te.merged_w->ne[1];
        std::vector<float> A = make_deterministic((size_t)(in_dim * kRank), te.seed, 0.15f);
        std::vector<float> B = make_deterministic((size_t)(kRank * out_dim), te.seed + 1000u, 0.15f);
        desc.tensors.push_back({te.name + ".lora_a", GGML_TYPE_F32, in_dim, kRank, A});
        desc.tensors.push_back({te.name + ".lora_b", GGML_TYPE_F32, kRank, out_dim, B});
        merge_lora_into_f32_weight(te.merged_w, kRank, A, B, kEff);
    }
    CHECK(write_synthetic_lora_gguf(adapter_file.path, desc));

    auto run_forward = [&](luce_test::TinyGdnTarget & tgt,
                           const std::vector<int32_t> & tokens) {
        const int n_tok = (int)tokens.size();
        const int hidden = tgt.w.n_embd;
        const int vocab  = tgt.w.n_vocab;
        std::vector<float> emb((size_t)(hidden * n_tok));
        CHECK(tgt.w.embedder.embed(tokens.data(), n_tok, emb.data()));

        std::vector<int32_t> pos((size_t)(4 * n_tok), 0);
        for (int i = 0; i < n_tok; ++i) {
            pos[(size_t)i] = i;
            pos[(size_t)(n_tok + i)] = i;
            pos[(size_t)(2 * n_tok + i)] = i;
        }
        std::vector<ggml_fp16_t> mask((size_t)(n_tok * n_tok));
        for (int q = 0; q < n_tok; ++q) {
            for (int k = 0; k < n_tok; ++k) {
                mask[(size_t)(q * n_tok + k)] =
                    ggml_fp32_to_fp16(k <= q ? 0.0f : -INFINITY);
            }
        }

        const size_t lora_extra = tgt.w.lora ? tgt.w.lora->total_pairs() * 4 : 0;
        const size_t n_nodes = 4096 + lora_extra;
        ggml_init_params gip{};
        gip.mem_size = ggml_tensor_overhead() * (2048 + lora_extra) +
                       ggml_graph_overhead_custom(n_nodes, false) + 2 * 1024 * 1024;
        gip.no_alloc = true;
        ggml_context * ctx = ggml_init(gip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);

        ggml_tensor * inp_emb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, n_tok, 1);
        ggml_tensor * pos_t   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tok);
        ggml_tensor * mask_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_tok, n_tok);
        ggml_set_input(inp_emb);
        ggml_set_input(pos_t);
        ggml_set_input(mask_t);

        QwenGraphInputs gi{};
        gi.inp_embed = inp_emb;
        gi.positions = pos_t;
        gi.attn_mask = mask_t;
        gi.n_tokens  = n_tok;
        gi.kv_start  = 0;
        gi.capture_layers = false;
        gi.logits_tail_rows = 1;

        QwenGraphOutputs go = build_qwen35_graph(ctx, gf, tgt.w, tgt.cache, gi);
        CHECK(go.logits != nullptr);
        ggml_set_output(go.logits);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(tgt.backend));
        CHECK(ggml_gallocr_alloc_graph(alloc, gf));
        ggml_backend_tensor_set(inp_emb, emb.data(), 0, emb.size() * sizeof(float));
        ggml_backend_tensor_set(pos_t, pos.data(), 0, pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        CHECK(ggml_backend_graph_compute(tgt.backend, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> logits((size_t)vocab);
        ggml_backend_tensor_get(go.logits, logits.data(), 0, logits.size() * sizeof(float));
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        return logits;
    };

    const std::vector<int32_t> prompt = {1, 7, 13, 29};

    // 1. Scale 0.0 -> bit-identical to unadapted base model.
    {
        auto target_map = build_qwen35_lora_target_map(t_lora->w);
        auto zero_lora = std::make_shared<LoraWeights>();
        std::string err;
        CHECK(load_lora_adapters({{adapter_file.path, 0.0f}},
                                 "qwen35", target_map, t_lora->backend, *zero_lora, err));
        t_lora->w.lora = zero_lora;

        const std::vector<float> logits_base = run_forward(*t_base, prompt);
        const std::vector<float> logits_zero = run_forward(*t_lora, prompt);
        CHECK(logits_zero == logits_base);
    }

    // 2. Non-zero scale -> matches merged-weights reference, and clearly differs from base.
    {
        auto t_lora2 = make_target();
        CHECK(t_lora2->ok);
        auto target_map = build_qwen35_lora_target_map(t_lora2->w);
        auto active_lora = std::make_shared<LoraWeights>();
        std::string err;
        CHECK(load_lora_adapters({{adapter_file.path, kScale}},
                                 "qwen35", target_map, t_lora2->backend, *active_lora, err));
        CHECK(active_lora->total_pairs() == adapted.size());
        t_lora2->w.lora = active_lora;

        const std::vector<float> logits_lora   = run_forward(*t_lora2, prompt);
        const std::vector<float> logits_merged = run_forward(*t_merged, prompt);

        float max_diff_merged = 0.0f;
        for (size_t i = 0; i < logits_lora.size(); ++i) {
            max_diff_merged = std::max(max_diff_merged, std::fabs(logits_lora[i] - logits_merged[i]));
        }
        CHECK(max_diff_merged < 1e-4f);

        // Ensure the adapter actually perturbed the outputs meaningfully.
        auto t_base2 = make_target();
        CHECK(t_base2->ok);
        const std::vector<float> logits_base2 = run_forward(*t_base2, prompt);
        float max_diff_base = 0.0f;
        for (size_t i = 0; i < logits_lora.size(); ++i) {
            max_diff_base = std::max(max_diff_base, std::fabs(logits_lora[i] - logits_base2[i]));
        }
        CHECK(max_diff_base > 1e-2f);
    }
}

TEST_CASE(LoraUnitFixture, test_props_reports_configured_loras) {
    ServerConfig cfg;
    cfg.arch       = "qwen35";
    cfg.model_path = "/tmp/fake/model.gguf";
    cfg.loras.push_back(LoraAdapterSpec{"/tmp/fake/a.gguf", 0.5f});
    cfg.loras.push_back(LoraAdapterSpec{"/tmp/fake/b.gguf", 1.25f});

    Tokenizer tok;
    PrefixCache pc(0, tok);
    ToolMemory tm;
    const json body = build_props_body(cfg, pc, tm);
    CHECK(body["runtime"].contains("loras"));
    CHECK(body["runtime"]["loras"].is_array());
    CHECK(body["runtime"]["loras"].size() == 2);
    CHECK(body["runtime"]["loras"][0]["path"] == "/tmp/fake/a.gguf");
    CHECK(std::fabs(body["runtime"]["loras"][0]["scale"].get<double>() - 0.5) < 1e-6);
    CHECK(body["runtime"]["loras"][1]["path"] == "/tmp/fake/b.gguf");
    CHECK(std::fabs(body["runtime"]["loras"][1]["scale"].get<double>() - 1.25) < 1e-6);

    // Auto placement must not pick LayerSplit when --lora requires monolithic placement.
    BackendArgs bargs;
    bargs.loras.push_back(LoraAdapterSpec{"/tmp/fake/a.gguf", 1.0f});
    CHECK(auto_multi_gpu_technique("qwen35", bargs) == MultiGpuTechnique::None);
    CHECK(auto_multi_gpu_technique("gemma4", bargs) == MultiGpuTechnique::None);
}
