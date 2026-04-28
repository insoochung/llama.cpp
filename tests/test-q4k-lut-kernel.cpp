// Per-tile kernel equivalence test for Q4_K_LUT CUDA mul_mat.
//
// Compares mul_mat(Q4_K_LUT, F32) vs mul_mat(Q4_K, F32) on the CUDA backend
// with identical underlying weights (Q4_K blob offline-repacked to Q4_K_LUT).
//
// Env toggle GGML_Q4K_LUT_KERNEL selects which Q4_K_LUT path is exercised:
//   1 (default): vec_dot_q4_K_lut_q8_1 / MMQ fast path  -> tight tol (1e-3)
//   0          : dequant_row_q4_K_lut -> cuBLAS oracle  -> looser tol (5e-3)
//
// Skips (returns 0) if no CUDA/HIP device is enumerated.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr size_t Q4K_BLOCK_BYTES = 144;
static constexpr size_t QK_K = 256;

// Mirror of the CPU repack helper from test-q4k-lut-dequant.cpp.
static void repack_q4k_block_to_lut(const uint8_t * in, uint8_t * out) {
    memcpy(out, in, 16); // d + dmin + scales
    uint8_t q[256];
    for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 32; ++l) {
            q[k*64 +      l] = in[16 + k*32 + l] & 0x0F;
            q[k*64 + 32 + l] = in[16 + k*32 + l] >> 4;
        }
    }
    uint8_t * planes = out + 16;
    memset(planes, 0, 128);
    for (int p = 0; p < 4; ++p) {
        for (int b = 0; b < 32; ++b) {
            uint8_t byte = 0;
            for (int j = 0; j < 8; ++j) {
                byte |= (uint8_t)(((q[b*8 + j] >> p) & 1) << j);
            }
            planes[p*32 + b] = byte;
        }
    }
}

static void fill_random_f32(float * x, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = ((s >> 8) & 0xFFFFFF) / (float)(1 << 24);
        x[i] = 4.0f * u - 2.0f;
    }
}

struct matmul_result {
    std::vector<float> out;
    bool ok;
};

static matmul_result run_matmul(
        ggml_backend_t backend,
        ggml_type wtype,
        int64_t K, int64_t M, int64_t N,
        const void * wdata, size_t wbytes,
        const float * xdata) {
    matmul_result r{};
    r.ok = false;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ 8 * ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return r;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype,         K, M);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_input(w);
    ggml_set_input(x);
    ggml_set_output(y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return r;
    }

    ggml_backend_tensor_set(w, wdata, 0, wbytes);
    ggml_backend_tensor_set(x, xdata, 0, K * N * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (ggml_gallocr_alloc_graph(galloc, gf)) {
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            r.out.resize((size_t)(M * N));
            ggml_backend_tensor_get(y, r.out.data(), 0, r.out.size() * sizeof(float));
            r.ok = true;
        }
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return r;
}

int main(void) {
    ggml_backend_load_all();

    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const char * name = ggml_backend_dev_name(d);
        if (name && (strstr(name, "CUDA") || strstr(name, "HIP") || strstr(name, "ROCm"))) {
            gpu_dev = d;
            break;
        }
    }
    if (!gpu_dev) {
        printf("SKIP: no CUDA/HIP device enumerated\n");
        return 0;
    }

    ggml_backend_t backend = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!backend) {
        printf("FAIL: ggml_backend_dev_init returned null for %s\n", ggml_backend_dev_name(gpu_dev));
        return 1;
    }

    const char * kernel_flag = std::getenv("GGML_Q4K_LUT_KERNEL");
    const bool use_kernel = (kernel_flag == nullptr) || std::atoi(kernel_flag) != 0;
    const float tol = use_kernel ? 1e-3f : 5e-3f;
    printf("device=%s | Q4K_LUT path=%s | tol=%g\n",
            ggml_backend_dev_name(gpu_dev),
            use_kernel ? "vec_dot/MMQ kernel" : "dequant->cuBLAS oracle",
            (double)tol);

    const ggml_type_traits_cpu * cpu_q4k = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    if (!cpu_q4k || !cpu_q4k->from_float) {
        printf("FAIL: Q4_K CPU from_float unavailable\n");
        ggml_backend_free(backend);
        return 1;
    }

    struct shape { int64_t K, M, N; };
    const shape shapes[] = {
        {  256,   64,  1 }, // vec path, tiny
        {  512,  128,  1 }, // vec path
        {  512,  128,  4 }, // vec path, small batch
        { 1024,  256,  8 }, // MMQ/batch boundary
        { 1024,  512, 32 }, // prefill-sized
    };

    int failures = 0;
    for (auto s : shapes) {
        const int64_t K = s.K;
        const int64_t M = s.M;
        const int64_t N = s.N;
        const size_t n_blocks = (size_t)((K * M) / (int64_t)QK_K);

        std::vector<float> wf(K * M);
        std::vector<float> xf(K * N);
        fill_random_f32(wf.data(), wf.size(), (uint32_t)(K * 1000 + M * 10 + N));
        fill_random_f32(xf.data(), xf.size(), (uint32_t)(K * 500  + M * 20 + N + 7));

        std::vector<uint8_t> wq4k(n_blocks * Q4K_BLOCK_BYTES);
        std::vector<uint8_t> wlut(n_blocks * Q4K_BLOCK_BYTES);
        cpu_q4k->from_float(wf.data(), wq4k.data(), wf.size());
        for (size_t b = 0; b < n_blocks; ++b) {
            repack_q4k_block_to_lut(&wq4k[b * Q4K_BLOCK_BYTES], &wlut[b * Q4K_BLOCK_BYTES]);
        }

        matmul_result rq = run_matmul(backend, GGML_TYPE_Q4_K,     K, M, N, wq4k.data(), wq4k.size(), xf.data());
        matmul_result rl = run_matmul(backend, GGML_TYPE_Q4_K_LUT, K, M, N, wlut.data(), wlut.size(), xf.data());
        if (!rq.ok || !rl.ok) {
            printf("[K=%lld M=%lld N=%lld] FAIL: backend compute error (q4k=%d lut=%d)\n",
                    (long long)K, (long long)M, (long long)N, (int)rq.ok, (int)rl.ok);
            ++failures;
            continue;
        }

        float max_abs = 0.f;
        float max_rel = 0.f;
        for (size_t i = 0; i < rq.out.size(); ++i) {
            const float a = rq.out[i];
            const float b = rl.out[i];
            const float diff = std::fabs(a - b);
            max_abs = std::max(max_abs, diff);
            const float denom = std::max(std::fabs(a), 1e-6f);
            const float rel = diff / denom;
            max_rel = std::max(max_rel, rel);
        }
        const bool ok = max_abs < tol;
        printf("[K=%lld M=%lld N=%lld] max_abs=%.6g max_rel=%.6g %s\n",
                (long long)K, (long long)M, (long long)N,
                (double)max_abs, (double)max_rel, ok ? "OK" : "FAIL");
        if (!ok) {
            ++failures;
        }
    }

    ggml_backend_free(backend);

    if (failures) {
        printf("FAILED: %d shape(s) mismatched\n", failures);
        return 1;
    }
    printf("OK: Q4_K_LUT mul_mat matches Q4_K on %s\n", ggml_backend_dev_name(gpu_dev));
    return 0;
}
