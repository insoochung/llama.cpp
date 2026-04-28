// Equivalence test: dequantize_row_q4_K_lut must produce bit-identical output to
// dequantize_row_q4_K after the offline Q4_K -> Q4_K_LUT repack.

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>

// block layout (144 B) — identical between Q4_K and Q4_K_LUT:
//   [0..1]   ggml_half d
//   [2..3]   ggml_half dmin
//   [4..15]  uint8_t  scales[12]
//   [16..143] uint8_t qs[128]           (Q4_K: nibble-packed)
//             OR      qs_planes[128]    (Q4_K_LUT: 4 x 32-byte LSB-first bit-planes)
static constexpr size_t Q4K_BLOCK_BYTES = 144;

// Mirrors _convert_q4k_to_lut() in gguf_q4k_to_q4k_lut.py.
// Native Q4_K qs layout:
//   for k in [0,4): weight[64k + l] = qs[32k+l] & 0xF  (lower nibble -> sub-block 2k)
//                   weight[64k+32+l] = qs[32k+l] >> 4  (upper nibble -> sub-block 2k+1)
// Q4_K_LUT qs_planes layout (LSB-first):
//   bit j of qs_planes[p*32 + b] = bit p of weight[b*8 + j]
static void repack_q4k_block_to_lut(const uint8_t * in, uint8_t * out) {
    memcpy(out, in, 16); // d + dmin + scales verbatim

    // Unpack 256 4-bit q values in the same order as dequantize_row_q4_K.
    uint8_t q[256];
    for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 32; ++l) {
            q[k*64 +      l] = in[16 + k*32 + l] & 0x0F;
            q[k*64 + 32 + l] = in[16 + k*32 + l] >> 4;
        }
    }

    // Pack into 4 planes of 32 bytes, LSB-first.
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

static void fill_random(float * x, size_t n, uint32_t seed) {
    // Deterministic LCG; avoids platform srand() variance. Range ~[-2, 2].
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = ((s >> 8) & 0xFFFFFF) / (float)(1 << 24); // [0,1)
        x[i] = 4.0f * u - 2.0f;
    }
}

int main(void) {
    const ggml_type_traits     * tr_q4k     = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const ggml_type_traits     * tr_q4k_lut = ggml_get_type_traits(GGML_TYPE_Q4_K_LUT);
    const ggml_type_traits_cpu * cpu_q4k    = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);

    assert(tr_q4k && tr_q4k_lut && cpu_q4k);
    assert(tr_q4k_lut->type_size == tr_q4k->type_size);
    assert(tr_q4k_lut->blck_size == tr_q4k->blck_size);
    assert(tr_q4k_lut->to_float != nullptr);

    constexpr size_t QK_K = 256;
    constexpr size_t N_BLOCKS = 64;
    constexpr size_t N = N_BLOCKS * QK_K;

    std::vector<float>   src(N);
    std::vector<uint8_t> q_q4k(N_BLOCKS * Q4K_BLOCK_BYTES);
    std::vector<uint8_t> q_lut(N_BLOCKS * Q4K_BLOCK_BYTES);
    std::vector<float>   out_q4k(N);
    std::vector<float>   out_lut(N);

    int failures = 0;
    for (uint32_t seed = 1; seed <= 8; ++seed) {
        fill_random(src.data(), N, seed);

        cpu_q4k->from_float(src.data(), q_q4k.data(), N);

        for (size_t i = 0; i < N_BLOCKS; ++i) {
            repack_q4k_block_to_lut(&q_q4k[i * Q4K_BLOCK_BYTES], &q_lut[i * Q4K_BLOCK_BYTES]);
        }

        tr_q4k    ->to_float(q_q4k.data(), out_q4k.data(), N);
        tr_q4k_lut->to_float(q_lut.data(), out_lut.data(), N);

        size_t diffs = 0;
        for (size_t i = 0; i < N; ++i) {
            if (out_q4k[i] != out_lut[i]) ++diffs;
        }
        printf("seed=%u : %zu/%zu mismatched floats\n", seed, diffs, N);
        if (diffs != 0) ++failures;
    }

    if (failures) {
        printf("FAILED: %d seed(s) had mismatches\n", failures);
        return 1;
    }
    printf("OK: Q4_K_LUT dequant is bit-exact vs Q4_K across %d seeds\n", 8);
    return 0;
}
