/* Q4_0 FP32 matvec with CUDA lane/reduction order.
 * Compile AVX2/F16C, no FMA contraction and no reassociation.
 * Each worker owns disjoint output rows. No weight allocation or repack.
 */
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
# define EXPORT __declspec(dllexport)
#else
# define EXPORT __attribute__((visibility("default")))
#endif
static inline __m256 q8(__m128i q, __m256 scale, const float *x) {
    __m256i qi = _mm256_sub_epi32(_mm256_cvtepu8_epi32(q), _mm256_set1_epi32(8));
    __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(qi), scale);
    return _mm256_mul_ps(w, _mm256_loadu_ps(x));
}
EXPORT int neuraflux_q4_exact_rows(const uint8_t *weights, const float *x, float *y,
                                  int rows, int n, int first, int end) {
    if (!weights || !x || !y || rows <= 0 || n <= 0 || n % 32 || first < 0 ||
        end < first || end > rows) return 1;
    const size_t stride = (size_t)(n / 32) * 18;
    const __m128i mask = _mm_set1_epi8(15);
    for (int r = first; r < end; ++r) {
        __m256 acc[16];
        for (int l = 0; l < 16; ++l) acc[l] = _mm256_setzero_ps();
        const uint8_t *row = weights + (size_t)r * stride;
        for (int c = 0; c < n; c += 32) {
            const uint8_t *p = row + (size_t)(c / 32) * 18;
            uint16_t bits; memcpy(&bits, p, 2);
            const __m256 scale = _mm256_set1_ps(_cvtsh_ss(bits));
            const __m128i packed = _mm_loadu_si128((const __m128i *)(p + 2));
            const __m128i lo = _mm_and_si128(packed, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
            const int a = (c & 127) / 8;
            acc[a] = _mm256_add_ps(acc[a], q8(lo, scale, x+c));
            acc[a+1] = _mm256_add_ps(acc[a+1], q8(_mm_srli_si128(lo,8), scale, x+c+8));
            acc[a+2] = _mm256_add_ps(acc[a+2], q8(hi, scale, x+c+16));
            acc[a+3] = _mm256_add_ps(acc[a+3], q8(_mm_srli_si128(hi,8), scale, x+c+24));
        }
        /* Tree: lane + 64, +32, +16, +8, +4, +2, +1. */
        for(int d=8;d>0;d/=2) for(int i=0;i<d;++i) acc[i]=_mm256_add_ps(acc[i],acc[i+d]);
        float lanes[8];_mm256_storeu_ps(lanes,acc[0]);
        for(int d=4;d>0;d/=2)for(int i=0;i<d;++i)lanes[i]=lanes[i]+lanes[i+d];
        y[r]=lanes[0];
    }
    return 0;
}
