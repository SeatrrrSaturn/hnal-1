#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace zy {
namespace {

constexpr float kGeluK = 0.7978845608028654f;

inline float gelu_f(float x) {
    return 0.5f * x * (1.f + std::tanh(kGeluK * (x + 0.044715f * x * x * x)));
}
inline float gelu_df(float x) {
    float inner = kGeluK * (x + 0.044715f * x * x * x);
    float t = std::tanh(inner);
    return 0.5f * (1.f + t) + 0.5f * x * (1.f - t * t) * kGeluK * (1.f + 3.f * 0.044715f * x * x);
}

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ZY_AVX2 1
#endif

#ifdef ZY_AVX2
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

// 4 个 token 行 x 2 个输出权重行的点积（AVX2+FMA，W 只读一遍服务 4 行）
inline void dot4x2(const float* x0, const float* x1, const float* x2, const float* x3,
                   const float* w0, const float* w1, int in, float s[8]) {
    const int in8 = in & ~7;
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    int i = 0;
    for (; i < in8; i += 8) {
        __m256 xv0 = _mm256_loadu_ps(x0 + i);
        __m256 xv1 = _mm256_loadu_ps(x1 + i);
        __m256 xv2 = _mm256_loadu_ps(x2 + i);
        __m256 xv3 = _mm256_loadu_ps(x3 + i);
        __m256 wv = _mm256_loadu_ps(w0 + i);
        a00 = _mm256_fmadd_ps(xv0, wv, a00);
        a10 = _mm256_fmadd_ps(xv1, wv, a10);
        a20 = _mm256_fmadd_ps(xv2, wv, a20);
        a30 = _mm256_fmadd_ps(xv3, wv, a30);
        wv = _mm256_loadu_ps(w1 + i);
        a01 = _mm256_fmadd_ps(xv0, wv, a01);
        a11 = _mm256_fmadd_ps(xv1, wv, a11);
        a21 = _mm256_fmadd_ps(xv2, wv, a21);
        a31 = _mm256_fmadd_ps(xv3, wv, a31);
    }
    s[0] = hsum256(a00); s[1] = hsum256(a01);
    s[2] = hsum256(a10); s[3] = hsum256(a11);
    s[4] = hsum256(a20); s[5] = hsum256(a21);
    s[6] = hsum256(a30); s[7] = hsum256(a31);
    for (int k = i; k < in; ++k) {
        float b0 = w0[k], b1 = w1[k];
        s[0] += x0[k] * b0; s[1] += x0[k] * b1;
        s[2] += x1[k] * b0; s[3] += x1[k] * b1;
        s[4] += x2[k] * b0; s[5] += x2[k] * b1;
        s[6] += x3[k] * b0; s[7] += x3[k] * b1;
    }
}

inline void dot4x1(const float* x0, const float* x1, const float* x2, const float* x3,
                   const float* w, int in, float s[4]) {
    const int in8 = in & ~7;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int i = 0;
    for (; i < in8; i += 8) {
        __m256 wv = _mm256_loadu_ps(w + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), wv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), wv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), wv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), wv, a3);
    }
    s[0] = hsum256(a0); s[1] = hsum256(a1); s[2] = hsum256(a2); s[3] = hsum256(a3);
    for (int k = i; k < in; ++k) {
        s[0] += x0[k] * w[k]; s[1] += x1[k] * w[k];
        s[2] += x2[k] * w[k]; s[3] += x3[k] * w[k];
    }
}

inline __m256 exp256_ps(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-80.f));
    __m256 fx = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    fx = _mm256_add_ps(fx, _mm256_set1_ps(0.5f));
    __m256 tmp = _mm256_floor_ps(fx);
    __m256 mask = _mm256_cmp_ps(tmp, fx, _CMP_GT_OS);
    mask = _mm256_and_ps(mask, _mm256_set1_ps(1.0f));
    fx = _mm256_sub_ps(tmp, mask);
    tmp = _mm256_mul_ps(fx, _mm256_set1_ps(0.693359375f));
    __m256 z = _mm256_mul_ps(fx, _mm256_set1_ps(-2.12194440e-4f));
    x = _mm256_sub_ps(x, tmp);
    x = _mm256_sub_ps(x, z);
    z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_add_ps(_mm256_mul_ps(y, z), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

inline __m256 tanh256_ps(__m256 x) {
    __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.f));
    __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x);
    __m256 e = exp256_ps(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
    __m256 r = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(1.f), e),
                             _mm256_add_ps(_mm256_set1_ps(1.f), e));
    return _mm256_or_ps(r, sign);
}
#endif

inline void exp_shift_array(float* p, int n, float shift) {
#ifdef ZY_AVX2
    __m256 vshift = _mm256_set1_ps(shift);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_sub_ps(_mm256_loadu_ps(p + i), vshift);
        _mm256_storeu_ps(p + i, exp256_ps(x));
    }
    for (; i < n; ++i) p[i] = std::exp(p[i] - shift);
#else
    for (int i = 0; i < n; ++i) p[i] = std::exp(p[i] - shift);
#endif
}

// 对一行 logits 做 softmax，p 输出归一化前的 exp，返回 sum
inline float softmax_row(const float* lg, float* p, int V) {
#ifdef ZY_AVX2
    float maxv = -1e30f;
    int i = 0;
    __m256 vm = _mm256_set1_ps(-1e30f);
    for (; i + 8 <= V; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(lg + i));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vm);
    for (int k = 0; k < 8; ++k) maxv = std::max(maxv, tmp[k]);
    for (; i < V; ++i) maxv = std::max(maxv, lg[i]);
    __m256 vmax = _mm256_set1_ps(maxv);
    __m256 vs = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= V; i += 8) {
        __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(lg + i), vmax));
        _mm256_storeu_ps(p + i, e);
        vs = _mm256_add_ps(vs, e);
    }
    float sum = hsum256(vs);
    for (; i < V; ++i) {
        float e = std::exp(lg[i] - maxv);
        p[i] = e;
        sum += e;
    }
    return sum;
#else
    float maxv = -1e30f;
    for (int i = 0; i < V; ++i) maxv = std::max(maxv, lg[i]);
    float sum = 0.f;
    for (int i = 0; i < V; ++i) {
        p[i] = std::exp(lg[i] - maxv);
        sum += p[i];
    }
    return sum;
#endif
}

inline void gelu_array(const float* x, float* y, int n) {
#ifdef ZY_AVX2
    const __m256 k = _mm256_set1_ps(kGeluK);
    const __m256 c = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 x2 = _mm256_mul_ps(xv, xv);
        __m256 inner = _mm256_mul_ps(k, _mm256_mul_ps(xv, _mm256_add_ps(one, _mm256_mul_ps(c, x2))));
        __m256 t = tanh256_ps(inner);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(half, _mm256_mul_ps(xv, _mm256_add_ps(one, t))));
    }
    for (; i < n; ++i) y[i] = gelu_f(x[i]);
#else
    for (int i = 0; i < n; ++i) y[i] = gelu_f(x[i]);
#endif
}

inline void gelu_df_array(const float* x, const float* dy, float* out, int n) {
#ifdef ZY_AVX2
    const __m256 k = _mm256_set1_ps(kGeluK);
    const __m256 c = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 three = _mm256_set1_ps(3.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 x2 = _mm256_mul_ps(xv, xv);
        __m256 inner = _mm256_mul_ps(k, _mm256_mul_ps(xv, _mm256_add_ps(one, _mm256_mul_ps(c, x2))));
        __m256 t = tanh256_ps(inner);
        __m256 first = _mm256_mul_ps(half, _mm256_add_ps(one, t));
        __m256 omt = _mm256_sub_ps(one, _mm256_mul_ps(t, t));
        __m256 dk = _mm256_mul_ps(k, _mm256_add_ps(one, _mm256_mul_ps(_mm256_mul_ps(three, c), x2)));
        __m256 second = _mm256_mul_ps(_mm256_mul_ps(half, xv), _mm256_mul_ps(omt, dk));
        __m256 d = _mm256_add_ps(first, second);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(dy + i), d));
    }
    for (; i < n; ++i) out[i] = dy[i] * gelu_df(x[i]);
#else
    for (int i = 0; i < n; ++i) out[i] = dy[i] * gelu_df(x[i]);
#endif
}

// y[t,o] = bias[o] + sum_i x[t,i] * W[o,i]
void matmul_ex(const float* x, const float* W, const float* bias, float* y, int T, int in, int out) {
#ifdef ZY_AVX2
#pragma omp parallel
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        const int o_begin = (int)((long long)out * tid / nth);
        const int o_end = (int)((long long)out * (tid + 1) / nth);
        int panel = 49152 / std::max(1, in);
        panel = std::max(2, std::min(panel, 256)) & ~1;
        for (int ob = o_begin; ob < o_end; ob += panel) {
            const int oe = std::min(o_end, ob + panel);
            int t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                const float* x0 = x + (size_t)(t0 + 0) * in;
                const float* x1 = x + (size_t)(t0 + 1) * in;
                const float* x2 = x + (size_t)(t0 + 2) * in;
                const float* x3 = x + (size_t)(t0 + 3) * in;
                float* y0 = y + (size_t)(t0 + 0) * out;
                float* y1 = y + (size_t)(t0 + 1) * out;
                float* y2 = y + (size_t)(t0 + 2) * out;
                float* y3 = y + (size_t)(t0 + 3) * out;
                int o = ob;
                for (; o + 1 < oe; o += 2) {
                    float s[8];
                    dot4x2(x0, x1, x2, x3, W + (size_t)o * in, W + (size_t)(o + 1) * in, in, s);
                    float b0 = bias ? bias[o] : 0.f, b1 = bias ? bias[o + 1] : 0.f;
                    y0[o] = s[0] + b0; y0[o + 1] = s[1] + b1;
                    y1[o] = s[2] + b0; y1[o + 1] = s[3] + b1;
                    y2[o] = s[4] + b0; y2[o + 1] = s[5] + b1;
                    y3[o] = s[6] + b0; y3[o + 1] = s[7] + b1;
                }
                if (o < oe) {
                    float s[4];
                    dot4x1(x0, x1, x2, x3, W + (size_t)o * in, in, s);
                    float b0 = bias ? bias[o] : 0.f;
                    y0[o] = s[0] + b0; y1[o] = s[1] + b0;
                    y2[o] = s[2] + b0; y3[o] = s[3] + b0;
                }
            }
            for (; t0 < T; ++t0) {
                const float* xr = x + (size_t)t0 * in;
                float* yr = y + (size_t)t0 * out;
                for (int o = ob; o < oe; ++o) {
                    const float* w = W + (size_t)o * in;
                    float s = bias ? bias[o] : 0.f;
                    for (int i = 0; i < in; ++i) s += xr[i] * w[i];
                    yr[o] = s;
                }
            }
        }
    }
#else
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t)t * in;
        float* yr = y + (size_t)t * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = W + (size_t)o * in;
            float s = bias ? bias[o] : 0.f;
            for (int i = 0; i < in; ++i) s += xr[i] * wr[i];
            yr[o] = s;
        }
    }
#endif
}

void matmul(const float* x, const float* W, float* y, int T, int in, int out) {
    matmul_ex(x, W, nullptr, y, T, in, out);
}

void matmul_bias(const float* x, const float* W, const float* b, float* y, int T, int in, int out) {
    matmul_ex(x, W, b, y, T, in, out);
}

// dx[t,i] = sum_o dy[t,o] * W[o,i]
void matmul_backward_input(const float* dy, const float* W, float* dx, int T, int in, int out) {
#ifdef ZY_AVX2
    const int in8 = in & ~7;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    std::vector<float> parts((size_t)max_threads * T * in, 0.f);
#pragma omp parallel
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        float* dxl = parts.data() + (size_t)tid * T * in;
        const int o_begin = (int)((long long)out * tid / nth);
        const int o_end = (int)((long long)out * (tid + 1) / nth);
        int panel = 49152 / std::max(1, in);
        panel = std::max(1, std::min(panel, 512));
        for (int ob = o_begin; ob < o_end; ob += panel) {
            const int oe = std::min(o_end, ob + panel);
            int t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                float* d0 = dxl + (size_t)(t0 + 0) * in;
                float* d1 = dxl + (size_t)(t0 + 1) * in;
                float* d2 = dxl + (size_t)(t0 + 2) * in;
                float* d3 = dxl + (size_t)(t0 + 3) * in;
                for (int o = ob; o < oe; ++o) {
                    const float q0 = dy[(size_t)(t0 + 0) * out + o];
                    const float q1 = dy[(size_t)(t0 + 1) * out + o];
                    const float q2 = dy[(size_t)(t0 + 2) * out + o];
                    const float q3 = dy[(size_t)(t0 + 3) * out + o];
                    if (q0 == 0.f && q1 == 0.f && q2 == 0.f && q3 == 0.f) continue;
                    const float* w = W + (size_t)o * in;
                    const __m256 v0 = _mm256_set1_ps(q0), v1 = _mm256_set1_ps(q1);
                    const __m256 v2 = _mm256_set1_ps(q2), v3 = _mm256_set1_ps(q3);
                    int i = 0;
                    for (; i < in8; i += 8) {
                        __m256 wv = _mm256_loadu_ps(w + i);
                        _mm256_storeu_ps(d0 + i, _mm256_fmadd_ps(v0, wv, _mm256_loadu_ps(d0 + i)));
                        _mm256_storeu_ps(d1 + i, _mm256_fmadd_ps(v1, wv, _mm256_loadu_ps(d1 + i)));
                        _mm256_storeu_ps(d2 + i, _mm256_fmadd_ps(v2, wv, _mm256_loadu_ps(d2 + i)));
                        _mm256_storeu_ps(d3 + i, _mm256_fmadd_ps(v3, wv, _mm256_loadu_ps(d3 + i)));
                    }
                    for (; i < in; ++i) {
                        float wv = w[i];
                        d0[i] += q0 * wv; d1[i] += q1 * wv;
                        d2[i] += q2 * wv; d3[i] += q3 * wv;
                    }
                }
            }
            for (; t0 < T; ++t0) {
                float* d0 = dxl + (size_t)t0 * in;
                for (int o = ob; o < oe; ++o) {
                    const float q = dy[(size_t)t0 * out + o];
                    if (q == 0.f) continue;
                    const float* w = W + (size_t)o * in;
                    for (int i = 0; i < in; ++i) d0[i] += q * w[i];
                }
            }
        }
    }
    const size_t n = (size_t)T * in;
#pragma omp parallel for schedule(static)
    for (long long idx = 0; idx < (long long)n; ++idx) {
        float s = 0.f;
        for (int tid = 0; tid < max_threads; ++tid) s += parts[(size_t)tid * n + (size_t)idx];
        dx[idx] = s;
    }
#else
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        const float* dyr = dy + (size_t)t * out;
        float* dxr = dx + (size_t)t * in;
        for (int i = 0; i < in; ++i) dxr[i] = 0.f;
        for (int o = 0; o < out; ++o) {
            const float d = dyr[o];
            if (d == 0.f) continue;
            const float* wr = W + (size_t)o * in;
            for (int i = 0; i < in; ++i) dxr[i] += d * wr[i];
        }
    }
#endif
}

// dW[o,i] += sum_t dy[t,o] * x[t,i]
void matmul_backward_weight(const float* x, const float* dy, float* dW, int T, int in, int out) {
#ifdef ZY_AVX2
    const int in8 = in & ~7;
    const int out8 = out & ~7;
#pragma omp parallel for schedule(static)
    for (int o0 = 0; o0 < out8; o0 += 8) {
        float* w0 = dW + (size_t)(o0 + 0) * in;
        float* w1 = dW + (size_t)(o0 + 1) * in;
        float* w2 = dW + (size_t)(o0 + 2) * in;
        float* w3 = dW + (size_t)(o0 + 3) * in;
        float* w4 = dW + (size_t)(o0 + 4) * in;
        float* w5 = dW + (size_t)(o0 + 5) * in;
        float* w6 = dW + (size_t)(o0 + 6) * in;
        float* w7 = dW + (size_t)(o0 + 7) * in;
        for (int i = 0; i < in8; i += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
            for (int t = 0; t < T; ++t) {
                __m256 xv = _mm256_loadu_ps(x + (size_t)t * in + i);
                const float* d = dy + (size_t)t * out + o0;
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(d[0]), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(d[1]), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(d[2]), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(d[3]), xv, a3);
                a4 = _mm256_fmadd_ps(_mm256_set1_ps(d[4]), xv, a4);
                a5 = _mm256_fmadd_ps(_mm256_set1_ps(d[5]), xv, a5);
                a6 = _mm256_fmadd_ps(_mm256_set1_ps(d[6]), xv, a6);
                a7 = _mm256_fmadd_ps(_mm256_set1_ps(d[7]), xv, a7);
            }
            _mm256_storeu_ps(w0 + i, _mm256_add_ps(_mm256_loadu_ps(w0 + i), a0));
            _mm256_storeu_ps(w1 + i, _mm256_add_ps(_mm256_loadu_ps(w1 + i), a1));
            _mm256_storeu_ps(w2 + i, _mm256_add_ps(_mm256_loadu_ps(w2 + i), a2));
            _mm256_storeu_ps(w3 + i, _mm256_add_ps(_mm256_loadu_ps(w3 + i), a3));
            _mm256_storeu_ps(w4 + i, _mm256_add_ps(_mm256_loadu_ps(w4 + i), a4));
            _mm256_storeu_ps(w5 + i, _mm256_add_ps(_mm256_loadu_ps(w5 + i), a5));
            _mm256_storeu_ps(w6 + i, _mm256_add_ps(_mm256_loadu_ps(w6 + i), a6));
            _mm256_storeu_ps(w7 + i, _mm256_add_ps(_mm256_loadu_ps(w7 + i), a7));
        }
        for (int i = in8; i < in; ++i) {
            float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int t = 0; t < T; ++t) {
                float xv = x[(size_t)t * in + i];
                const float* d = dy + (size_t)t * out + o0;
                for (int r = 0; r < 8; ++r) s[r] += d[r] * xv;
            }
            for (int r = 0; r < 8; ++r) dW[(size_t)(o0 + r) * in + i] += s[r];
        }
    }
    for (int o = out8; o < out; ++o) {
        float* dwr = dW + (size_t)o * in;
        for (int t = 0; t < T; ++t) {
            const float d = dy[(size_t)t * out + o];
            if (d == 0.f) continue;
            const float* xr = x + (size_t)t * in;
            for (int i = 0; i < in; ++i) dwr[i] += d * xr[i];
        }
    }
#else
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out; ++o) {
        float* dwr = dW + (size_t)o * in;
        for (int t = 0; t < T; ++t) {
            const float d = dy[(size_t)t * out + o];
            if (d == 0.f) continue;
            const float* xr = x + (size_t)t * in;
            for (int i = 0; i < in; ++i) dwr[i] += d * xr[i];
        }
    }
#endif
}

// y[o] = sum_i x[i] * W[o,i] + b[o]（单行，增量推理用）
void matvec(const float* x, const float* W, const float* b, float* y, int in, int out) {
#pragma omp parallel for schedule(static) if (out >= 512)
    for (int o = 0; o < out; ++o) {
        const float* wr = W + (size_t)o * in;
        float s = b ? b[o] : 0.f;
        for (int i = 0; i < in; ++i) s += x[i] * wr[i];
        y[o] = s;
    }
}

void layernorm_row(const float* x, int D, const float* g, const float* b, float eps, float* y) {
    float mean = 0.f;
    for (int i = 0; i < D; ++i) mean += x[i];
    mean /= (float)D;
    float var = 0.f;
    for (int i = 0; i < D; ++i) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)D;
    float rstd = 1.f / std::sqrt(var + eps);
    for (int i = 0; i < D; ++i) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
}

void layernorm_forward(const float* x, int T, int D, const float* g, const float* b, float eps,
                       float* y, float* mean_out, float* rstd_out) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t)t * D;
        float* yr = y + (size_t)t * D;
        float mean = 0.f;
        for (int i = 0; i < D; ++i) mean += xr[i];
        mean /= (float)D;
        float var = 0.f;
        for (int i = 0; i < D; ++i) {
            float d = xr[i] - mean;
            var += d * d;
        }
        var /= (float)D;
        float rstd = 1.f / std::sqrt(var + eps);
        mean_out[t] = mean;
        rstd_out[t] = rstd;
        for (int i = 0; i < D; ++i) yr[i] = (xr[i] - mean) * rstd * g[i] + b[i];
    }
}

void layernorm_backward(const float* x, const float* dy, int T, int D, const float* g,
                        const float* mean, const float* rstd, float* dx, float* dg, float* db) {
    std::vector<float> dxhat(D), temp(D);
    for (int t = 0; t < T; ++t) {
        const float* xr = x + (size_t)t * D;
        const float* dyr = dy + (size_t)t * D;
        float* dxr = dx + (size_t)t * D;
        float m = mean[t];
        float r = rstd[t];
        float sum1 = 0.f, sum2 = 0.f;
        for (int i = 0; i < D; ++i) {
            float xh = (xr[i] - m) * r;
            float dh = dyr[i] * g[i];
            dxhat[i] = dh;
            dg[i] += dyr[i] * xh;
            db[i] += dyr[i];
            sum1 += dh;
            sum2 += dh * xh;
        }
        sum1 /= (float)D;
        sum2 /= (float)D;
        for (int i = 0; i < D; ++i) {
            float xh = (xr[i] - m) * r;
            dxr[i] = r * (dxhat[i] - sum1 - xh * sum2);
        }
    }
}

}  // namespace

void Model::init(const ModelConfig& c, Rng& rng) {
    cfg = c;
    params.clear();
    layer_refs.clear();
    step = 0;

    auto add_param = [&](const std::string& name, int rows, int cols, float std_init) {
        Param p;
        p.name = name;
        p.rows = rows;
        p.cols = cols;
        p.alloc();
        for (auto& v : p.w) v = rng.normal(0.f, std_init);
        params.push_back(std::move(p));
        return (int)params.size() - 1;
    };
    auto add_const = [&](const std::string& name, int rows, int cols, float val) {
        Param p;
        p.name = name;
        p.rows = rows;
        p.cols = cols;
        p.alloc();
        for (auto& v : p.w) v = val;
        params.push_back(std::move(p));
        return (int)params.size() - 1;
    };

    const int D = cfg.d_model, V = cfg.vocab_size, F = cfg.d_ff;
    tok_emb = add_param("tok_emb", V, D, 0.02f);
    pos_emb = add_param("pos_emb", cfg.max_seq, D, 0.01f);

    float residual_std = 0.02f / std::sqrt(2.f * (float)cfg.n_layers);
    for (int l = 0; l < cfg.n_layers; ++l) {
        LayerRef r;
        r.ln1g = add_const(fmt("l%d.ln1.g", l), 1, D, 1.f);
        r.ln1b = add_const(fmt("l%d.ln1.b", l), 1, D, 0.f);
        r.wqkv = add_param(fmt("l%d.attn.wqkv", l), 3 * D, D, 0.02f);
        r.wo = add_param(fmt("l%d.attn.wo", l), D, D, residual_std);
        r.ln2g = add_const(fmt("l%d.ln2.g", l), 1, D, 1.f);
        r.ln2b = add_const(fmt("l%d.ln2.b", l), 1, D, 0.f);
        r.w1 = add_param(fmt("l%d.mlp.w1", l), F, D, 0.02f);
        r.b1 = add_const(fmt("l%d.mlp.b1", l), 1, F, 0.f);
        r.w2 = add_param(fmt("l%d.mlp.w2", l), D, F, residual_std);
        r.b2 = add_const(fmt("l%d.mlp.b2", l), 1, D, 0.f);
        layer_refs.push_back(r);
    }
    lnf_g = add_const("lnf.g", 1, D, 1.f);
    lnf_b = add_const("lnf.b", 1, D, 0.f);
}

void Model::zero_grad() {
    for (auto& p : params) std::fill(p.g.begin(), p.g.end(), 0.f);
}

void Model::scale_grads(float s) {
    for (auto& p : params)
        for (float& g : p.g) g *= s;
}

size_t Model::num_params() const {
    size_t n = 0;
    for (const auto& p : params) n += p.size();
    return n;
}

void Model::summary() const {
    size_t total = num_params();
    ZY_INFO("模型: %s", cfg.describe().c_str());
    ZY_INFO("参数量: %.2f M (%zu)", total / 1e6, total);
    for (const auto& p : params) {
        if (p.rows * p.cols >= 4096)
            ZY_INFO("  %-14s [%d x %d]", p.name.c_str(), p.rows, p.cols);
    }
}

void Model::forward(const int* tokens, int T, std::vector<float>& logits) {
    const int D = cfg.d_model, V = cfg.vocab_size, F = cfg.d_ff, H = cfg.n_heads, dh = cfg.head_dim();
    const float eps = cfg.ln_eps;
    if ((int)cache_.size() != cfg.n_layers || cache_T_ != T) {
        cache_.assign(cfg.n_layers, LayerCache{});
        cache_T_ = T;
    }
    std::vector<float> x((size_t)T * D);
    const auto& emb = params[tok_emb].w;
    const auto& pe = params[pos_emb].w;
    for (int t = 0; t < T; ++t) {
        const float* e = &emb[(size_t)tokens[t] * D];
        const float* p = &pe[(size_t)(t % cfg.max_seq) * D];
        for (int i = 0; i < D; ++i) x[(size_t)t * D + i] = e[i] + p[i];
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& ref = layer_refs[l];
        auto& c = cache_[l];
        c.xin = x;
        c.ln1.assign((size_t)T * D, 0.f);
        c.mean1.assign(T, 0.f);
        c.rstd1.assign(T, 0.f);
        layernorm_forward(x.data(), T, D, params[ref.ln1g].w.data(), params[ref.ln1b].w.data(), eps,
                          c.ln1.data(), c.mean1.data(), c.rstd1.data());
        c.qkv.assign((size_t)T * 3 * D, 0.f);
        matmul(c.ln1.data(), params[ref.wqkv].w.data(), c.qkv.data(), T, D, 3 * D);

        c.attn.assign((size_t)H * T * T, 0.f);
        c.concat.assign((size_t)T * D, 0.f);
        const float scale = 1.f / std::sqrt((float)dh);
#pragma omp parallel for schedule(static)
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < T; ++t) {
                const float* q = &c.qkv[(size_t)t * 3 * D + h * dh];
                float* probs = &c.attn[((size_t)h * T + t) * T];
                float maxv = -1e30f;
                for (int s = 0; s <= t; ++s) {
                    const float* k = &c.qkv[(size_t)s * 3 * D + D + h * dh];
                    float dot = 0.f;
                    for (int d = 0; d < dh; ++d) dot += q[d] * k[d];
                    dot *= scale;
                    probs[s] = dot;
                    if (dot > maxv) maxv = dot;
                }
                exp_shift_array(probs, t + 1, maxv);
                float sum = 0.f;
                for (int s = 0; s <= t; ++s) sum += probs[s];
                float inv = 1.f / sum;
                for (int s = 0; s <= t; ++s) probs[s] *= inv;
                float* out = &c.concat[(size_t)t * D + h * dh];
                for (int d = 0; d < dh; ++d) out[d] = 0.f;
                for (int s = 0; s <= t; ++s) {
                    const float p = probs[s];
                    const float* v = &c.qkv[(size_t)s * 3 * D + 2 * D + h * dh];
                    for (int d = 0; d < dh; ++d) out[d] += p * v[d];
                }
            }
        }

        c.proj.assign((size_t)T * D, 0.f);
        matmul(c.concat.data(), params[ref.wo].w.data(), c.proj.data(), T, D, D);
        c.x1.assign((size_t)T * D, 0.f);
        for (size_t i = 0; i < (size_t)T * D; ++i) c.x1[i] = x[i] + c.proj[i];

        c.ln2.assign((size_t)T * D, 0.f);
        c.mean2.assign(T, 0.f);
        c.rstd2.assign(T, 0.f);
        layernorm_forward(c.x1.data(), T, D, params[ref.ln2g].w.data(), params[ref.ln2b].w.data(),
                          eps, c.ln2.data(), c.mean2.data(), c.rstd2.data());

        c.ff1.assign((size_t)T * F, 0.f);
        matmul_bias(c.ln2.data(), params[ref.w1].w.data(), params[ref.b1].w.data(), c.ff1.data(),
                    T, D, F);
        c.gelu.assign((size_t)T * F, 0.f);
        gelu_array(c.ff1.data(), c.gelu.data(), T * F);
        c.ff2.assign((size_t)T * D, 0.f);
        matmul_bias(c.gelu.data(), params[ref.w2].w.data(), params[ref.b2].w.data(), c.ff2.data(),
                    T, F, D);
        x.assign((size_t)T * D, 0.f);
        for (size_t i = 0; i < (size_t)T * D; ++i) x[i] = c.x1[i] + c.ff2[i];
    }

    xfin_ = x;
    xf_.assign((size_t)T * D, 0.f);
    meanf_.assign(T, 0.f);
    rstdf_.assign(T, 0.f);
    layernorm_forward(xfin_.data(), T, D, params[lnf_g].w.data(), params[lnf_b].w.data(), eps,
                      xf_.data(), meanf_.data(), rstdf_.data());
    logits.assign((size_t)T * V, 0.f);
    matmul(xf_.data(), params[tok_emb].w.data(), logits.data(), T, D, V);
}

void Model::kv_reset() {
    const int D = cfg.d_model;
    kv_k_.assign(cfg.n_layers, {});
    kv_v_.assign(cfg.n_layers, {});
    for (int l = 0; l < cfg.n_layers; ++l) {
        kv_k_[l].assign((size_t)cfg.max_seq * D, 0.f);
        kv_v_[l].assign((size_t)cfg.max_seq * D, 0.f);
    }
    kx_.assign(D, 0.f);
    kln_.assign(D, 0.f);
    kqkv_.assign((size_t)3 * D, 0.f);
    katt_.assign(D, 0.f);
    kproj_.assign(D, 0.f);
    kx1_.assign(D, 0.f);
    kln2_.assign(D, 0.f);
    kff1_.assign(cfg.d_ff, 0.f);
    kgelu_.assign(cfg.d_ff, 0.f);
    kff2_.assign(D, 0.f);
    kxf_.assign(D, 0.f);
    kscore_.assign(cfg.max_seq, 0.f);
    kv_pos_ = -1;
}

void Model::kv_forward(int token, int pos, std::vector<float>& logits) {
    const int D = cfg.d_model, V = cfg.vocab_size, F = cfg.d_ff, H = cfg.n_heads, dh = cfg.head_dim();
    if (pos < 0 || pos >= cfg.max_seq) return;
    if ((int)kv_k_.size() != cfg.n_layers) kv_reset();
    const float eps = cfg.ln_eps;

    const float* e = &params[tok_emb].w[(size_t)token * D];
    const float* p = &params[pos_emb].w[(size_t)pos * D];
    for (int i = 0; i < D; ++i) kx_[i] = e[i] + p[i];

    const float scale = 1.f / std::sqrt((float)dh);
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& ref = layer_refs[l];
        layernorm_row(kx_.data(), D, params[ref.ln1g].w.data(), params[ref.ln1b].w.data(), eps,
                      kln_.data());
        matvec(kln_.data(), params[ref.wqkv].w.data(), nullptr, kqkv_.data(), D, 3 * D);

        float* K = kv_k_[l].data() + (size_t)pos * D;
        float* Vc = kv_v_[l].data() + (size_t)pos * D;
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < dh; ++d) {
                K[h * dh + d] = kqkv_[D + h * dh + d];
                Vc[h * dh + d] = kqkv_[2 * D + h * dh + d];
            }
        }

        for (int h = 0; h < H; ++h) {
            const float* q = &kqkv_[h * dh];
            float* sc = kscore_.data();
            float maxv = -1e30f;
            for (int s = 0; s <= pos; ++s) {
                const float* k = &kv_k_[l][(size_t)s * D + h * dh];
                float dot = 0.f;
                for (int d = 0; d < dh; ++d) dot += q[d] * k[d];
                dot *= scale;
                sc[s] = dot;
                if (dot > maxv) maxv = dot;
            }
            float sum = 0.f;
            for (int s = 0; s <= pos; ++s) {
                float ex = std::exp(sc[s] - maxv);
                sc[s] = ex;
                sum += ex;
            }
            float inv = 1.f / sum;
            float* out = &katt_[h * dh];
            for (int d = 0; d < dh; ++d) out[d] = 0.f;
            for (int s = 0; s <= pos; ++s) {
                const float pr = sc[s] * inv;
                const float* v = &kv_v_[l][(size_t)s * D + h * dh];
                for (int d = 0; d < dh; ++d) out[d] += pr * v[d];
            }
        }

        matvec(katt_.data(), params[ref.wo].w.data(), nullptr, kproj_.data(), D, D);
        for (int i = 0; i < D; ++i) kx1_[i] = kx_[i] + kproj_[i];

        layernorm_row(kx1_.data(), D, params[ref.ln2g].w.data(), params[ref.ln2b].w.data(), eps,
                      kln2_.data());
        matvec(kln2_.data(), params[ref.w1].w.data(), params[ref.b1].w.data(), kff1_.data(), D, F);
        for (int i = 0; i < F; ++i) kgelu_[i] = gelu_f(kff1_[i]);
        matvec(kgelu_.data(), params[ref.w2].w.data(), params[ref.b2].w.data(), kff2_.data(), F, D);
        for (int i = 0; i < D; ++i) kx_[i] = kx1_[i] + kff2_[i];
    }

    layernorm_row(kx_.data(), D, params[lnf_g].w.data(), params[lnf_b].w.data(), eps, kxf_.data());
    logits.assign((size_t)V, 0.f);
    matvec(kxf_.data(), params[tok_emb].w.data(), nullptr, logits.data(), D, V);
    kv_pos_ = pos;
}

float Model::loss_only(const int* tokens, int T) {
    std::vector<float> logits;
    forward(tokens, T, logits);
    const int V = cfg.vocab_size;
    const int count = T - 1;
    double loss = 0.0;
#pragma omp parallel
    {
        std::vector<float> p(V);
        double ll = 0.0;
#pragma omp for schedule(static)
        for (int t = 0; t < count; ++t) {
            const float* lg = &logits[(size_t)t * V];
            float sum = softmax_row(lg, p.data(), V);
            ll += -(std::log((double)(p[tokens[t + 1]] / sum)));
        }
#pragma omp atomic
        loss += ll;
    }
    return (float)(loss / std::max(1, count));
}

float Model::backward_accumulate(const int* tokens, int T) {
    const int D = cfg.d_model, V = cfg.vocab_size, F = cfg.d_ff, H = cfg.n_heads, dh = cfg.head_dim();
    std::vector<float> logits;
    forward(tokens, T, logits);

    // ---- 交叉熵与 dlogits ----
    std::vector<float> dlogits((size_t)T * V, 0.f);
    double loss = 0.0;
    const int count = T - 1;
    const float inv_count = 1.f / (float)count;
#pragma omp parallel
    {
        std::vector<float> p(V);
        double ll = 0.0;
#pragma omp for schedule(static)
        for (int t = 0; t < count; ++t) {
            const float* lg = &logits[(size_t)t * V];
            float sum = softmax_row(lg, p.data(), V);
            ll += -std::log((double)(p[tokens[t + 1]] / sum));
            float* dl = &dlogits[(size_t)t * V];
            float coef = inv_count / sum;
            int v = 0;
#ifdef ZY_AVX2
            __m256 vc = _mm256_set1_ps(coef);
            for (; v + 8 <= V; v += 8) {
                _mm256_storeu_ps(dl + v, _mm256_mul_ps(_mm256_loadu_ps(p.data() + v), vc));
            }
#endif
            for (; v < V; ++v) dl[v] = p[v] * coef;
            dl[tokens[t + 1]] -= inv_count;
        }
#pragma omp atomic
        loss += ll;
    }

    std::vector<float> dx((size_t)T * D, 0.f);
    std::vector<float> dcur((size_t)T * D, 0.f);
    std::vector<float> dtmp((size_t)T * D, 0.f);
    std::vector<float> dqkv((size_t)T * 3 * D, 0.f);
    std::vector<float> dconcat((size_t)T * D, 0.f);
    std::vector<float> dff((size_t)T * F, 0.f);
    std::vector<float> dgelu((size_t)T * F, 0.f);
    std::vector<float> dattn((size_t)T * T, 0.f);

    // ---- 输出头（权重与词嵌入共享）----
    {
        auto& emb = params[tok_emb];
        matmul_backward_input(dlogits.data(), emb.w.data(), dx.data(), T, D, V);
        matmul_backward_weight(xf_.data(), dlogits.data(), emb.g.data(), T, D, V);
    }
    // ---- 末层 LayerNorm ----
    layernorm_backward(xfin_.data(), dx.data(), T, D, params[lnf_g].w.data(), meanf_.data(),
                       rstdf_.data(), dcur.data(), params[lnf_g].g.data(), params[lnf_b].g.data());

    const float scale = 1.f / std::sqrt((float)dh);
    for (int l = cfg.n_layers - 1; l >= 0; --l) {
        const auto& ref = layer_refs[l];
        auto& c = cache_[l];

        // ---- MLP ----
        // dW2 += gelu^T dcur ; db2 += sum dcur ; dgelu = dcur W2
        matmul_backward_weight(c.gelu.data(), dcur.data(), params[ref.w2].g.data(), T, F, D);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < F; ++j) dgelu[(size_t)t * F + j] = 0.f;
        }
        matmul_backward_input(dcur.data(), params[ref.w2].w.data(), dgelu.data(), T, F, D);
        for (int i = 0; i < D; ++i) {
            float s = 0.f;
            for (int t = 0; t < T; ++t) s += dcur[(size_t)t * D + i];
            params[ref.b2].g[i] += s;
        }
        gelu_df_array(c.ff1.data(), dgelu.data(), dff.data(), T * F);
        matmul_backward_weight(c.ln2.data(), dff.data(), params[ref.w1].g.data(), T, D, F);
        for (int i = 0; i < F; ++i) {
            float s = 0.f;
            for (int t = 0; t < T; ++t) s += dff[(size_t)t * F + i];
            params[ref.b1].g[i] += s;
        }
        std::vector<float> dln2((size_t)T * D, 0.f);
        matmul_backward_input(dff.data(), params[ref.w1].w.data(), dln2.data(), T, D, F);
        std::vector<float> dx1((size_t)T * D, 0.f);
        layernorm_backward(c.x1.data(), dln2.data(), T, D, params[ref.ln2g].w.data(),
                           c.mean2.data(), c.rstd2.data(), dx1.data(), params[ref.ln2g].g.data(),
                           params[ref.ln2b].g.data());
        for (size_t i = 0; i < (size_t)T * D; ++i) dx1[i] += dcur[i];

        // ---- Attention ----
        matmul_backward_weight(c.concat.data(), dx1.data(), params[ref.wo].g.data(), T, D, D);
        matmul_backward_input(dx1.data(), params[ref.wo].w.data(), dconcat.data(), T, D, D);

        std::fill(dqkv.begin(), dqkv.end(), 0.f);
        std::vector<float> dq((size_t)T * D, 0.f), dk((size_t)T * D, 0.f), dv((size_t)T * D, 0.f);
#pragma omp parallel for schedule(static)
        for (int h = 0; h < H; ++h) {
            std::vector<float> dO(dh), dP(T), dS(T);
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < dh; ++d) dO[d] = dconcat[(size_t)t * D + h * dh + d];
                const float* probs = &c.attn[((size_t)h * T + t) * T];
                float dsum = 0.f;
                for (int s = 0; s <= t; ++s) {
                    const float* v = &c.qkv[(size_t)s * 3 * D + 2 * D + h * dh];
                    float dp = 0.f;
                    for (int d = 0; d < dh; ++d) dp += dO[d] * v[d];
                    dP[s] = dp;
                    dsum += dp * probs[s];
                }
                float* dq_t = &dq[(size_t)t * D + h * dh];
                for (int d = 0; d < dh; ++d) dq_t[d] = 0.f;
                for (int s = 0; s <= t; ++s) {
                    float ds = probs[s] * (dP[s] - dsum);
                    dS[s] = ds;
                    const float* k = &c.qkv[(size_t)s * 3 * D + D + h * dh];
                    for (int d = 0; d < dh; ++d) dq_t[d] += ds * k[d] * scale;
                }
                const float* qref = &c.qkv[(size_t)t * 3 * D + h * dh];
                for (int s = 0; s <= t; ++s) {
                    const float ds = dS[s];
                    float* dk_s = &dk[(size_t)s * D + h * dh];
                    float* dv_s = &dv[(size_t)s * D + h * dh];
                    for (int d = 0; d < dh; ++d) {
                        dk_s[d] += ds * qref[d] * scale;
                        dv_s[d] += probs[s] * dO[d];
                    }
                }
                (void)probs;
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < D; ++i) {
                dqkv[(size_t)t * 3 * D + i] = dq[(size_t)t * D + i];
                dqkv[(size_t)t * 3 * D + D + i] = dk[(size_t)t * D + i];
                dqkv[(size_t)t * 3 * D + 2 * D + i] = dv[(size_t)t * D + i];
            }
        }
        matmul_backward_weight(c.ln1.data(), dqkv.data(), params[ref.wqkv].g.data(), T, D, 3 * D);
        std::vector<float> dln1((size_t)T * D, 0.f);
        matmul_backward_input(dqkv.data(), params[ref.wqkv].w.data(), dln1.data(), T, D, 3 * D);
        std::vector<float> dxin((size_t)T * D, 0.f);
        layernorm_backward(c.xin.data(), dln1.data(), T, D, params[ref.ln1g].w.data(),
                           c.mean1.data(), c.rstd1.data(), dxin.data(), params[ref.ln1g].g.data(),
                           params[ref.ln1b].g.data());
        for (size_t i = 0; i < (size_t)T * D; ++i) dxin[i] += dx1[i];
        dcur.swap(dxin);
    }

    // ---- 词嵌入与位置嵌入 ----
    auto& emb = params[tok_emb];
    auto& pe = params[pos_emb];
    for (int t = 0; t < T; ++t) {
        float* ge = &emb.g[(size_t)tokens[t] * D];
        float* gp = &pe.g[(size_t)(t % cfg.max_seq) * D];
        const float* d = &dcur[(size_t)t * D];
        for (int i = 0; i < D; ++i) {
            ge[i] += d[i];
            gp[i] += d[i];
        }
    }
    return (float)(loss / std::max(1, count));
}

void Model::adam_step(float lr, float weight_decay, float grad_clip) {
    // 全局梯度裁剪
    double norm = 0.0;
    for (const auto& p : params)
        for (float g : p.g) norm += (double)g * g;
    norm = std::sqrt(norm);
    float clip = 1.f;
    if (grad_clip > 0.f && norm > grad_clip) clip = (float)(grad_clip / (norm + 1e-12));
    const float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f;
    ++step;
    float bc1 = 1.f - std::pow(beta1, (float)step);
    float bc2 = 1.f - std::pow(beta2, (float)step);
    for (auto& p : params) {
        bool decay = p.name.find("ln") == std::string::npos && p.name.find(".b") == std::string::npos;
        for (size_t i = 0; i < p.w.size(); ++i) {
            float g = p.g[i] * clip;
            p.m[i] = beta1 * p.m[i] + (1 - beta1) * g;
            p.v[i] = beta2 * p.v[i] + (1 - beta2) * g * g;
            float mh = p.m[i] / bc1;
            float vh = p.v[i] / bc2;
            float upd = mh / (std::sqrt(vh) + eps);
            if (decay) upd += weight_decay * p.w[i];
            p.w[i] -= lr * upd;
        }
    }
}

// ---------------- 存盘 ----------------
namespace {
template <typename T>
bool write_scalar(FILE* f, const T& v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}
template <typename T>
bool read_scalar(FILE* f, T& v) {
    return std::fread(&v, sizeof(T), 1, f) == 1;
}
}  // namespace

bool Model::save(const std::string& path, uint64_t vocab_hash, std::string* err) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "无法写入模型文件: " + path;
        return false;
    }
    const char magic[8] = {'Z', 'Y', 'L', 'M', 'P', '0', '0', '1'};
    std::fwrite(magic, 1, 8, f);
    int32_t version = 1;
    write_scalar(f, version);
    write_scalar(f, (int32_t)cfg.vocab_size);
    write_scalar(f, (int32_t)cfg.d_model);
    write_scalar(f, (int32_t)cfg.n_layers);
    write_scalar(f, (int32_t)cfg.n_heads);
    write_scalar(f, (int32_t)cfg.d_ff);
    write_scalar(f, (int32_t)cfg.max_seq);
    write_scalar(f, cfg.ln_eps);
    write_scalar(f, vocab_hash);
    int64_t st = step;
    write_scalar(f, st);
    int32_t np = (int32_t)params.size();
    write_scalar(f, np);
    for (const auto& p : params) {
        int32_t nl = (int32_t)p.name.size();
        write_scalar(f, nl);
        std::fwrite(p.name.data(), 1, p.name.size(), f);
        write_scalar(f, (int32_t)p.rows);
        write_scalar(f, (int32_t)p.cols);
        std::fwrite(p.w.data(), sizeof(float), p.w.size(), f);
    }
    std::fclose(f);
    return true;
}

bool Model::load(const std::string& path, uint64_t* vocab_hash, std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "模型文件不存在: " + path;
        return false;
    }
    char magic[8];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "ZYLMP001", 8) != 0) {
        std::fclose(f);
        if (err) *err = "不是 zhiyu 模型文件";
        return false;
    }
    int32_t version = 0;
    read_scalar(f, version);
    int32_t V, D, L, H, F, T;
    read_scalar(f, V);
    read_scalar(f, D);
    read_scalar(f, L);
    read_scalar(f, H);
    read_scalar(f, F);
    read_scalar(f, T);
    read_scalar(f, cfg.ln_eps);
    uint64_t vh = 0;
    read_scalar(f, vh);
    int64_t st = 0;
    read_scalar(f, st);
    int32_t np = 0;
    read_scalar(f, np);
    cfg.vocab_size = V;
    cfg.d_model = D;
    cfg.n_layers = L;
    cfg.n_heads = H;
    cfg.d_ff = F;
    cfg.max_seq = T;
    step = st;
    params.clear();
    layer_refs.clear();
    for (int i = 0; i < np; ++i) {
        Param p;
        int32_t nl = 0;
        read_scalar(f, nl);
        p.name.resize((size_t)nl);
        if (std::fread(p.name.data(), 1, nl, f) != (size_t)nl) {
            std::fclose(f);
            if (err) *err = "模型文件损坏(参数名)";
            return false;
        }
        read_scalar(f, p.rows);
        read_scalar(f, p.cols);
        p.alloc();
        if (std::fread(p.w.data(), sizeof(float), p.w.size(), f) != p.w.size()) {
            std::fclose(f);
            if (err) *err = "模型文件损坏(权重)";
            return false;
        }
        params.push_back(std::move(p));
    }
    std::fclose(f);
    // 重建索引
    auto find = [&](const std::string& n) {
        for (int i = 0; i < (int)params.size(); ++i)
            if (params[i].name == n) return i;
        return -1;
    };
    tok_emb = find("tok_emb");
    pos_emb = find("pos_emb");
    lnf_g = find("lnf.g");
    lnf_b = find("lnf.b");
    if (tok_emb < 0 || pos_emb < 0 || lnf_g < 0 || lnf_b < 0) {
        if (err) *err = "模型文件缺少必要参数";
        return false;
    }
    for (int l = 0; l < cfg.n_layers; ++l) {
        LayerRef r;
        r.ln1g = find(fmt("l%d.ln1.g", l));
        r.ln1b = find(fmt("l%d.ln1.b", l));
        r.wqkv = find(fmt("l%d.attn.wqkv", l));
        r.wo = find(fmt("l%d.attn.wo", l));
        r.ln2g = find(fmt("l%d.ln2.g", l));
        r.ln2b = find(fmt("l%d.ln2.b", l));
        r.w1 = find(fmt("l%d.mlp.w1", l));
        r.b1 = find(fmt("l%d.mlp.b1", l));
        r.w2 = find(fmt("l%d.mlp.w2", l));
        r.b2 = find(fmt("l%d.mlp.b2", l));
        if (r.wqkv < 0) {
            if (err) *err = "模型文件层参数缺失";
            return false;
        }
        layer_refs.push_back(r);
    }
    if (vocab_hash) *vocab_hash = vh;
    return true;
}

}  // namespace zy