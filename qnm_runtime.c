/*
 * POKDARTIK NON-COMMERCIAL LICENSE (WITH COPYRIGHT HOLDER COMMERCIAL RIGHTS)
 * Hak Cipta (c) 2026 POKDARTIK. Seluruh hak cipta dilindungi undang-undang.
 * Dikembangkan oleh: Tim Riset Independent Rekayasa AI POKDARTIK
 * Kontak resmi: witiai@pokdartik.or.id
 *
 * 1. IZIN PENGGUNAAN NON-KOMERSIAL
 *    POKDARTIK memberikan izin terbatas, non-eksklusif, dan tidak dapat
 *    dipindahtangkan kepada siapa pun untuk mengakses, menyalin, memodifikasi,
 *    dan menjalankan karya ini (termasuk kode sumber, dokumentasi, dan berkas
 *    terkait) semata-mata untuk tujuan non-komersial, seperti riset pribadi,
 *    pembelajaran, pendidikan, dan pengujian lokal.
 *
 * 2. LARANGAN KOMERSIAL BAGI PIHAK KETIGA
 *    Pihak selain POKDARTIK dilarang menggunakan, menjual, menyewakan,
 *    melisensikan ulang, menyediakan sebagai layanan berbayar, atau
 *    mengomersialkan karya ini maupun karya turunannya—baik sebagian maupun
 *    seluruhnya, berdiri sendiri maupun terintegrasi—tanpa izin tertulis
 *    resmi dari POKDARTIK.
 *
 * 3. HAK EKSKLUSIF KOMERSIALISASI POKDARTIK
 *    Pembatasan pada Pasal 2 tidak berlaku bagi POKDARTIK. Sebagai pemegang
 *    hak cipta, POKDARTIK memiliki hak penuh dan eksklusif untuk menggunakan,
 *    mendistribusikan, melisensikan, atau mengomersialkan karya ini serta
 *    karya turunannya, baik secara mandiri maupun bersama pihak yang ditunjuk
 *    oleh POKDARTIK.
 *
 * 4. KEWAJIBAN ATRIBUSI & TANPA JAMINAN
 *    Setiap salinan atau modifikasi yang diizinkan wajib mempertahankan
 *    pemberitahuan hak cipta ini serta atribusi kepada Tim Riset Independent
 *    Rekayasa AI POKDARTIK. Karya ini diberikan "SEBAGAIMANA ADANYA" (AS IS)
 *    tanpa jaminan apa pun, tersurat maupun tersirat.
 */

/*
 * qnm_runtime.c — Runtime mmap + SIMD untuk tensor QnM (blok 4-bit).
 * =====================================================================
 * SATU BERKAS mandiri: berkas .qnm berisi metadata + tensor, dipetakan
 * dengan mmap, lalu didequant/didot memakai SIMD.
 *
 * Jalur tercepat tidak mendequant bobot ke float: aktivasi dikuantisasi
 * ke Q16 (atau Q8_0), lalu kernel AVX2 menghitung dot integer langsung
 * dari nibble Q4M. Ada fallback skalar untuk CPU tanpa AVX2.
 *
 * KONVENSI KODE (terbukti identik dengan konverter q4m_mandiri.py):
 *   blok 32 elemen = [ skala f16 2 byte ][ data byte ]
 *   code i = nibble/bit ke-i, dibaca LSB-first.
 *   v = (code - 2^(bits-1)) * skala
 *
 * Build:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -shared -fPIC -msse2 -o libqnm.so qnm_runtime.c
 *
 * Pemakaian dari Python ada di qnm_runtime.py.
 * Pemakaian dari C ada di qnm_chat.c (via #include "qnm_runtime.h").
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>

#include "qnm_runtime.h"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* ── deteksi SIMD saat runtime ─────────────────────────────────────────── */
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#endif

cpu_caps g_caps = {0, 0, 0, 0, 0, 0};

static void qnm_detect_cpu(void) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0};
    __cpuid(info, 1);
    g_caps.sse2   = (info[3] >> 26) & 1;
    g_caps.sse41  = (info[2] >> 19) & 1;
    g_caps.avx    = (info[2] >> 28) & 1;
    g_caps.fma    = (info[2] >> 12) & 1;
    if (g_caps.avx) {
        int info7[4] = {0};
        __cpuidex(info7, 7, 0);
        g_caps.avx2    = (info7[1] >> 5) & 1;
        g_caps.avx512f = (info7[1] >> 16) & 1;
    }
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t eax, ebx, ecx, edx;
    __cpuid(1, eax, ebx, ecx, edx);
    g_caps.sse2   = (edx >> 26) & 1;
    g_caps.sse41  = (ecx >> 19) & 1;
    g_caps.avx    = (ecx >> 28) & 1;
    g_caps.fma    = (ecx >> 12) & 1;
    if (g_caps.avx) {
        uint32_t ebx7 = 0, ecx7 = 0;
        __cpuid_count(7, 0, eax, ebx7, ecx7, edx);
        g_caps.avx2    = (ebx7 >> 5) & 1;
        g_caps.avx512f = (ebx7 >> 16) & 1;
    }
#endif
}

static void qnm_ensure_cpu(void) {
    static int sudah = 0;
    if (!sudah) {
        qnm_detect_cpu();
        sudah = 1;
    }
}

int qnm_cpu_caps(char *out, size_t n) {
    qnm_detect_cpu();
    return snprintf(out, n,
        "sse2=%d sse41=%d avx=%d avx2=%d avx512f=%d fma=%d",
        g_caps.sse2, g_caps.sse41, g_caps.avx, g_caps.avx2,
        g_caps.avx512f, g_caps.fma);
}

/* ── konversi FP16 -> FP32 (IEEE half) ─────────────────────────────────── */
float qnm_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;

    if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

uint16_t qnm_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 0x1F) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half  = 1u << (shift - 1);
        uint32_t m = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | m);
    }
    uint32_t half = 1u << 12;
    uint32_t m = (mant + half - 1u + ((mant >> 13) & 1u)) >> 13;
    if (m >= 0x400u) { exp++; m = 0; }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* ── deteksi SSE2 / helper pembulatan ──────────────────────────────────── */
#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#define QNM_X86 1
#else
#define QNM_X86 0
#endif

#if QNM_X86 && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define QNM_HAVE_SSE2_KERNEL 1
#else
#define QNM_HAVE_SSE2_KERNEL 0
#endif

#if QNM_HAVE_SSE2_KERNEL && !defined(__SSE2__)
#include <emmintrin.h>
#endif

static inline long qnm_lroundf(float x) {
#if defined(_MSC_VER)
    return (long)(x + (x >= 0.0f ? 0.5f : -0.5f));
#else
    return (long)(x + (x >= 0.0f ? 0.5f : -0.5f));
#endif
}

/* ── dequant Q4M satu blok: jalur skalar ───────────────────────────────── */
void qnm_deq_q4_block(const uint8_t *p, float *out) {
    float s = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));
    const uint8_t *d = p + 2;
    for (int i = 0; i < 16; i++) {
        out[2 * i]     = ((float)(d[i] & 0x0Fu) - 8.0f) * s;
        out[2 * i + 1] = ((float)(d[i] >> 4)   - 8.0f) * s;
    }
}

/* ── dequant Q4M: jalur SSE2 ─────────────────────────────────────────────
 * Strategi: pisahkan nibble rendah & tinggi, kurangi 8 di level integer,
 * lalu susun ulang dengan _mm_unpacklo_ps/_mm_unpackhi_ps.
 */
#if QNM_HAVE_SSE2_KERNEL
void qnm_deq_q4_sse2(const uint8_t *p, float *out, size_t n_blok) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i m8   = _mm_set1_epi32(8);
    const __m128i f0b  = _mm_set1_epi8(0x0F);
    size_t i = 0;

    for (; i + 8 <= n_blok; i += 8) {
        for (int g = 0; g < 8; g++) {
            const uint8_t *bp = p + (i + g) * 18;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            __m128 scale = _mm_set1_ps(s);

            __m128i v = _mm_loadu_si128((const __m128i *)(bp + 2));
            __m128i lo = _mm_and_si128(v, f0b);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), f0b);

            __m128i lo_l = _mm_unpacklo_epi8(lo, zero);
            __m128i lo_h = _mm_unpackhi_epi8(lo, zero);
            __m128i hi_l = _mm_unpacklo_epi8(hi, zero);
            __m128i hi_h = _mm_unpackhi_epi8(hi, zero);

            __m128i lo_l32  = _mm_sub_epi32(_mm_unpacklo_epi16(lo_l, zero), m8);
            __m128i lo_l32b = _mm_sub_epi32(_mm_unpackhi_epi16(lo_l, zero), m8);
            __m128i lo_h32  = _mm_sub_epi32(_mm_unpacklo_epi16(lo_h, zero), m8);
            __m128i lo_h32b = _mm_sub_epi32(_mm_unpackhi_epi16(lo_h, zero), m8);
            __m128i hi_l32  = _mm_sub_epi32(_mm_unpacklo_epi16(hi_l, zero), m8);
            __m128i hi_l32b = _mm_sub_epi32(_mm_unpackhi_epi16(hi_l, zero), m8);
            __m128i hi_h32  = _mm_sub_epi32(_mm_unpacklo_epi16(hi_h, zero), m8);
            __m128i hi_h32b = _mm_sub_epi32(_mm_unpackhi_epi16(hi_h, zero), m8);

            float *o = out + (i + g) * 32;
            __m128 t, u;

            t = _mm_mul_ps(_mm_cvtepi32_ps(lo_l32), scale);
            u = _mm_mul_ps(_mm_cvtepi32_ps(hi_l32), scale);
            _mm_storeu_ps(o + 0,  _mm_unpacklo_ps(t, u));
            _mm_storeu_ps(o + 4,  _mm_unpackhi_ps(t, u));

            t = _mm_mul_ps(_mm_cvtepi32_ps(lo_l32b), scale);
            u = _mm_mul_ps(_mm_cvtepi32_ps(hi_l32b), scale);
            _mm_storeu_ps(o + 8,  _mm_unpacklo_ps(t, u));
            _mm_storeu_ps(o + 12, _mm_unpackhi_ps(t, u));

            t = _mm_mul_ps(_mm_cvtepi32_ps(lo_h32), scale);
            u = _mm_mul_ps(_mm_cvtepi32_ps(hi_h32), scale);
            _mm_storeu_ps(o + 16, _mm_unpacklo_ps(t, u));
            _mm_storeu_ps(o + 20, _mm_unpackhi_ps(t, u));

            t = _mm_mul_ps(_mm_cvtepi32_ps(lo_h32b), scale);
            u = _mm_mul_ps(_mm_cvtepi32_ps(hi_h32b), scale);
            _mm_storeu_ps(o + 24, _mm_unpacklo_ps(t, u));
            _mm_storeu_ps(o + 28, _mm_unpackhi_ps(t, u));
        }
    }
    for (; i < n_blok; i++) {
        qnm_deq_q4_block(p + i * 18, out + i * 32);
    }
}
#endif

/* ── dequant umum QnM (identik konverter q4m_u4_gemma_3_riset_nearest.py) ─ */
static inline uint32_t qnm_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

void qnm_dequant(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 int bits, int blok, float *out) {
    if (bits == 4 && blok == 32) {
        const uint8_t *p = base + offset_byte;
#if QNM_HAVE_SSE2_KERNEL
        qnm_deq_q4_sse2(p, out, n_blok);
        return;
#else
        for (size_t i = 0; i < n_blok; i++) {
            qnm_deq_q4_block(p + i * 18, out + i * 32);
        }
        return;
#endif
    }

    const uint8_t *p = base + offset_byte;
    float *out_ptr = out;
    uint32_t max_neg = (bits == 1) ? 0u : (1u << (bits - 1));

    if (bits == 2) {
        size_t blkb = 2 + (size_t)(blok / 4);
        for (size_t b = 0; b < n_blok; b++) {
            const uint8_t *bp = p + b * blkb;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            const uint8_t *pk = bp + 2;
            for (int g = 0; g < blok / 4; g++) {
                uint8_t bytev = pk[g];
                uint32_t c[4];
                c[0] = bytev & 0x03u;
                c[1] = (bytev >> 2) & 0x03u;
                c[2] = (bytev >> 4) & 0x03u;
                c[3] = (bytev >> 6) & 0x03u;
                for (int j = 0; j < 4; j++) {
                    out_ptr[b * blok + g * 4 + j] = ((float)c[j] - (float)max_neg) * s;
                }
            }
        }
        return;
    } else if (bits == 8) {
        size_t blkb = 2 + (size_t)blok;
        for (size_t b = 0; b < n_blok; b++) {
            const uint8_t *bp = p + b * blkb;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            const uint8_t *pk = bp + 2;
            for (int i = 0; i < blok; i++) {
                out_ptr[b * blok + i] = ((float)pk[i] - (float)max_neg) * s;
            }
        }
        return;
    } else if (bits == 6 && blok == 32) {
        size_t blkb = 2 + (size_t)(blok / 4) * 3; /* 26 */
        for (size_t b = 0; b < n_blok; b++) {
            const uint8_t *bp = p + b * blkb;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            const uint8_t *pk = bp + 2;
            for (int g = 0; g < 8; g++) {
                const uint8_t *b3 = pk + g * 3;
                uint32_t b0 = b3[0], b1 = b3[1], b2 = b3[2];
                uint32_t c[4];
                c[0] = b0 & 0x3Fu;
                c[1] = (b0 >> 6) | ((b1 & 0x0Fu) << 2);
                c[2] = (b1 >> 4) | ((b2 & 0x03u) << 4);
                c[3] = (b2 >> 2);
                for (int j = 0; j < 4; j++) {
                    out_ptr[b * blok + g * 4 + j] = ((float)(c[j] & 0x3Fu) - (float)max_neg) * s;
                }
            }
        }
        return;
    } else if (bits == 10 && blok == 32) {
        size_t blkb = 2 + (size_t)(blok / 4) * 5; /* 42 */
        for (size_t b = 0; b < n_blok; b++) {
            const uint8_t *bp = p + b * blkb;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            const uint8_t *pk = bp + 2;
            for (int g = 0; g < 8; g++) {
                const uint8_t *b5 = pk + g * 5;
                uint32_t b0 = b5[0], b1 = b5[1], b2 = b5[2], b3 = b5[3], b4 = b5[4];
                uint32_t c[4];
                c[0] = b0 | ((b1 & 0x03u) << 8);
                c[1] = (b1 >> 2) | ((b2 & 0x0Fu) << 6);
                c[2] = (b2 >> 4) | ((b3 & 0x3Fu) << 4);
                c[3] = (b3 >> 6) | (b4 << 2);
                for (int j = 0; j < 4; j++) {
                    out_ptr[b * blok + g * 4 + j] = ((float)(c[j] & 0x3FFu) - (float)max_neg) * s;
                }
            }
        }
        return;
    } else if (bits == 12 && blok == 32) {
        size_t blkb = 2 + (size_t)(blok / 2) * 3; /* 50 */
        for (size_t b = 0; b < n_blok; b++) {
            const uint8_t *bp = p + b * blkb;
            float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
            const uint8_t *pk = bp + 2;
            for (int g = 0; g < 16; g++) {
                const uint8_t *b3 = pk + g * 3;
                uint32_t b0 = b3[0], b1 = b3[1], b2 = b3[2];
                uint32_t c[2];
                c[0] = b0 | ((b1 & 0x0Fu) << 8);
                c[1] = (b1 >> 4) | (b2 << 4);
                for (int j = 0; j < 2; j++) {
                    out_ptr[b * blok + g * 2 + j] = ((float)(c[j] & 0xFFFu) - (float)max_neg) * s;
                }
            }
        }
        return;
    }

    /* Fallback: LSB-first (untuk kasus lain) */
    size_t blkb_fb = 2 + (size_t)(blok * bits + 7) / 8;
    uint32_t mask_fb = (bits >= 32) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
    for (size_t b = 0; b < n_blok; b++) {
        const uint8_t *bp = p + b * blkb_fb;
        float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
        const uint8_t *q = bp + 2;
        uint64_t acc = 0;
        int nbit = 0;
        for (int i = 0; i < blok; i++) {
            while (nbit < bits) {
                acc |= (uint64_t)(*q++) << nbit;
                nbit += 8;
            }
            uint32_t code = (uint32_t)(acc & mask_fb);
            acc >>= bits;
            nbit -= bits;
            float v = (bits == 1) ? (code ? s : -s)
                                  : ((float)code - (float)max_neg) * s;
            out_ptr[b * blok + i] = v;
        }
    }
}

/* ════════════════════════════════════════════════════════════════════════
 *  Q4M x Q8_0: kernel integer (konvensi internal)
 * ════════════════════════════════════════════════════════════════════════
 * Bobot Q4M tidak didequant ke float. Aktivasi x dikuantisasi sekali per
 * matvec menjadi int8 + skala per 32 elemen; lalu kernel integer SIMD
 * menghitung sum((code-8)*q) dan mengalikannya dengan skala bobot/aktivasi.
 */

void qnm_quantize_q8_0(const float *x, int8_t *q8, float *skala, size_t n) {
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xp[i]);
            if (a > mx) mx = a;
        }
        float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        skala[b] = mx > 0.0f ? mx / 127.0f : 0.0f;
        int8_t *qp = q8 + b * 32;
        for (int i = 0; i < 32; i++) {
            long v = qnm_lroundf(xp[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qp[i] = (int8_t)v;
        }
    }
}

static float qnm_vec_dot_q4m_q8_scalar(const uint8_t *q4m,
                                       const int8_t *q8,
                                       const float *skala, size_t nb) {
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        float sw = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));
        const int8_t *q = q8 + b * 32;
        int sum = 0;
        for (int j = 0; j < 16; j++) {
            sum += ((int)(p[2 + j] & 0x0Fu) - 8) * (int)q[2 * j];
            sum += ((int)(p[2 + j] >> 4)   - 8) * (int)q[2 * j + 1];
        }
        acc += sw * skala[b] * (float)sum;
    }
    return acc;
}

static float qnm_vec_dot_q4m_q16_scalar(const uint8_t *q4m,
                                        const int16_t *q16,
                                        const float *skala, size_t nb) {
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        float sw = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));
        const int16_t *q = q16 + b * 32;
        int64_t sum = 0;
        for (int j = 0; j < 16; j++) {
            sum += (int64_t)((int)(p[2 + j] & 0x0Fu) - 8) * q[2 * j];
            sum += (int64_t)((int)(p[2 + j] >> 4)   - 8) * q[2 * j + 1];
        }
        acc += sw * skala[b] * (float)sum;
    }
    return acc;
}

#if QNM_HAVE_SSE2_KERNEL
static float qnm_vec_dot_q4m_q16_sse2(const uint8_t *q4m,
                                      const int16_t *q16,
                                      const float *skala, size_t nb) {
    float acc = 0.0f;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i eight16 = _mm_set1_epi16(8);
    const __m128i zero = _mm_setzero_si128();

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        float sw = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));

        __m128i v  = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        /* elemen 0..31 berurutan: (lo0,hi0,...,lo15,hi15) */
        __m128i w0_8 = _mm_unpacklo_epi8(lo, hi);
        __m128i w1_8 = _mm_unpackhi_epi8(lo, hi);

        __m128i w0a = _mm_sub_epi16(_mm_unpacklo_epi8(w0_8, zero), eight16);
        __m128i w0b = _mm_sub_epi16(_mm_unpackhi_epi8(w0_8, zero), eight16);
        __m128i w1a = _mm_sub_epi16(_mm_unpacklo_epi8(w1_8, zero), eight16);
        __m128i w1b = _mm_sub_epi16(_mm_unpackhi_epi8(w1_8, zero), eight16);

        const int16_t *qp = q16 + b * 32;
        __m128i q0a = _mm_loadu_si128((const __m128i *)(qp + 0));
        __m128i q0b = _mm_loadu_si128((const __m128i *)(qp + 8));
        __m128i q1a = _mm_loadu_si128((const __m128i *)(qp + 16));
        __m128i q1b = _mm_loadu_si128((const __m128i *)(qp + 24));

        __m128i p0 = _mm_madd_epi16(w0a, q0a);
        __m128i p1 = _mm_madd_epi16(w0b, q0b);
        __m128i p2 = _mm_madd_epi16(w1a, q1a);
        __m128i p3 = _mm_madd_epi16(w1b, q1b);
        __m128i sum32 = _mm_add_epi32(_mm_add_epi32(p0, p1), _mm_add_epi32(p2, p3));

        __m128i hi64 = _mm_unpackhi_epi64(sum32, sum32);
        __m128i sum64 = _mm_add_epi32(sum32, hi64);
        __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
        __m128i sum = _mm_add_epi32(sum64, hi32);
        int isum = _mm_cvtsi128_si32(sum);
        acc += sw * skala[b] * (float)isum;
    }
    return acc;
}

static float qnm_vec_dot_q4m_q8_sse2(const uint8_t *q4m,
                                     const int8_t *q8,
                                     const float *skala, size_t nb) {
    float acc = 0.0f;
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i eight16 = _mm_set1_epi16(8);
    const __m128i zero = _mm_setzero_si128();

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        float sw = qnm_f16_to_f32((uint16_t)(p[0] | ((uint16_t)p[1] << 8)));

        __m128i v  = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        __m128i w0_8 = _mm_unpacklo_epi8(lo, hi);
        __m128i w1_8 = _mm_unpackhi_epi8(lo, hi);

        __m128i w0a = _mm_sub_epi16(_mm_unpacklo_epi8(w0_8, zero), eight16);
        __m128i w0b = _mm_sub_epi16(_mm_unpackhi_epi8(w0_8, zero), eight16);
        __m128i w1a = _mm_sub_epi16(_mm_unpacklo_epi8(w1_8, zero), eight16);
        __m128i w1b = _mm_sub_epi16(_mm_unpackhi_epi8(w1_8, zero), eight16);

        const int8_t *qp = q8 + b * 32;
        __m128i qv0 = _mm_loadu_si128((const __m128i *)(qp + 0));
        __m128i qv1 = _mm_loadu_si128((const __m128i *)(qp + 16));

        /* sign-extend int8 -> int16 */
        __m128i q0a = _mm_srai_epi16(_mm_unpacklo_epi8(zero, qv0), 8);
        __m128i q0b = _mm_srai_epi16(_mm_unpackhi_epi8(zero, qv0), 8);
        __m128i q1a = _mm_srai_epi16(_mm_unpacklo_epi8(zero, qv1), 8);
        __m128i q1b = _mm_srai_epi16(_mm_unpackhi_epi8(zero, qv1), 8);

        __m128i p0 = _mm_madd_epi16(w0a, q0a);
        __m128i p1 = _mm_madd_epi16(w0b, q0b);
        __m128i p2 = _mm_madd_epi16(w1a, q1a);
        __m128i p3 = _mm_madd_epi16(w1b, q1b);
        __m128i sum32 = _mm_add_epi32(_mm_add_epi32(p0, p1), _mm_add_epi32(p2, p3));

        __m128i hi64 = _mm_unpackhi_epi64(sum32, sum32);
        __m128i sum64 = _mm_add_epi32(sum32, hi64);
        __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
        __m128i sum = _mm_add_epi32(sum64, hi32);
        int isum = _mm_cvtsi128_si32(sum);
        acc += sw * skala[b] * (float)isum;
    }
    return acc;
}
#endif /* QNM_HAVE_SSE2_KERNEL */

#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#define QNM_AVX2_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define QNM_AVX2_TARGET
#endif

/* Kompilasi kernel AVX2: GCC/Clang memakai target attribute; MSVC butuh /arch:AVX2. */
#if ((defined(__x86_64__) || defined(__i386__)) && (defined(__AVX2__) || !defined(_MSC_VER))) || \
    ((defined(_M_X64) || defined(_M_IX86)) && defined(_MSC_VER) && defined(__AVX2__))
#define QNM_HAVE_AVX2_KERNEL 1
#else
#define QNM_HAVE_AVX2_KERNEL 0
#endif

#if QNM_HAVE_AVX2_KERNEL
QNM_AVX2_TARGET
static inline float qnm_cvtsh_ss(uint16_t h) {
#if defined(_MSC_VER)
    __m128i hi = _mm_cvtsi32_si128((int)h);
    __m128  f  = _mm_cvtph_ps(hi);
    return _mm_cvtss_f32(f);
#else
    return _cvtsh_ss(h);
#endif
}

QNM_AVX2_TARGET
static float qnm_vec_dot_q4m_q8_avx2(const uint8_t *q4m,
                                     const int8_t *q8,
                                     const float *skala, size_t nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off  = _mm_set1_epi8(8);

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        if ((b & 3) == 0)
            _mm_prefetch((const char *)(p + 4 * 18), _MM_HINT_T0);

        uint16_t h = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
        float sw = qnm_cvtsh_ss(h);

        __m128i v  = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        /* Q4M menyimpan pasangan elemen (2i, 2i+1) dalam satu byte.
         * Interleave nibble -> urutan natural 0..31 seperti Q8. */
        __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), off);
        __m128i w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), off);
        __m256i wv = _mm256_set_m128i(w1, w0);
        __m256i qv = _mm256_loadu_si256((const __m256i *)(q8 + b * 32));

        /* signed x signed -> abs(weight) x sign-adjusted q */
        __m256i aw = _mm256_sign_epi8(wv, wv);
        __m256i sq = _mm256_sign_epi8(qv, wv);
        __m256i p16 = _mm256_maddubs_epi16(aw, sq);
        __m256i p32 = _mm256_madd_epi16(ones, p16);
        __m256 f = _mm256_cvtepi32_ps(p32);
        acc = _mm256_fmadd_ps(f, _mm256_set1_ps(sw * skala[b]), acc);
    }

    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                          _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* Satu blok Q4M (32 bobot) x Q16 -> 8 partial sum int32. */
QNM_AVX2_TARGET
static inline __m256i qnm_q4m_q16_blk(const uint8_t *p, const int16_t *xp) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off  = _mm_set1_epi8(8);

    __m128i v  = _mm_loadu_si128((const __m128i *)(p + 2));
    __m128i lo = _mm_and_si128(v, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), off);
    __m128i w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), off);

    __m256i wv0 = _mm256_cvtepi8_epi16(w0);
    __m256i wv1 = _mm256_cvtepi8_epi16(w1);
    __m256i xv0 = _mm256_loadu_si256((const __m256i *)(xp +  0));
    __m256i xv1 = _mm256_loadu_si256((const __m256i *)(xp + 16));

    return _mm256_add_epi32(_mm256_madd_epi16(wv0, xv0),
                            _mm256_madd_epi16(wv1, xv1));
}

QNM_AVX2_TARGET
static float qnm_vec_dot_q4m_q16_avx2(const uint8_t *q4m,
                                       const int16_t *q16,
                                       const float *skala, size_t nb) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    size_t b = 0;

    /* Empat blok per iterasi: satu konversi f16 packed + empat rantai FMA
     * independen, supaya tidak ada dependency stall per blok. */
    for (; b + 3 < nb; b += 4) {
        const uint8_t *p0 = q4m + b * 18;
        const uint8_t *p1 = p0 + 18;
        const uint8_t *p2 = p0 + 36;
        const uint8_t *p3 = p0 + 54;

        if ((b & 15) == 0)
            _mm_prefetch((const char *)(p0 + 16 * 18), _MM_HINT_T0);

        uint16_t s0 = (uint16_t)(p0[0] | ((uint16_t)p0[1] << 8));
        uint16_t s1 = (uint16_t)(p1[0] | ((uint16_t)p1[1] << 8));
        uint16_t s2 = (uint16_t)(p2[0] | ((uint16_t)p2[1] << 8));
        uint16_t s3 = (uint16_t)(p3[0] | ((uint16_t)p3[1] << 8));
        __m128i hs = _mm_set_epi16(0, 0, 0, 0,
                                   (short)s3, (short)s2, (short)s1, (short)s0);
        __m128 sc = _mm_mul_ps(_mm256_castps256_ps128(_mm256_cvtph_ps(hs)),
                               _mm_loadu_ps(skala + b));
        float scv[4];
        _mm_storeu_ps(scv, sc);

        __m256i d0 = qnm_q4m_q16_blk(p0, q16 + (b + 0) * 32);
        __m256i d1 = qnm_q4m_q16_blk(p1, q16 + (b + 1) * 32);
        __m256i d2 = qnm_q4m_q16_blk(p2, q16 + (b + 2) * 32);
        __m256i d3 = qnm_q4m_q16_blk(p3, q16 + (b + 3) * 32);

        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(scv[0]), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(scv[1]), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(scv[2]), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(scv[3]), a3);
    }

    for (; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        uint16_t h = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
        float sw = qnm_cvtsh_ss(h) * skala[b];
        __m256i d = qnm_q4m_q16_blk(p, q16 + b * 32);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(sw), a0);
    }

    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),
                               _mm256_add_ps(a2, a3));
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                          _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

QNM_AVX2_TARGET
static float qnm_vec_dot_q4m_f32_avx2(const uint8_t *q4m,
                                      const float *x, size_t nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i off  = _mm_set1_epi8(8);

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p = q4m + b * 18;
        if ((b & 3) == 0)
            _mm_prefetch((const char *)(p + 4 * 18), _MM_HINT_T0);

        uint16_t h = (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
        __m256 scale = _mm256_set1_ps(qnm_cvtsh_ss(h));

        __m128i v  = _mm_loadu_si128((const __m128i *)(p + 2));
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), off);
        __m128i w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), off);

        __m256i i0 = _mm256_cvtepi8_epi32(w0);
        __m256i i1 = _mm256_cvtepi8_epi32(_mm_srli_si128(w0, 8));
        __m256i i2 = _mm256_cvtepi8_epi32(w1);
        __m256i i3 = _mm256_cvtepi8_epi32(_mm_srli_si128(w1, 8));

        const float *xp = x + b * 32;
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(i0), scale);
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(i1), scale);
        __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(i2), scale);
        __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(i3), scale);

        acc = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp +  0), acc);
        acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp +  8), acc);
        acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp + 16), acc);
        acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp + 24), acc);
    }

    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                          _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
#endif /* QNM_HAVE_AVX2_KERNEL */

float qnm_vec_dot_q4m_q8(const uint8_t *q4m, const int8_t *q8,
                         const float *skala, size_t n_blok) {
    qnm_ensure_cpu();
#if QNM_HAVE_AVX2_KERNEL
    if (g_caps.avx2)
        return qnm_vec_dot_q4m_q8_avx2(q4m, q8, skala, n_blok);
#endif
#if QNM_HAVE_SSE2_KERNEL
    return qnm_vec_dot_q4m_q8_sse2(q4m, q8, skala, n_blok);
#endif
    return qnm_vec_dot_q4m_q8_scalar(q4m, q8, skala, n_blok);
}

void qnm_quantize_q16(const float *x, int16_t *q16, float *skala, size_t n) {
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *xp = x + b * 32;
        float mx = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xp[i]);
            if (a > mx) mx = a;
        }
        float id = mx > 0.0f ? 32767.0f / mx : 0.0f;
        skala[b] = mx > 0.0f ? mx / 32767.0f : 0.0f;
        int16_t *qp = q16 + b * 32;
        for (int i = 0; i < 32; i++) {
            long v = qnm_lroundf(xp[i] * id);
            if (v > 32767) v = 32767;
            if (v < -32767) v = -32767;
            qp[i] = (int16_t)v;
        }
    }
}

float qnm_vec_dot_q4m_q16(const uint8_t *q4m, const int16_t *q16,
                          const float *skala, size_t n_blok) {
    qnm_ensure_cpu();
#if QNM_HAVE_AVX2_KERNEL
    if (g_caps.avx2)
        return qnm_vec_dot_q4m_q16_avx2(q4m, q16, skala, n_blok);
#endif
#if QNM_HAVE_SSE2_KERNEL
    return qnm_vec_dot_q4m_q16_sse2(q4m, q16, skala, n_blok);
#endif
    return qnm_vec_dot_q4m_q16_scalar(q4m, q16, skala, n_blok);
}

float qnm_vec_dot_q4m_f32(const uint8_t *q4m, const float *x, size_t n_blok) {
    qnm_ensure_cpu();
#if QNM_HAVE_AVX2_KERNEL
    if (g_caps.avx2)
        return qnm_vec_dot_q4m_f32_avx2(q4m, x, n_blok);
#endif
    float acc = 0.0f;
    for (size_t b = 0; b < n_blok; b++) {
        float tmp[32];
        qnm_deq_q4_block(q4m + b * 18, tmp);
        for (int i = 0; i < 32; i++) acc += tmp[i] * x[b * 32 + i];
    }
    return acc;
}

/* ── statistik ringkas tanpa menyalin seluruh tensor ───────────────────── */
void qnm_stat_q4(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 float *out_min, float *out_max, double *out_sum) {
    const uint8_t *p = base + offset_byte;
    float mn = 1e30f, mx = -1e30f;
    double sum = 0.0;
    for (size_t i = 0; i < n_blok; i++) {
        const uint8_t *b = p + i * 18;
        float s = qnm_f16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
        for (int j = 0; j < 16; j++) {
            float lo = ((float)(b[2 + j] & 0x0Fu) - 8.0f) * s;
            float hi = ((float)(b[2 + j] >> 4)   - 8.0f) * s;
            if (lo < mn) mn = lo;
            if (lo > mx) mx = lo;
            if (hi < mn) mn = hi;
            if (hi > mx) mx = hi;
            sum += (double)lo + (double)hi;
        }
    }
    *out_min = mn;
    *out_max = mx;
    *out_sum = sum;
}

/* ── API mmap ──────────────────────────────────────────────────────────── */
#ifdef _WIN32
/* Windows: CreateFileMapping + MapViewOfFile. File masih dipetakan, tidak
 * disalin ke RAM (kecuali QNM_CHAT_HUGEPAGE=1, yang disalin ke VirtualAlloc). */
qnm_mmap_t qnm_mmap_buka(const char *path) {
    qnm_mmap_t m;
    memset(&m, 0, sizeof(m));
    m.fd = -1;
    qnm_detect_cpu();

    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                               OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return m;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart <= 0 ||
        (uint64_t)sz.QuadPart > (uint64_t)SIZE_MAX) {
        CloseHandle(hFile);
        return m;
    }

    HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) { CloseHandle(hFile); return m; }

    void *view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) { CloseHandle(hMap); CloseHandle(hFile); return m; }

    m.file = (void *)hFile;
    m.mapping = (void *)hMap;
    m.map = view;
    m.size = (size_t)sz.QuadPart;
    m.ok = 1;

    if (getenv("QNM_CHAT_HUGEPAGE")) {
        void *anon = VirtualAlloc(NULL, m.size, MEM_COMMIT, PAGE_READWRITE);
        if (anon) {
            memcpy(anon, view, m.size);
            UnmapViewOfFile(view);
            CloseHandle(hMap);
            CloseHandle(hFile);
            m.map = anon;
            m.file = NULL;
            m.mapping = NULL;
            m.anon = 1;
        }
    }
    return m;
}

void qnm_mmap_tutup(qnm_mmap_t *m) {
    if (!m || !m->ok) return;
    if (m->anon) {
        VirtualFree(m->map, 0, MEM_RELEASE);
    } else {
        UnmapViewOfFile(m->map);
        if (m->mapping) CloseHandle((HANDLE)m->mapping);
        if (m->file) CloseHandle((HANDLE)m->file);
    }
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}
#else
qnm_mmap_t qnm_mmap_buka(const char *path) {
    qnm_mmap_t m = { -1, NULL, 0, 0 };
    qnm_detect_cpu();
    m.fd = open(path, O_RDONLY);
    if (m.fd < 0) return m;
    struct stat st;
    if (fstat(m.fd, &st) != 0) { close(m.fd); m.fd = -1; return m; }
    m.size = (size_t)st.st_size;

#ifdef __linux__
    /* Pola sequential: beri tahu kernel bahwa berkas dibaca berurutan dan
     * panaskan page table sekali di awal (MAP_POPULATE) agar forward pass
     * tidak sibuk menangani minor fault. QNM_CHAT_NO_POPULATE=1 mematikan
     * prefault untuk model yang lebih besar dari RAM. */
    posix_fadvise(m.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    int flags = MAP_PRIVATE;
#if defined(MAP_POPULATE)
    if (!getenv("QNM_CHAT_NO_POPULATE")) flags |= MAP_POPULATE;
#endif
    m.map = mmap(NULL, m.size, PROT_READ, flags, m.fd, 0);
    if (m.map == MAP_FAILED) { close(m.fd); m.fd = -1; m.map = NULL; return m; }
    m.ok = 1;

    /* Opsional: salin ke memori anonim ber-hugepage untuk mengurangi TLB
     * miss pada model besar. Butuh RAM sebesar berkas. */
    if (getenv("QNM_CHAT_HUGEPAGE")) {
        void *anon = mmap(NULL, m.size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (anon != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            madvise(anon, m.size, MADV_HUGEPAGE);
#endif
            memcpy(anon, m.map, m.size);
            munmap(m.map, m.size);
            m.map = anon;
        }
    }
#ifdef MADV_WILLNEED
    /* no-op bila MAP_POPULATE sudah berhasil; membantu saat prefault mati */
    madvise(m.map, m.size, MADV_WILLNEED);
#endif
#ifdef MADV_HUGEPAGE
    /* Kurangi TLB miss pada model besar; diabaikan kernel bila tidak didukung. */
    madvise(m.map, m.size, MADV_HUGEPAGE);
#endif
    return m;
}

void qnm_mmap_tutup(qnm_mmap_t *m) {
    if (!m || !m->ok) return;
    munmap(m->map, m->size);
    close(m->fd);
    m->ok = 0;
    m->map = NULL;
}
#endif

const uint8_t *qnm_mmap_data(const qnm_mmap_t *m) {
    return (const uint8_t *)m->map;
}

/* ════════════════════════════════════════════════════════════════════════
 *  ALGEBRA: matriks + aktivasi (dipakai forward pass chat)
 * ════════════════════════════════════════════════════════════════════════ */

/* y = a·x  (dot produk) — SSE2 4-float per iterasi */
float qnm_vec_dot(const float *a, const float *x, size_t n) {
#if defined(__SSE2__)
    __m128 acc = _mm_setzero_ps();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 va = _mm_loadu_ps(a + i);
        __m128 vx = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(va, vx));
    }
    __m128 h = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 0x55));
    float out = _mm_cvtss_f32(h);
    for (; i < n; i++) out += a[i] * x[i];
    return out;
#else
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) s += a[i] * x[i];
    return s;
#endif
}

/* y += scale * x  (akumulasi vektor) */
void qnm_vec_axpy(const float *x, float scale, float *y, size_t n) {
#if defined(__SSE2__)
    __m128 vs = _mm_set1_ps(scale);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 vx = _mm_loadu_ps(x + i);
        __m128 vy = _mm_loadu_ps(y + i);
        _mm_storeu_ps(y + i, _mm_add_ps(vy, _mm_mul_ps(vs, vx)));
    }
    for (; i < n; i++) y[i] += scale * x[i];
#else
    for (size_t i = 0; i < n; i++) y[i] += scale * x[i];
#endif
}

/* y = x·s + b  (skala + bias) */
void qnm_vec_scale_add(const float *x, float s, const float *b, float *y, size_t n) {
    if (b) {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * s + b[i];
    } else {
        for (size_t i = 0; i < n; i++) y[i] = x[i] * s;
    }
}

/* GELU tanh: 0.5x(1 + tanh(√(2/π)(x + 0.044715x³))) */
static float qnm_gelu_exact(float x) {
    const float k = 0.7978845608028654f;   /* sqrt(2/pi) */
    float x3 = x * x * x;
    float inner = k * (x + 0.044715f * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

/* Tabel + interpolasi linear: menghindari tanhf per elemen FF (ratusan
 * ribu per token), tetap akurat ~1e-6 pada rentang [-10, 10]. */
#define GELU_N 8192
#define GELU_X0 (-10.0f)
#define GELU_X1 ( 10.0f)
static float g_gelu_tab[GELU_N + 1];
static int   g_gelu_ready = 0;

void qnm_gelu_init(void) {
    if (g_gelu_ready) return;
    for (int i = 0; i <= GELU_N; i++) {
        float x = GELU_X0 + (GELU_X1 - GELU_X0) * (float)i / (float)GELU_N;
        g_gelu_tab[i] = qnm_gelu_exact(x);
    }
    g_gelu_ready = 1;
}

float qnm_gelu_tanh(float x) {
    if (!g_gelu_ready) return qnm_gelu_exact(x);
    if (x <= GELU_X0) return 0.0f;
    if (x >= GELU_X1) return x;
    float t = (x - GELU_X0) * ((float)GELU_N / (GELU_X1 - GELU_X0));
    int i = (int)t;
    float f = t - (float)i;
    return g_gelu_tab[i] + f * (g_gelu_tab[i + 1] - g_gelu_tab[i]);
}

void qnm_gelu_tanh_vec(const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] = qnm_gelu_tanh(x[i]);
}

/* argmax */
size_t qnm_argmax(const float *x, size_t n) {
    size_t best = 0;
    float bv = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

/* softmax (dengan pengurangan max untuk stabilitas) */
void qnm_softmax(float *x, size_t n) {
    if (n == 0) return;
    float mx = x[0];
    for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)exp((double)(x[i] - mx));
        sum += x[i];
    }
    if (sum > 0.0) {
        float inv = (float)(1.0 / sum);
        for (size_t i = 0; i < n; i++) x[i] *= inv;
    }
}

/* RMSNorm: y = x / sqrt(mean(x²) + eps) */
void qnm_rmsnorm(const float *x, float *y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * inv;
}