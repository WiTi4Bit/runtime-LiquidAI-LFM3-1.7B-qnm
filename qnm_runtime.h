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
 * qnm_runtime.h — Antarmuka runtime mmap + SIMD untuk tensor QnM.
 * =====================================================================
 * Build (Windows 10 MinGW/GCC):
 *   gcc -O3 -std=c11 -msse2 -o qnm_chat.exe qnm_chat.c qnm_runtime.c -lm
 *
 * Build (Linux/GCC):
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -shared -fPIC -msse2 -o libqnm.so qnm_runtime.c
 *
 * Konvensi kode (identik dengan konverter quant.py):
 *   blok 32 elemen = [ skala f16 2 byte ][ data byte ]
 *   code i = nibble/bit ke-i (LSB-first); v = (code - 2^(bits-1)) * skala
 */

#ifndef QNM_RUNTIME_H
#define QNM_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int sse2, sse41, avx, avx2, avx512f, fma;
} cpu_caps;

extern cpu_caps g_caps;

/* Deteksi kemampuan CPU; menulis ringkasan ke `out`. */
int qnm_cpu_caps(char *out, size_t n);

/* Konversi half <-> float. */
float qnm_f16_to_f32(uint16_t h);
uint16_t qnm_f32_to_f16(float f);

/* Dequant Q4M satu blok (32 elemen). */
void qnm_deq_q4_block(const uint8_t *p, float *out);

/* Dequant umum: n_blok kemasan -> out (n_blok * blok float).
 * bits 2/4/6/8/10/12, blok 32 (atau 8). */
void qnm_dequant(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 int bits, int blok, float *out);

/* Kuantisasi aktivasi ke Q8_0 (32 elemen per blok, skala float terpisah).
 * `n` harus kelipatan 32. Hasil q8 berurutan natural (x[0]..x[n-1]). */
void qnm_quantize_q8_0(const float *x, int8_t *q8, float *skala, size_t n);

/* Dot Q4M x Q8_0 tanpa dequant float perantara. */
float qnm_vec_dot_q4m_q8(const uint8_t *q4m, const int8_t *q8,
                         const float *skala, size_t n_blok);

/* Alternatif Q16: error aktivasi jauh lebih kecil dari Q8, tetap integer. */
void qnm_quantize_q16(const float *x, int16_t *q16, float *skala, size_t n);
float qnm_vec_dot_q4m_q16(const uint8_t *q4m, const int16_t *q16,
                          const float *skala, size_t n_blok);

/* Dot Q4M x FP32 fused (jalur presisi; tanpa buffer dequant perantara). */
float qnm_vec_dot_q4m_f32(const uint8_t *q4m, const float *x, size_t n_blok);

/* Statistik tanpa menyalin seluruh tensor. */
void qnm_stat_q4(const uint8_t *base, size_t offset_byte, size_t n_blok,
                 float *out_min, float *out_max, double *out_sum);

/* ── API mmap ──────────────────────────────────────────────────────────── */
typedef struct {
    int      fd;
    void    *map;
    size_t   size;
    int      ok;
#ifdef _WIN32
    void    *file;     /* HANDLE dari CreateFileA */
    void    *mapping;  /* HANDLE dari CreateFileMappingA */
    int      anon;     /* 1 = map berasal dari VirtualAlloc, bukan view */
#endif
} qnm_mmap_t;

qnm_mmap_t qnm_mmap_buka(const char *path);
void       qnm_mmap_tutup(qnm_mmap_t *m);
const uint8_t *qnm_mmap_data(const qnm_mmap_t *m);

/* ── ALGEBRA (forward pass) ────────────────────────────────────────────── */
float qnm_vec_dot(const float *a, const float *x, size_t n);
void  qnm_vec_axpy(const float *x, float scale, float *y, size_t n);
void  qnm_vec_scale_add(const float *x, float s, const float *b, float *y, size_t n);
float qnm_gelu_tanh(float x);
void  qnm_gelu_tanh_vec(const float *x, float *y, size_t n);
void  qnm_gelu_init(void);
size_t qnm_argmax(const float *x, size_t n);
void  qnm_softmax(float *x, size_t n);
void  qnm_rmsnorm(const float *x, float *y, size_t n, float eps);

/* Dequant Q4M SSE2 (dipakai uji internal). */
#if defined(__SSE2__)
void qnm_deq_q4_sse2(const uint8_t *p, float *out, size_t n_blok);
#endif

#ifdef __cplusplus
}
#endif

#endif /* QNM_RUNTIME_H */