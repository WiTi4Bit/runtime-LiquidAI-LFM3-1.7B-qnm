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
 * qnm_chat.c — Chat murni C (CPU-only) KHUSUS untuk LiquidAI/LFM3-1.7B
 * hasil konverter quant4acaknvidia.py terbaru (format QNM1, index versi 2).
 * =====================================================================
 * Berkas .qnm berisi:
 *   [ magic "QNM1" ][ metadata_len ][ metadata TLV ]
 *   [ index_len ][ index JSON ][ payload tensor ]
 *
 * Metadata TLV menanam config.json + tokenizer.json (BPE tokenizers) +
 * tokenizer_config.json + generation_config.json + chat_template.jinja
 * sehingga satu berkas sudah cukup untuk chat. Index wajib mencantumkan
 * model_id "LiquidAI/LFM3-1.7B"; berkas .qnm model lain ditolak.
 * Payload tensor hanya tiga mode dari konverter terbaru:
 *   - q4m  : INT4 blok 32 (skala f16 + 16 byte nibble)
 *   - qnm  : INT8 blok 32 (skala f16 + 32 byte U8) — norm/gate attn/kernel conv
 *   - raw  : fallback tensor mungil/non-float (checkpoint LFM3: tidak ada)
 *
 * Arsitektur yang dijalankan (Lfm3ForCausalLM, lfm3):
 *   - 24 layer: 13 conv depthwise double-gated + 6 full_attention +
 *     5 sliding_attention (jendela 256); dalam urutan resmi
 *     conv,conv,full,conv,sliding berulang. Embedding tied
 *     (lm_head = embed_tokens); norm terakhir = embedding_norm.
 *   - Sandwich norm di SETIAP layer: sesudah operator (attn/conv) dan
 *     sesudah FFN diterapkan post_*_norm sebelum residual ditambah.
 *   - MLP dense SGLU di semua layer (w1/w2/w3, intermediate 7680).
 *   - Attention GQA (16 head / 4 KV, head_dim 128): q/k RMSNorm per-head,
 *     gerbang sigmoid per-head dari gate_proj, skala 1/sqrt(head_dim).
 *     RoPE per tipe: full_attention parsial 0.5 theta 1e6 (32 pasang
 *     pertama berotasi, sisanya identitas); sliding_attention penuh
 *     theta 1e4 dengan jendela geser 256 token.
 *   - Tokenizer BPE ByteLevel dari tokenizer.json; template ChatML LFM
 *     (<|im_start|>role ... <|im_end|>, prompt generasi "</think>"-awal
 *     berupa "<think>").
 *
 * Fitur:
 *   - mmap berkas .qnm (tanpa menyalin bobot ke RAM)
 *   - parser container QNM1, metadata TLV, dan index JSON
 *   - KV-cache persisten antar giliran + conv-state depthwise persisten,
 *     pemangkasan giliran lama saat penuh (replay dari nol)
 *   - sampling temperature / top-k / top-p / repetition penalty
 *   - mode chat interaktif dan one-shot
 *   - kernel Q4M x Q16/Q8 integer AVX2/FMA (fallback skalar)
 *
 * Lingkungan:
 *   QNM_CHAT_EXACT=1        paksa dot Q4M x FP32 (paling presisi, lebih lambat)
 *   QNM_CHAT_NO_POPULATE=1  matikan prefault mmap (untuk model > RAM)
 *
 * Build:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
 *       -o qnm_chat qnm_chat.c qnm_runtime.c -lm
 *
 * Contoh:
 *   ./qnm_chat /data/LFM3-1.7B-qnm/model.qnm -p "Halo, siapa kamu?"
 *
 * Catatan: aplikasi ini mandiri, tanpa dependensi runtime pihak ketiga.
 * Semua forward dan tokenizer diimplementasikan di berkas ini + qnm_runtime.c.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <setjmp.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <ctype.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>
#include <pthread.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#include <io.h>
#include <malloc.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>

#include "qnm_runtime.h"

#ifdef _WIN32
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef PATH_MAX
#define PATH_MAX MAX_PATH
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#define witi_aligned_free(p) _aligned_free(p)
#define posix_memalign(pptr, align, sz)     ((*(pptr) = _aligned_malloc((sz), (align))) ? 0 : ENOMEM)
#define qnm_getpid() ((unsigned int)GetCurrentProcessId())

static ptrdiff_t witi_getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n || !stream) return -1;
    if (!*lineptr || *n == 0) {
        *n = 256;
        *lineptr = (char *)malloc(*n);
        if (!*lineptr) return -1;
    }
    size_t pos = 0;
    for (;;) {
        int c = fgetc(stream);
        if (c == EOF) {
            if (pos == 0) return -1;
            break;
        }
        if (pos + 2 > *n) {
            size_t nc = (*n) * 2;
            char *np = (char *)realloc(*lineptr, nc);
            if (!np) return -1;
            *lineptr = np;
            *n = nc;
        }
        (*lineptr)[pos++] = (char)c;
        if (c == '\n') break;
    }
    (*lineptr)[pos] = '\0';
    return (ptrdiff_t)pos;
}
#else
#define witi_aligned_free(p) free(p)
#define qnm_getpid() ((unsigned int)getpid())
#endif

#ifndef QNM_ENGINE_H
#define QNM_ENGINE_H
#ifdef _WIN32
#define QNM_CALL __stdcall
#else
#define QNM_CALL
#endif
typedef void (QNM_CALL *qnm_token_cb)(const char *utf8, int len, void *user);
typedef void (QNM_CALL *qnm_log_cb)(const char *msg, void *user);
enum {
    QNM_STOP_EOS = 0,
    QNM_STOP_CANCEL = 1,
    QNM_STOP_CONTEXT = 2,
    QNM_STOP_LIMIT = 3,
    QNM_STOP_ERROR = 4
};
typedef struct {
    const char *model_path;
    const char *system;
    int         ctx;
    int         threads;
    float       temp;
    int         top_k;
    float       top_p;
    float       rep_penalty;
    int         rep_window;
    unsigned int seed;
    int         exact;
    int         act_q8;
} qnm_engine_options;
typedef struct {
    int    tokens;
    double seconds;
    double tokens_per_second;
    int    stop_reason;
    int    n_past;
    int    context_size;
} qnm_engine_stats;
#endif

#define QNM_CHAT_VERSION "5.0-lfm3"
#define MAX_TENSORS       8192
#define MAX_THREADS       32
#define MAX_DIM           8


/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  UTILITAS UMUM
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
/* ── jembatan DLL ───────────────────────────────────────────────────────────
 * Saat dipakai sebagai DLL, fatal() tidak boleh exit(1): itu akan menutup
 * proses WinUI 3. Guard longjmp menangkap error saat init/generate. */
static jmp_buf  g_engine_jmp;
static int      g_engine_guard = 0;
static int      g_engine_ready = 0;
static char     g_engine_err[512] = "";
static char     g_engine_info[512] = "";
static qnm_log_cb g_log_cb = NULL;
static void       *g_log_ud = NULL;

static void engine_logf(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (g_log_cb) {
        g_log_cb(buf, g_log_ud);
    } else {
        fputs(buf, stderr);
        fflush(stderr);
    }
}

static void engine_set_err(const char *s) {
    snprintf(g_engine_err, sizeof(g_engine_err), "%s", s ? s : "error");
}

static void fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    snprintf(g_engine_err, sizeof(g_engine_err), "qnm_chat: ");
    size_t n = strlen(g_engine_err);
    if (n < sizeof(g_engine_err))
        vsnprintf(g_engine_err + n, sizeof(g_engine_err) - n, fmt, ap);
    va_end(ap);

    if (!g_engine_guard) {
        fprintf(stderr, "%s\n", g_engine_err);
        exit(1);
    }
    longjmp(g_engine_jmp, 1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) fatal("kehabisan memori (%zu byte)", n);
    return p;
}

static void *xcalloc(size_t n, size_t s) {
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) fatal("kehabisan memori (%zu x %zu byte)", n, s);
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) fatal("kehabisan memori (%zu byte)", n);
    return q;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

#ifdef _WIN32
static double now_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER ctr;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif


/* vektor id token yang bisa tumbuh */
typedef struct {
    int   *v;
    size_t n, cap;
} IdVec;

static void idvec_init(IdVec *a) {
    a->v = NULL; a->n = 0; a->cap = 0;
}

static void idvec_push(IdVec *a, int x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = xrealloc(a->v, a->cap * sizeof(int));
    }
    a->v[a->n++] = x;
}

static void idvec_free(IdVec *a) {
    free(a->v);
    a->v = NULL; a->n = a->cap = 0;
}

/* buffer string yang bisa tumbuh */
typedef struct {
    char  *s;
    size_t n, cap;
} StrBuf;

static void sb_init(StrBuf *b) {
    b->s = NULL; b->n = 0; b->cap = 0;
}

static void sb_need(StrBuf *b, size_t extra) {
    if (b->n + extra + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 128;
        while (nc < b->n + extra + 1) nc *= 2;
        b->s = xrealloc(b->s, nc);
        b->cap = nc;
    }
}

static void sb_append_n(StrBuf *b, const char *s, size_t n) {
    sb_need(b, n);
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

static void sb_append(StrBuf *b, const char *s) {
    sb_append_n(b, s, strlen(s));
}

static void sb_free(StrBuf *b) {
    free(b->s);
    b->s = NULL; b->n = b->cap = 0;
}

static void out_putc(unsigned char c) {
    fputc(c, stdout);
}

/* Token sink dipakai engine DLL; CLI tetap menulis ke stdout. */
static qnm_token_cb g_token_cb = NULL;
static void        *g_token_ud = NULL;
static volatile int g_cancel_req = 0;
static int          g_stream = 0;       /* --stream: flush stdout tiap token */

static void emit_token_bytes(const char *s, size_t n) {
    if (g_token_cb) {
        g_token_cb(s, (int)n, g_token_ud);
        return;
    }
    for (size_t i = 0; i < n; i++) out_putc((unsigned char)s[i]);
}

/* trim spasi ASCII di kedua ujung (setara filter trim template chat) */
static void trim_range(const char *s, size_t n, const char **out, size_t *out_n) {
    size_t a = 0, b = n;
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    *out = s + a;
    *out_n = b - a;
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  PARSER JSON (DOM) + ARENA
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef enum {
    J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ
} JType;

typedef struct JVal JVal;
struct JVal {
    JType    t;
    double   num;
    int      b;
    char    *str;
    size_t   slen;

    JVal   **arr;
    size_t   alen, acap;

    char   **keys;
    JVal   **vals;
    size_t   olen, ocap;
};

typedef struct {
    char  *buf;
    size_t cap, used;
} Arena;

typedef struct {
    const char *p, *end;
    Arena      *a;
    int         err;
    int         depth;
} JParser;

static void *ar_alloc(Arena *a, size_t n) {
    n = (n + 15u) & ~(size_t)15u;
    if (!a->buf || a->used + n > a->cap) return NULL;
    void *p = a->buf + a->used;
    a->used += n;
    return p;
}

static JVal *jnew(JParser *ps, JType t) {
    JVal *v = (JVal *)ar_alloc(ps->a, sizeof(JVal));
    if (!v) { ps->err = 1; return NULL; }
    memset(v, 0, sizeof(*v));
    v->t = t;
    return v;
}

static void jws(JParser *ps) {
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ps->p++;
        else break;
    }
}

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval((unsigned char)s[i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 1;
}

static char *utf8_put(uint32_t cp, char *o) {
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    return o;
}

static char *jparse_string(JParser *ps, size_t *out_len) {
    if (ps->p >= ps->end || *ps->p != '"') { ps->err = 1; return NULL; }
    const char *start = ps->p + 1;
    const char *q = start;

    while (q < ps->end) {
        unsigned char c = (unsigned char)*q;
        if (c == '"') break;
        if (c == '\\') {
            q++;
            if (q >= ps->end) { ps->err = 1; return NULL; }
            if (*q == 'u') {
                if (q + 4 >= ps->end) { ps->err = 1; return NULL; }
                q += 5;
            } else {
                q++;
            }
        } else {
            q++;
        }
    }
    if (q >= ps->end) { ps->err = 1; return NULL; }

    size_t raw = (size_t)(q - start);
    char *out = (char *)ar_alloc(ps->a, raw + 1);
    if (!out) { ps->err = 1; return NULL; }

    char *o = out;
    const char *s = start;
    while (s < q) {
        unsigned char c = (unsigned char)*s++;
        if (c != '\\') {
            *o++ = (char)c;
            continue;
        }
        if (s >= q) { ps->err = 1; return NULL; }
        c = (unsigned char)*s++;
        switch (c) {
            case '"':  *o++ = '"';  break;
            case '\\': *o++ = '\\'; break;
            case '/':  *o++ = '/';  break;
            case 'b':  *o++ = '\b'; break;
            case 'f':  *o++ = '\f'; break;
            case 'n':  *o++ = '\n'; break;
            case 'r':  *o++ = '\r'; break;
            case 't':  *o++ = '\t'; break;
            case 'u': {
                if (s + 4 > q) { ps->err = 1; return NULL; }
                uint32_t cp = 0;
                if (!parse_hex4(s, &cp)) { ps->err = 1; return NULL; }
                s += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    s + 6 <= q && s[0] == '\\' && s[1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(s + 2, &lo) &&
                        lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        s += 6;
                    }
                }
                if (cp == 0 || (cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu)
                    cp = 0xFFFDu;
                o = utf8_put(cp, o);
                break;
            }
            default:
                ps->err = 1;
                return NULL;
        }
    }
    *o = 0;
    ps->p = q + 1;
    if (out_len) *out_len = (size_t)(o - out);
    return out;
}

static JVal *jparse_value(JParser *ps, int depth);

static int jarr_push(JParser *ps, JVal *a, JVal *item) {
    if (a->alen == a->acap) {
        size_t nc = a->acap ? a->acap * 2 : 8;
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nv) { ps->err = 1; return 0; }
        if (a->arr) memcpy(nv, a->arr, a->alen * sizeof(JVal *));
        a->arr = nv;
        a->acap = nc;
    }
    a->arr[a->alen++] = item;
    return 1;
}

static int jobj_push(JParser *ps, JVal *o, char *key, JVal *val) {
    if (o->olen == o->ocap) {
        size_t nc = o->ocap ? o->ocap * 2 : 8;
        char **nk = (char **)ar_alloc(ps->a, nc * sizeof(char *));
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nk || !nv) { ps->err = 1; return 0; }
        if (o->keys) {
            memcpy(nk, o->keys, o->olen * sizeof(char *));
            memcpy(nv, o->vals, o->olen * sizeof(JVal *));
        }
        o->keys = nk;
        o->vals = nv;
        o->ocap = nc;
    }
    o->keys[o->olen] = key;
    o->vals[o->olen] = val;
    o->olen++;
    return 1;
}

static JVal *jparse_number(JParser *ps) {
    char tmp[96];
    size_t n = 0;
    const char *s = ps->p;

    while (s < ps->end && n + 1 < sizeof(tmp)) {
        char c = *s;
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' ||
            c == '.' || c == 'e' || c == 'E') {
            tmp[n++] = c;
            s++;
        } else {
            break;
        }
    }
    if (n == 0) { ps->err = 1; return NULL; }
    tmp[n] = 0;
    char *ep = NULL;
    errno = 0;
    double v = strtod(tmp, &ep);
    if (ep == tmp) { ps->err = 1; return NULL; }

    JVal *jv = jnew(ps, J_NUM);
    if (!jv) return NULL;
    jv->num = v;
    ps->p = s;
    return jv;
}

static JVal *jparse_value(JParser *ps, int depth) {
    if (depth > 64) { ps->err = 1; return NULL; }
    jws(ps);
    if (ps->p >= ps->end) { ps->err = 1; return NULL; }

    char c = *ps->p;
    if (c == '"') {
        size_t n = 0;
        char *s = jparse_string(ps, &n);
        if (!s) return NULL;
        JVal *v = jnew(ps, J_STR);
        if (!v) return NULL;
        v->str = s;
        v->slen = n;
        return v;
    }
    if (c == '{') {
        JVal *o = jnew(ps, J_OBJ);
        if (!o) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == '}') { ps->p++; return o; }
        for (;;) {
            jws(ps);
            size_t kn = 0;
            char *k = jparse_string(ps, &kn);
            if (!k) return NULL;
            (void)kn;
            jws(ps);
            if (ps->p >= ps->end || *ps->p != ':') { ps->err = 1; return NULL; }
            ps->p++;
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jobj_push(ps, o, k, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == '}') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return o;
    }
    if (c == '[') {
        JVal *a = jnew(ps, J_ARR);
        if (!a) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == ']') { ps->p++; return a; }
        for (;;) {
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jarr_push(ps, a, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == ']') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return a;
    }
    if (c == 't' && ps->end - ps->p >= 4 && !memcmp(ps->p, "true", 4)) {
        ps->p += 4;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 1;
        return v;
    }
    if (c == 'f' && ps->end - ps->p >= 5 && !memcmp(ps->p, "false", 5)) {
        ps->p += 5;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 0;
        return v;
    }
    if (c == 'n' && ps->end - ps->p >= 4 && !memcmp(ps->p, "null", 4)) {
        ps->p += 4;
        return jnew(ps, J_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) return jparse_number(ps);

    ps->err = 1;
    return NULL;
}

static JVal *json_parse(const char *src, size_t len, Arena *a) {
    JParser ps;
    ps.p = src;
    ps.end = src + len;
    ps.a = a;
    ps.err = 0;
    ps.depth = 0;

    JVal *v = jparse_value(&ps, 0);
    if (ps.err || !v) return NULL;
    jws(&ps);
    if (ps.p != ps.end) return NULL;
    return v;
}


static JVal *jget(const JVal *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    size_t kl = strlen(key);
    for (size_t i = 0; i < o->olen; i++) {
        if (o->keys[i] && strlen(o->keys[i]) == kl &&
            !memcmp(o->keys[i], key, kl))
            return o->vals[i];
    }
    return NULL;
}

static double jnum(const JVal *v, double def) {
    return (v && v->t == J_NUM) ? v->num : def;
}

static int jbool(const JVal *v, int def) {
    return (v && v->t == J_BOOL) ? v->b : def;
}

static const char *jstr(const JVal *v, const char *def) {
    return (v && v->t == J_STR) ? v->str : def;
}


/* ═══════════════════════════════════════════════════════════════════════════
 *  KONFIGURASI MODEL — khusus LiquidAI/LFM3-1.7B (lfm3)
 * ═══════════════════════════════════════════════════════════════════════════ */
#define MAX_LAYERS 512

#define LFM_MODEL_ID        "LiquidAI/LFM3-1.7B"
#define LFM_MODEL_TYPE      "lfm3"
#define LFM_ARCHITECTURE    "Lfm3ForCausalLM"
#define LFM_HIDDEN_SIZE     2048
#define LFM_VOCAB_SIZE      128000
#define LFM_INTERMEDIATE    7680
#define LFM_NUM_LAYERS      24
#define LFM_NUM_HEADS       16
#define LFM_NUM_KV_HEADS    4
#define LFM_HEAD_DIM        128
#define LFM_MAX_POS         262144
#define LFM_NORM_EPS        1e-05
#define LFM_CONV_KERNEL     7
#define LFM_SLIDING_WINDOW  256
#define LFM_BOS_ID          124894
#define LFM_EOS_ID          124900
#define LFM_PAD_ID          124893
#define LFM_ROPE_THETA_FULL 1000000.0
#define LFM_ROPE_THETA_SLIDING 10000.0
#define LFM_ROPE_PARTIAL_FULL 0.5

typedef struct {
    int   n_layer;
    int   n_embd;
    int   n_head;
    int   n_kv;
    int   head_dim;
    int   q_dim, kv_dim;
    int   n_ff;          /* intermediate MLP dense (semua layer) */
    int   n_vocab;
    int   n_ctx;
    int   ctx_max;
    int   conv_kernel;
    int   sliding_window;
    uint8_t layer_is_conv[MAX_LAYERS];
    uint8_t layer_is_sliding[MAX_LAYERS];  /* hanya untuk layer attention */
    int   layer_slot[MAX_LAYERS];  /* slot KV untuk layer attention, -1 untuk conv */
    int   n_attn_layers;   /* full_attention + sliding_attention */
    int   n_sliding_layers;
    int   bos, pad;
    int   n_eos;
    int   eos[8];
    float eps;
    float rope_theta_full;     /* full_attention (parsial 0.5) */
    float rope_theta_sliding;  /* sliding_attention (penuh) */
    float attn_scale;
} Config;

static Config g_cfg;

/* Nama model_type dari config (setelah validasi selalu "lfm3"). */
static char g_model_type[64];

static void cfg_expect_int(JVal *root, const char *key, int expected) {
    JVal *v = jget(root, key);
    if (!v || v->t != J_NUM || (int)v->num != expected || v->num != (double)expected)
        fatal("config %s bukan %s: '%s' harus %d", key, LFM_MODEL_ID, key, expected);
}

static void cfg_expect_float(JVal *root, const char *key, double expected) {
    JVal *v = jget(root, key);
    if (!v || v->t != J_NUM || fabs(v->num - expected) > 1e-9 * (1.0 + fabs(expected)))
        fatal("config %s bukan %s: '%s' harus %g", key, LFM_MODEL_ID, key, expected);
}

static void cfg_expect_bool(JVal *root, const char *key, int expected) {
    JVal *v = jget(root, key);
    if (!v || v->t != J_BOOL || v->b != expected)
        fatal("config %s bukan %s: '%s' harus %s", key, LFM_MODEL_ID, key,
              expected ? "true" : "false");
}

static void config_load(const char *json, size_t len, int user_ctx) {
    size_t cap = len * 8u + 256u * 1024u;
    if (cap < 1024u * 1024u) cap = 1024u * 1024u;
    Arena ar;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;

    JVal *root = json_parse(json, len, &ar);
    if (!root || root->t != J_OBJ)
        fatal("config.json yang tertanam di .qnm tidak valid");

    memset(&g_cfg, 0, sizeof(g_cfg));

    const char *mt = jstr(jget(root, "model_type"), "");
    snprintf(g_model_type, sizeof(g_model_type), "%s", mt);
    if (strcmp(mt, LFM_MODEL_TYPE) != 0)
        fatal("model_type '%s' tidak didukung; runtime ini khusus %s (%s)",
              mt, LFM_MODEL_ID, LFM_MODEL_TYPE);
    JVal *archs = jget(root, "architectures");
    const char *arch = (archs && archs->t == J_ARR && archs->alen > 0)
                       ? jstr(archs->arr[0], "") : "";
    if (strcmp(arch, LFM_ARCHITECTURE) != 0)
        fatal("architectures '%s' tidak didukung; runtime ini khusus %s (%s)",
              arch, LFM_MODEL_ID, LFM_ARCHITECTURE);

    cfg_expect_int(root, "hidden_size", LFM_HIDDEN_SIZE);
    cfg_expect_int(root, "vocab_size", LFM_VOCAB_SIZE);
    cfg_expect_int(root, "intermediate_size", LFM_INTERMEDIATE);
    cfg_expect_int(root, "num_hidden_layers", LFM_NUM_LAYERS);
    cfg_expect_int(root, "num_attention_heads", LFM_NUM_HEADS);
    cfg_expect_int(root, "num_key_value_heads", LFM_NUM_KV_HEADS);
    cfg_expect_int(root, "head_dim", LFM_HEAD_DIM);
    cfg_expect_int(root, "max_position_embeddings", LFM_MAX_POS);
    cfg_expect_int(root, "conv_L_cache", LFM_CONV_KERNEL);
    cfg_expect_int(root, "sliding_window", LFM_SLIDING_WINDOW);
    cfg_expect_int(root, "bos_token_id", LFM_BOS_ID);
    cfg_expect_int(root, "pad_token_id", LFM_PAD_ID);
    cfg_expect_float(root, "norm_eps", LFM_NORM_EPS);
    cfg_expect_bool(root, "conv_bias", 0);
    cfg_expect_bool(root, "tie_word_embeddings", 1);
    cfg_expect_bool(root, "use_sandwich_norm", 1);
    cfg_expect_bool(root, "use_cache", 1);

    {   /* eos_token_id: int tunggal pada checkpoint resmi */
        JVal *eos = jget(root, "eos_token_id");
        if (!eos || eos->t != J_NUM || (int)eos->num != LFM_EOS_ID)
            fatal("config eos_token_id bukan %s (harus %d)", LFM_MODEL_ID, LFM_EOS_ID);
    }
    {   /* dtype bila ditulis harus bfloat16 */
        const char *dt = jstr(jget(root, "dtype"), NULL);
        if (!dt) dt = jstr(jget(root, "torch_dtype"), NULL);
        if (dt && strcmp(dt, "bfloat16") != 0)
            fatal("config dtype '%s' bukan %s (harus bfloat16)", dt, LFM_MODEL_ID);
    }
    {   /* rope_parameters bersarang per tipe attention:
         * full_attention: parsial 0.5 + theta 1e6; sliding: theta 1e4. */
        JVal *rp = jget(root, "rope_parameters");
        if (!rp || rp->t != J_OBJ)
            fatal("config rope_parameters tidak ada (bukan %s)", LFM_MODEL_ID);
        struct { const char *tipe; double theta; double partial; } want[2] = {
            { "full_attention",    LFM_ROPE_THETA_FULL,    LFM_ROPE_PARTIAL_FULL },
            { "sliding_attention", LFM_ROPE_THETA_SLIDING, 1.0 },
        };
        for (int t = 0; t < 2; t++) {
            JVal *sub = jget(rp, want[t].tipe);
            if (!sub || sub->t != J_OBJ)
                fatal("config rope_parameters.%s tidak ada (bukan %s)",
                      want[t].tipe, LFM_MODEL_ID);
            JVal *th = jget(sub, "rope_theta");
            const char *rt = jstr(jget(sub, "rope_type"), "");
            if (!th || th->t != J_NUM || fabs(th->num - want[t].theta) > 1e-3)
                fatal("config rope_parameters.%s.rope_theta bukan %s (harus %g)",
                      want[t].tipe, LFM_MODEL_ID, want[t].theta);
            if (strcmp(rt, "default") != 0)
                fatal("config rope_parameters.%s.rope_type '%s' bukan %s (harus default)",
                      want[t].tipe, rt, LFM_MODEL_ID);
            if (t == 0) {
                JVal *pf = jget(sub, "partial_rotary_factor");
                if (!pf || pf->t != J_NUM || fabs(pf->num - want[t].partial) > 1e-9)
                    fatal("config rope_parameters.full_attention.partial_rotary_factor "
                          "bukan %s (harus %g)", LFM_MODEL_ID, want[t].partial);
            }
        }
    }

    g_cfg.n_layer   = LFM_NUM_LAYERS;
    g_cfg.n_embd    = LFM_HIDDEN_SIZE;
    if (g_cfg.n_layer > MAX_LAYERS) fatal("terlalu banyak layer");
    g_cfg.n_head    = LFM_NUM_HEADS;
    g_cfg.n_kv      = LFM_NUM_KV_HEADS;
    g_cfg.head_dim  = g_cfg.n_embd / g_cfg.n_head;
    JVal *hdv = jget(root, "head_dim");
    if (hdv && hdv->t == J_NUM && (int)hdv->num != g_cfg.head_dim)
        fatal("config head_dim=%d tidak cocok dengan %s", (int)hdv->num, LFM_MODEL_ID);
    g_cfg.q_dim     = g_cfg.n_head * g_cfg.head_dim;
    g_cfg.kv_dim    = g_cfg.n_kv * g_cfg.head_dim;
    g_cfg.n_ff      = LFM_INTERMEDIATE;
    g_cfg.n_vocab   = LFM_VOCAB_SIZE;
    g_cfg.ctx_max   = LFM_MAX_POS;
    g_cfg.conv_kernel = LFM_CONV_KERNEL;
    g_cfg.sliding_window = LFM_SLIDING_WINDOW;
    g_cfg.bos       = LFM_BOS_ID;
    g_cfg.pad       = LFM_PAD_ID;
    g_cfg.eps       = (float)LFM_NORM_EPS;
    g_cfg.rope_theta_full    = (float)LFM_ROPE_THETA_FULL;
    g_cfg.rope_theta_sliding = (float)LFM_ROPE_THETA_SLIDING;
    g_cfg.attn_scale = (float)(1.0 / sqrt((double)g_cfg.head_dim));
    g_cfg.n_eos     = 1;
    g_cfg.eos[0]    = LFM_EOS_ID;

    /* layer_types resmi LFM3-1.7B persis (24): pola
     * conv,conv,full_attention,conv,sliding_attention berulang —
     * full di 2,6,10,14,18,22; sliding di 4,8,12,16,20; sisanya conv. */
    static const char *const want_types[LFM_NUM_LAYERS] = {
        "conv", "conv", "full_attention", "conv", "sliding_attention",
        "conv", "full_attention", "conv", "sliding_attention", "conv",
        "full_attention", "conv", "sliding_attention", "conv",
        "full_attention", "conv", "sliding_attention", "conv",
        "full_attention", "conv", "sliding_attention", "conv",
        "full_attention", "conv",
    };
    JVal *lt = jget(root, "layer_types");
    if (!lt || lt->t != J_ARR || (int)lt->alen != g_cfg.n_layer)
        fatal("config layer_types bukan %s (harus %d entri)", LFM_MODEL_ID, g_cfg.n_layer);
    g_cfg.n_attn_layers = 0;
    g_cfg.n_sliding_layers = 0;
    for (int l = 0; l < g_cfg.n_layer; l++) {
        const char *s = jstr(lt->arr[l], "");
        if (strcmp(s, want_types[l]) != 0)
            fatal("config layer_types[%d]='%s' bukan %s (harus '%s')",
                  l, s, LFM_MODEL_ID, want_types[l]);
        int is_conv = !strcmp(s, "conv");
        int is_sliding = !strcmp(s, "sliding_attention");
        g_cfg.layer_is_conv[l] = (uint8_t)is_conv;
        g_cfg.layer_is_sliding[l] = (uint8_t)is_sliding;
        g_cfg.layer_slot[l] = is_conv ? -1 : g_cfg.n_attn_layers++;
        if (is_sliding) g_cfg.n_sliding_layers++;
    }
    if (g_cfg.head_dim <= 0 || g_cfg.n_head % g_cfg.n_kv != 0)
        fatal("config head/kv tidak valid untuk %s", LFM_MODEL_ID);

    int ctx = user_ctx > 0 ? user_ctx : 4096;
    if (ctx > g_cfg.ctx_max) ctx = g_cfg.ctx_max;
    if (ctx < 64) ctx = 64;
    g_cfg.n_ctx = ctx;

    free(ar.buf);
}


/* ═══════════════════════════════════════════════════════════════════════════
 *  TOKENIZER BPE (tokenizers / ByteLevel) dari tokenizer.json yang tertanam
 *
 *  Struktur tokenizer.json resmi LFM3-1.7B:
 *    model:      {type:"BPE", vocab:{piece:id}, merges:[[A,B],...],
 *                 unk_token:null, byte_fallback:false}
 *    pre_tokenizer: Sequence[ Split(<regex pretokenizer>, Isolated),
 *                             ByteLevel(add_prefix_space=false) ]
 *    added_tokens: token khusus/atomik (140 entri; <think> dsb. di sini)
 *  Format tokenizer model ini murni BPE ByteLevel dari tokenizer.json.
 * ═══════════════════════════════════════════════════════════════════════════ */
typedef struct {
    char    *s;        /* piece apa adanya (vocab ByteLevel / isi added token) */
    uint32_t len;
    uint8_t  is_added;
} Piece;

static Piece   *g_pieces = NULL;      /* diindeks id token; entri kosong = NULL */
static int      g_n_pieces = 0;       /* jumlah token valid (max id + 1) */
static uint8_t *g_is_special = NULL;  /* 1 = added token bertanda special */
static uint8_t *g_stop_flag = NULL;   /* 1 = token EOS (penghenti generasi) */
static uint8_t *g_disallow = NULL;    /* 1 = jangan pernah disampling */
static int      g_byte_id[256];
static int      g_unk_id = -1;
static int      g_end_turn_id = LFM_EOS_ID;
static int      g_nl_ids[8];
static int      g_n_nl = 0;

static uint32_t g_byte_to_cp[256];
static int      g_cp_to_byte[512];
static char     g_byte_str[256][4];
static uint8_t  g_byte_strlen[256];

/* Daftar added token (atomik) untuk pemecahan teks masukan. */
static char    **g_added_s = NULL;
static uint32_t *g_added_len = NULL;
static int      *g_added_id = NULL;
static int       g_n_added = 0;

static char *dup_range(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}

static uint32_t hash_bytes(const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 16777619u;
    }
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h;
}

/* Tabel hash string -> int (linear probing). Kunci dimiliki pemanggil. */
typedef struct { char *key; int val; } HashEnt;
typedef struct { HashEnt *ents; uint32_t mask; } StrHash;

static void strhash_init(StrHash *h, size_t expected) {
    uint32_t cap = 1024;
    while (cap < expected * 2u + 16u) cap <<= 1;
    h->ents = xcalloc(cap, sizeof(HashEnt));
    h->mask = cap - 1;
}

static void strhash_put(StrHash *h, char *key, int val) {
    uint32_t idx = hash_bytes(key, strlen(key)) & h->mask;
    while (h->ents[idx].key) idx = (idx + 1) & h->mask;
    h->ents[idx].key = key;
    h->ents[idx].val = val;
}

static int strhash_get(StrHash *h, const char *key, size_t len) {
    if (!h->ents) return -1;
    uint32_t idx = hash_bytes(key, len) & h->mask;
    for (;;) {
        HashEnt *e = &h->ents[idx];
        if (!e->key) return -1;
        if (strlen(e->key) == len && !memcmp(e->key, key, len)) return e->val;
        idx = (idx + 1) & h->mask;
    }
}

static StrHash g_vocab_hash;   /* piece ByteLevel -> id */
static StrHash g_merge_hash;   /* pasangan A\x01B -> peringkat merge */
static int     g_ignore_merges = 0;  /* model.ignore_merges tokenizer.json */

static int utf8_decode_one(const uint8_t *s, size_t n, uint32_t *cp) {
    if (n == 0) { *cp = 0; return 0; }
    uint8_t c = s[0];
    if (c < 0x80u) { *cp = c; return 1; }
    if ((c & 0xE0u) == 0xC0u && n >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        return (*cp >= 0x80u) ? 2 : 1;
    }
    if ((c & 0xF0u) == 0xE0u && n >= 3 &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) |
              (uint32_t)(s[2] & 0x3Fu);
        return (*cp >= 0x800u) ? 3 : 1;
    }
    if ((c & 0xF8u) == 0xF0u && n >= 4 &&
        (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u &&
        (s[3] & 0xC0u) == 0x80u) {
        *cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
              ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
        return (*cp >= 0x10000u && *cp <= 0x10FFFFu) ? 4 : 1;
    }
    *cp = c;   /* byte tak valid: perlakukan apa adanya */
    return 1;
}

static void bytelevel_build_tables(void) {
    int present[256] = {0};
    int n = 0;
    for (int b = 0; b < 256; b++) g_cp_to_byte[b] = -1; /* diisi per cp di bawah */
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;
    for (int b = 33; b <= 126; b++) present[b] = 1;
    for (int b = 161; b <= 172; b++) present[b] = 1;
    for (int b = 174; b <= 255; b++) present[b] = 1;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = present[b] ? (uint32_t)b : (uint32_t)(256 + n++);
        g_byte_to_cp[b] = cp;
        if (cp < 512) g_cp_to_byte[cp] = b;
        char tmp[4];
        char *o = utf8_put(cp, tmp);
        size_t l = (size_t)(o - tmp);
        memcpy(g_byte_str[b], tmp, l);
        g_byte_strlen[b] = (uint8_t)l;
    }
}

/* Klasifikasi codepoint untuk scanner pretokenizer (pendekatan \p{L}/\p{N}/\s
 * Unicode: tepat untuk ASCII dan blok umum; sisanya huruf kecuali rentang
 * tanda baca/simbol yang dikenal). */
static int cp_is_space(uint32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0xA0 ||
        cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
        cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000)
        return 1;
    return 0;
}

static int cp_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return 1;
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        (cp >= 0x0966 && cp <= 0x096F) || (cp >= 0xFF10 && cp <= 0xFF19) ||
        cp == 0x00B2 || cp == 0x00B3 || cp == 0x00BC || cp == 0x00BD ||
        cp == 0x00BE)
        return 1;
    return 0;
}

static int cp_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp < 0x80) return 0;
    if (cp_is_space(cp) || cp_is_number(cp)) return 0;
    if ((cp >= 0x00A1 && cp <= 0x00BF && cp != 0x00AA && cp != 0x00B5 && cp != 0x00BA) ||
        (cp >= 0x2010 && cp <= 0x2027) || (cp >= 0x2030 && cp <= 0x205F) ||
        (cp >= 0x2190 && cp <= 0x2BFF) || (cp >= 0x3001 && cp <= 0x303F) ||
        (cp >= 0xFE30 && cp <= 0xFE6B) ||
        (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65))
        return 0;   /* tanda baca/simbol */
    return 1;
}

static int cp_is_other(uint32_t cp) {
    return !cp_is_letter(cp) && !cp_is_number(cp) && !cp_is_space(cp);
}

typedef struct {
    char   *s;         /* dimiliki */
    uint32_t len;
    size_t   byte_off;
    uint32_t byte_len;
} BpeSym;

static void bpe_encode_chunk(const uint8_t *chunk, size_t n, IdVec *out) {
    if (n == 0) return;
    if (g_ignore_merges) {
        /* ignore_merges=true (tokenizer.json LFM): pretoken yang utuh
         * tersedia di vocab dipakai langsung sebagai satu token, tanpa
         * merge — persis semantik tokenizers (beberapa token vocab
         * tidak dapat dibentuk dari merges, mis. "Ġberlaku"). */
        size_t total = 0;
        for (size_t i = 0; i < n; i++) total += g_byte_strlen[chunk[i]];
        char *word = xmalloc(total + 1);
        size_t o = 0;
        for (size_t i = 0; i < n; i++) {
            memcpy(word + o, g_byte_str[chunk[i]], g_byte_strlen[chunk[i]]);
            o += g_byte_strlen[chunk[i]];
        }
        word[total] = 0;
        int whole = strhash_get(&g_vocab_hash, word, total);
        free(word);
        if (whole >= 0) {
            idvec_push(out, whole);
            return;
        }
    }
    BpeSym *syms = xmalloc(n * sizeof(BpeSym));
    size_t ns = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t b = chunk[i];
        syms[ns].s = dup_range(g_byte_str[b], g_byte_strlen[b]);
        syms[ns].len = g_byte_strlen[b];
        syms[ns].byte_off = i;
        syms[ns].byte_len = 1;
        ns++;
    }

    /* Buffer gabungan untuk pencarian peringkat merge. */
    char *cat = NULL;
    size_t cat_cap = 0;

    while (ns > 1) {
        int best_rank = INT_MAX;
        size_t best_k = 0;
        int found = 0;
        for (size_t k = 0; k + 1 < ns; k++) {
            /* Kunci peringkat adalah pasangan (A,B), bukan gabungan A+B:
             * split berbeda dapat menghasilkan string sama dengan
             * peringkat berbeda. Pemisah 0x01 tak pernah muncul di piece. */
            size_t need = (size_t)syms[k].len + 1u + syms[k + 1].len;
            if (need + 1 > cat_cap) {
                cat_cap = (need + 1) * 2;
                cat = xrealloc(cat, cat_cap);
            }
            memcpy(cat, syms[k].s, syms[k].len);
            cat[syms[k].len] = 1;
            memcpy(cat + syms[k].len + 1, syms[k + 1].s, syms[k + 1].len);
            cat[need] = 0;
            int rank = strhash_get(&g_merge_hash, cat, need);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_k = k;
                found = 1;
            }
        }
        if (!found) break;

        /* Gabungkan semua kemunculan pasangan terbaik (kiri ke kanan). */
        size_t plen_a = syms[best_k].len;
        size_t plen_b = syms[best_k + 1].len;
        char *pair_a = dup_range(syms[best_k].s, plen_a);
        char *pair_b = dup_range(syms[best_k + 1].s, plen_b);
        size_t w = 0;
        for (size_t r = 0; r < ns; ) {
            if (r + 1 < ns && syms[r].len == plen_a && syms[r + 1].len == plen_b &&
                !memcmp(syms[r].s, pair_a, plen_a) &&
                !memcmp(syms[r + 1].s, pair_b, plen_b)) {
                char *joined = xmalloc(plen_a + plen_b + 1);
                memcpy(joined, pair_a, plen_a);
                memcpy(joined + plen_a, pair_b, plen_b);
                joined[plen_a + plen_b] = 0;
                free(syms[r].s);
                free(syms[r + 1].s);
                syms[w].s = joined;
                syms[w].len = (uint32_t)(plen_a + plen_b);
                syms[w].byte_len += syms[r + 1].byte_len;
                w++;
                r += 2;
            } else {
                if (w != r) syms[w] = syms[r];
                w++;
                r++;
            }
        }
        free(pair_a);
        free(pair_b);
        ns = w;
    }
    free(cat);

    for (size_t k = 0; k < ns; k++) {
        int id = strhash_get(&g_vocab_hash, syms[k].s, syms[k].len);
        if (id >= 0) {
            idvec_push(out, id);
        } else {
            for (uint32_t j = 0; j < syms[k].byte_len; j++) {
                uint8_t b = chunk[syms[k].byte_off + j];
                if (g_byte_id[b] >= 0) idvec_push(out, g_byte_id[b]);
                else if (g_unk_id >= 0) idvec_push(out, g_unk_id);
            }
        }
        free(syms[k].s);
    }
    free(syms);
}

/* Pretok regex ByteLevel (tokenizer.json LFM3-1.7B):
 * (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 * ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+  (behavior Isolated) */
static void encode_segment(const uint8_t *seg, size_t n, IdVec *out) {
    if (n == 0) return;
    uint32_t *cps = xmalloc(n * sizeof(uint32_t));
    size_t *boff = xmalloc((n + 1) * sizeof(size_t));
    size_t nc = 0;
    size_t i = 0;
    while (i < n) {
        uint32_t cp;
        int l = utf8_decode_one(seg + i, n - i, &cp);
        if (l <= 0) l = 1;
        cps[nc] = cp;
        boff[nc] = i;
        nc++;
        i += (size_t)l;
    }
    boff[nc] = n;

    size_t p = 0;
    while (p < nc) {
        size_t start = p;
        uint32_t cp = cps[p];
        int contraction = 0;
        if (cp == '\'') {
            static const char *forms[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            static const int form_len[] = {1, 1, 2, 2, 1, 2, 1};
            for (int f = 0; f < 7 && !contraction; f++) {
                int fl = form_len[f];
                if (p + 1 + (size_t)fl > nc) continue;
                int ok = 1;
                for (int j = 0; j < fl; j++) {
                    uint32_t c = cps[p + 1 + j];
                    if (c >= 'A' && c <= 'Z') c += 32;
                    if (c != (uint32_t)forms[f][j]) { ok = 0; break; }
                }
                if (ok) contraction = 1 + fl;
            }
        }
        if (contraction) {
            p += (size_t)contraction;
        } else if (cp_is_letter(cp) ||
                   (p + 1 < nc && cp_is_letter(cps[p + 1]) &&
                    cp != '\r' && cp != '\n' && !cp_is_letter(cp) && !cp_is_number(cp))) {
            if (!cp_is_letter(cp)) p++;   /* awalan opsional ([^\r\nLN]?) */
            while (p < nc && cp_is_letter(cps[p])) p++;
        } else if (cp_is_number(cp)) {
            int cnt = 0;
            while (p < nc && cp_is_number(cps[p]) && cnt < 3) { p++; cnt++; }
        } else if (cp_is_other(cp) ||
                   (cp == ' ' && p + 1 < nc && cp_is_other(cps[p + 1]))) {
            if (cp == ' ') p++;
            while (p < nc && cp_is_other(cps[p])) p++;
            while (p < nc && (cps[p] == '\r' || cps[p] == '\n')) p++;
        } else if (cp_is_space(cp)) {
            size_t run_end = p;
            while (run_end < nc && cp_is_space(cps[run_end])) run_end++;
            long last_nl = -1;
            for (size_t k = p; k < run_end; k++)
                if (cps[k] == '\r' || cps[k] == '\n') last_nl = (long)k;
            if (last_nl >= 0) p = (size_t)last_nl + 1;        /* \s*[\r\n]+ */
            else if (run_end >= nc) p = run_end;              /* \s+(?!\S) di akhir */
            else if (run_end - p > 1) p = run_end - 1;        /* \s+(?!\S) */
            else p = run_end;                                 /* \s+ */
        } else {
            p++;
        }
        bpe_encode_chunk(seg + boff[start], boff[p] - boff[start], out);
    }
    free(cps);
    free(boff);
}

void tokenize_text(const char *text, size_t len, IdVec *out) {
    const uint8_t *s = (const uint8_t *)text;
    size_t seg_start = 0;
    size_t i = 0;
    while (i < len) {
        int best_id = -1;
        size_t best_len = 0;
        for (int a = 0; a < g_n_added; a++) {
            size_t al = g_added_len[a];
            if (al == 0 || al <= best_len || i + al > len) continue;
            if (s[i] != (uint8_t)g_added_s[a][0]) continue;
            if (!memcmp(s + i, g_added_s[a], al)) {
                best_len = al;
                best_id = g_added_id[a];
            }
        }
        if (best_id >= 0) {
            if (i > seg_start) encode_segment(s + seg_start, i - seg_start, out);
            idvec_push(out, best_id);
            i += best_len;
            seg_start = i;
        } else {
            i++;
        }
    }
    if (len > seg_start) encode_segment(s + seg_start, len - seg_start, out);
}

static void tokenizer_load(const uint8_t *tokjson, size_t n) {
    bytelevel_build_tables();

    size_t cap = n * 12u + 32u * 1024u * 1024u;
    Arena ar;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;
    JVal *root = json_parse((const char *)tokjson, n, &ar);
    if (!root || root->t != J_OBJ)
        fatal("tokenizer.json yang tertanam di .qnm tidak valid");
    JVal *model = jget(root, "model");
    JVal *vocab = model ? jget(model, "vocab") : NULL;
    JVal *merges = model ? jget(model, "merges") : NULL;
    JVal *added = jget(root, "added_tokens");
    if (!vocab || vocab->t != J_OBJ || !merges || merges->t != J_ARR)
        fatal("tokenizer.json tidak punya vocab/merges BPE");
    g_ignore_merges = jbool(jget(model, "ignore_merges"), 0);

    int max_id = -1;
    for (size_t i = 0; i < vocab->olen; i++) {
        JVal *v = vocab->vals[i];
        if (v && v->t == J_NUM && (int)v->num > max_id) max_id = (int)v->num;
    }
    if (added && added->t == J_ARR) {
        for (size_t i = 0; i < added->alen; i++) {
            JVal *o = added->arr[i];
            JVal *idv = o ? jget(o, "id") : NULL;
            if (idv && idv->t == J_NUM && (int)idv->num > max_id) max_id = (int)idv->num;
        }
    }
    int ntok = max_id + 1;
    if (ntok < 16 || ntok > g_cfg.n_vocab)
        fatal("tokenizer.json tidak valid (token %d, vocab model %d)", ntok, g_cfg.n_vocab);

    g_pieces = xcalloc((size_t)ntok, sizeof(Piece));
    g_is_special = xcalloc((size_t)ntok, 1);
    g_stop_flag = xcalloc((size_t)ntok, 1);
    g_disallow = xcalloc((size_t)ntok, 1);
    g_n_pieces = ntok;

    strhash_init(&g_vocab_hash, vocab->olen + 16);
    for (size_t i = 0; i < vocab->olen; i++) {
        JVal *v = vocab->vals[i];
        if (!v || v->t != J_NUM) continue;
        int id = (int)v->num;
        if (id < 0 || id >= ntok) continue;
        const char *key = vocab->keys[i];
        g_pieces[id].s = xstrdup(key);
        g_pieces[id].len = (uint32_t)strlen(key);
        g_pieces[id].is_added = 0;
        strhash_put(&g_vocab_hash, g_pieces[id].s, id);
    }

    if (added && added->t == J_ARR) {
        g_added_s = xcalloc(added->alen ? added->alen : 1, sizeof(char *));
        g_added_len = xcalloc(added->alen ? added->alen : 1, sizeof(uint32_t));
        g_added_id = xcalloc(added->alen ? added->alen : 1, sizeof(int));
        for (size_t i = 0; i < added->alen; i++) {
            JVal *o = added->arr[i];
            JVal *idv = o ? jget(o, "id") : NULL;
            const char *content = o ? jstr(jget(o, "content"), NULL) : NULL;
            if (!idv || idv->t != J_NUM || !content) continue;
            int id = (int)idv->num;
            if (id < 0 || id >= ntok || g_pieces[id].s) continue;
            g_pieces[id].s = xstrdup(content);
            g_pieces[id].len = (uint32_t)strlen(content);
            g_pieces[id].is_added = 1;
            if (jbool(jget(o, "special"), 0)) g_is_special[id] = 1;
            g_added_s[g_n_added] = g_pieces[id].s;
            g_added_len[g_n_added] = g_pieces[id].len;
            g_added_id[g_n_added] = id;
            g_n_added++;
        }
    }

    strhash_init(&g_merge_hash, merges->alen + 16);
    for (size_t i = 0; i < merges->alen; i++) {
        JVal *m = merges->arr[i];
        const char *A = NULL, *B = NULL;
        if (m && m->t == J_ARR && m->alen >= 2) {
            A = jstr(m->arr[0], NULL);
            B = jstr(m->arr[1], NULL);
        }
        if (!A || !B) {
            /* Format lama: satu string "A B" (piece ByteLevel tak mengandung
             * spasi ASCII, jadi aman dipecah di spasi pertama). */
            const char *ms = m ? jstr(m, NULL) : NULL;
            if (!ms) continue;
            const char *sp = strchr(ms, ' ');
            if (!sp) continue;
            size_t la = (size_t)(sp - ms);
            size_t lb = strlen(sp + 1);
            char *joined = xmalloc(la + 1 + lb + 1);
            memcpy(joined, ms, la);
            joined[la] = 1;
            memcpy(joined + la + 1, sp + 1, lb);
            joined[la + 1 + lb] = 0;
            strhash_put(&g_merge_hash, joined, (int)i);
            continue;
        }
        size_t la = strlen(A), lb = strlen(B);
        char *joined = xmalloc(la + 1 + lb + 1);
        memcpy(joined, A, la);
        joined[la] = 1;
        memcpy(joined + la + 1, B, lb);
        joined[la + 1 + lb] = 0;
        strhash_put(&g_merge_hash, joined, (int)i);
    }

    for (int b = 0; b < 256; b++)
        g_byte_id[b] = strhash_get(&g_vocab_hash, g_byte_str[b], g_byte_strlen[b]);
    g_unk_id = strhash_get(&g_vocab_hash, "<unk>", 5);

    for (int i = 0; i < g_cfg.n_eos; i++) {
        int id = g_cfg.eos[i];
        if (id >= 0 && id < ntok) g_stop_flag[id] = 1;
    }
    g_end_turn_id = g_cfg.n_eos > 0 ? g_cfg.eos[0] : LFM_EOS_ID;
    for (int i = 0; i < ntok; i++)
        if (g_is_special[i] && !g_stop_flag[i]) g_disallow[i] = 1;

    g_n_nl = 0;
    {
        IdVec tmp;
        idvec_init(&tmp);
        tokenize_text("\n", 1, &tmp);
        for (size_t i = 0; i < tmp.n && g_n_nl < 8; i++)
            g_nl_ids[g_n_nl++] = tmp.v[i];
        idvec_free(&tmp);
    }

    free(ar.buf);
}

static void print_token(int id) {
    if (id < 0 || id >= g_n_pieces) return;
    if (g_is_special[id]) return;
    Piece *p = &g_pieces[id];
    if (!p->s) return;
    if (p->is_added) {
        emit_token_bytes(p->s, p->len);
        return;
    }
    /* Vocab ByteLevel: setiap codepoint adalah satu byte asli. */
    StrBuf sb;
    sb_init(&sb);
    size_t i = 0;
    while (i < p->len) {
        uint32_t cp;
        int l = utf8_decode_one((const uint8_t *)p->s + i, p->len - i, &cp);
        if (l <= 0) l = 1;
        int b = (cp < 512) ? g_cp_to_byte[cp] : -1;
        if (b >= 0) {
            char ch = (char)(unsigned char)b;
            sb_append_n(&sb, &ch, 1);
        } else {
            sb_append_n(&sb, p->s + i, (size_t)l);
        }
        i += (size_t)l;
    }
    if (sb.n) emit_token_bytes(sb.s, sb.n);
    sb_free(&sb);
}


/* ═══════════════════════════════════════════════════════════════════════════
 *  BERKAS .QNM (QNM1): METADATA + INDEX + PAYLOAD
 *  Hanya mode konverter LFM3 terbaru: q4m (INT4), qnm (INT8), raw.
 * ═══════════════════════════════════════════════════════════════════════════ */
typedef enum {
    T_QNM = 0,      /* q4m / qnm: blok 32, skala f16 + kode terkemas */
    T_RAW           /* tensor non-float/mungil apa adanya (fallback generik) */
} TensorMode;

typedef struct {
    char     name[256];
    char     dtype[16];
    int      ndim;
    uint64_t dim[MAX_DIM];
    uint64_t off;          /* offset absolut dari awal berkas/container */
    const uint8_t *base;   /* alamat mmap container asal tensor ini */
    uint64_t bytes;
    uint64_t n_elems;
    uint64_t nblok;
    TensorMode mode;
    int      bits, blok, block_bytes;
} Tensor;

static Tensor g_tensors[MAX_TENSORS];
static int    g_ntensors = 0;

typedef struct {
    qnm_mmap_t mm;
    const uint8_t *base;
    size_t      size;
    uint64_t    data_start;
    const uint8_t *config;
    size_t      config_n;
    const uint8_t *tok_json;
    size_t      tok_json_n;
    const uint8_t *tok_cfg;
    size_t      tokcfg_n;
} Model;

static Model g_model;

/* State bersama untuk pelatih/evaluator yang menyertakan berkas ini. */
static float  *g_hidden_dump = NULL;
static Tensor *g_embed = NULL;
static Tensor *g_lm_head = NULL;


static uint64_t tensor_nelem(const Tensor *t) {
    return t->n_elems;
}

static const uint8_t *tensor_data(const Tensor *t) {
    return t->base + t->off;
}

static int dtype_size(const char *d) {
    if (!strcmp(d, "F32")) return 4;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16")) return 2;
    if (!strcmp(d, "U8") || !strcmp(d, "I8") || !strcmp(d, "BOOL")) return 1;
    if (!strcmp(d, "F64")) return 8;
    if (!strcmp(d, "I16")) return 2;
    if (!strcmp(d, "I32")) return 4;
    if (!strcmp(d, "I64")) return 8;
    return 0;
}

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static Tensor *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++)
        if (!strcmp(g_tensors[i].name, name)) return &g_tensors[i];
    return NULL;
}

static Tensor *require_tensor(const char *name) {
    Tensor *t = find_tensor(name);
    if (!t) fatal("tensor '%s' tidak ditemukan di .qnm", name);
    return t;
}

/* Metadata TLV: [n_files u32] lalu n x [nama u64][nama][data u64][data]. */
static void qnm_metadata_parse(const uint8_t *p, size_t n) {
    if (n < 4) fatal("metadata .qnm tidak lengkap");
    uint32_t nf = rd_u32(p);
    size_t off = 4;

    for (uint32_t i = 0; i < nf; i++) {
        if (off + 8 > n) fatal("metadata .qnm terpotong (nama)");
        uint64_t nl = rd_u64(p + off);
        off += 8;
        if (nl > n - off) fatal("metadata .qnm terpotong (nama)");
        const char *name = (const char *)(p + off);
        off += (size_t)nl;

        if (off + 8 > n) fatal("metadata .qnm terpotong (data)");
        uint64_t dl = rd_u64(p + off);
        off += 8;
        if (dl > n - off) fatal("metadata .qnm terpotong (data)");
        const uint8_t *data = p + off;
        off += (size_t)dl;

        if (nl == 11 && !memcmp(name, "config.json", 11)) {
            g_model.config = data;
            g_model.config_n = (size_t)dl;
        } else if (nl == 14 && !memcmp(name, "tokenizer.json", 14)) {
            g_model.tok_json = data;
            g_model.tok_json_n = (size_t)dl;
        } else if (nl == 21 && !memcmp(name, "tokenizer_config.json", 21)) {
            g_model.tok_cfg = data;
            g_model.tokcfg_n = (size_t)dl;
        }
        /* generation_config.json / chat_template.jinja sengaja tidak
         * dipakai: nilai defaultnya tertanam di kode (sesuai checkpoint). */
    }
}


static void model_load(const char *path) {
    memset(&g_model, 0, sizeof(g_model));
    g_ntensors = 0;
    g_model.mm = qnm_mmap_buka(path);
    if (!g_model.mm.ok) fatal("gagal mmap '%s'", path);
    g_model.base = qnm_mmap_data(&g_model.mm);
    g_model.size = g_model.mm.size;

    if (g_model.size < 20) fatal("berkas .qnm terlalu kecil");
    if (memcmp(g_model.base, "QNM1", 4) != 0)
        fatal("'%s' bukan berkas .qnm (magic bukan QNM1)", path);

    uint64_t meta_len = rd_u64(g_model.base + 4);
    if (meta_len > g_model.size - 12)
        fatal("metadata .qnm melewati akhir berkas");
    qnm_metadata_parse(g_model.base + 12, (size_t)meta_len);

    size_t off = 12 + (size_t)meta_len;
    if (off + 8 > g_model.size) fatal("index .qnm terpotong");
    uint64_t index_len = rd_u64(g_model.base + off);
    off += 8;
    if (index_len > g_model.size - off)
        fatal("index .qnm melewati akhir berkas");
    const char *index_json = (const char *)(g_model.base + off);
    g_model.data_start = off + index_len;

    if (!g_model.config || g_model.config_n == 0)
        fatal("config.json tidak tertanam di .qnm");
    if (!g_model.tok_json || g_model.tok_json_n == 0)
        fatal("tokenizer.json (BPE) tidak tertanam di .qnm");

    Arena ar;
    size_t cap = (size_t)index_len * 4u + 1024u * 1024u;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;
    JVal *root = json_parse(index_json, (size_t)index_len, &ar);
    if (!root || root->t != J_OBJ) fatal("index JSON .qnm tidak valid");
    {
        const char *mid = jstr(jget(root, "model_id"), "");
        const char *mty = jstr(jget(root, "model_type"), "");
        const char *mch = jstr(jget(root, "architecture"), "");
        int ver = (int)jnum(jget(root, "version"), 0);
        if (strcmp(mid, LFM_MODEL_ID) != 0 || strcmp(mty, LFM_MODEL_TYPE) != 0 ||
            strcmp(mch, LFM_ARCHITECTURE) != 0 || ver != 2)
            fatal("berkas .qnm bukan %s hasil konverter terbaru "
                  "(model_id='%s' model_type='%s' architecture='%s' version=%d)",
                  LFM_MODEL_ID, mid, mty, mch, ver);
    }

    int index_bits = (int)jnum(jget(root, "bits"), 4);
    int index_blok = (int)jnum(jget(root, "block"), 32);
    int index_blkb = (int)jnum(jget(root, "block_bytes"), 18);

    JVal *arr = jget(root, "tensors");
    if (!arr || arr->t != J_ARR) fatal("index .qnm tidak punya daftar tensor");

    for (size_t i = 0; i < arr->alen; i++) {
        JVal *e = arr->arr[i];
        if (!e || e->t != J_OBJ) continue;
        if (g_ntensors >= MAX_TENSORS)
            fatal("terlalu banyak tensor (maks %d)", MAX_TENSORS);

        Tensor *t = &g_tensors[g_ntensors];
        memset(t, 0, sizeof(*t));

        const char *name = jstr(jget(e, "name"), NULL);
        if (!name) fatal("entri tensor .qnm tanpa nama");
        snprintf(t->name, sizeof(t->name), "%s", name);
        snprintf(t->dtype, sizeof(t->dtype), "%s",
                 jstr(jget(e, "dtype"), "U8"));

        JVal *sh = jget(e, "shape");
        if (sh && sh->t == J_ARR) {
            t->ndim = (int)sh->alen;
            if (t->ndim > MAX_DIM)
                fatal("dimensi tensor '%s' terlalu besar", name);
            for (int j = 0; j < t->ndim; j++)
                t->dim[j] = (uint64_t)jnum(sh->arr[j], 0);
        }

        t->base = g_model.base;
        t->off = g_model.data_start +
                 (uint64_t)jnum(jget(e, "offset"), 0);
        t->bytes = (uint64_t)jnum(jget(e, "bytes"), 0);
        t->n_elems = (uint64_t)jnum(jget(e, "n_elems"), 0);
        if (t->off < g_model.data_start ||
            t->bytes > g_model.size - t->off)
            fatal("tensor '%s' melewati akhir berkas .qnm", name);

        const char *mode = jstr(jget(e, "mode"), "");
        if (!strcmp(mode, "q4m") || !strcmp(mode, "qnm")) {
            int want_bits = !strcmp(mode, "q4m") ? 4 : 8;
            t->mode = T_QNM;
            t->bits = (int)jnum(jget(e, "bits"), index_bits);
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            t->block_bytes = (int)jnum(jget(e, "block_bytes"), index_blkb);
            int want_bb = 2 + (want_bits == 4 ? t->blok / 2 : t->blok);
            if (t->bits != want_bits || t->blok != 32 || t->block_bytes != want_bb)
                fatal("tensor '%s' mode '%s' bits/blok tidak cocok dengan "
                      "konverter %s terbaru (bits=%d blok=%d block_bytes=%d)",
                      name, mode, LFM_MODEL_ID, t->bits, t->blok, t->block_bytes);
            uint64_t expect_blocks =
                (t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->nblok * (uint64_t)t->block_bytes)
                fatal("ukuran QnM '%s' tidak cocok (bytes=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "raw")) {
            t->mode = T_RAW;
            if (t->n_elems == 0 && t->ndim > 0) {
                t->n_elems = 1;
                for (int j = 0; j < t->ndim; j++) t->n_elems *= t->dim[j];
            }
        } else {
            fatal("mode tensor '%s' tidak didukung: '%s' (berkas harus hasil "
                  "konverter %s terbaru: q4m/qnm/raw)", name, mode, LFM_MODEL_ID);
        }

        g_ntensors++;
    }

    if (getenv("QNM_CHAT_VERBOSE"))
        fprintf(stderr, "[model] %d tensor, payload mulai %llu\n",
                g_ntensors, (unsigned long long)g_model.data_start);

    free(ar.buf);
}

/* â”€â”€ dequant â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static void dequant_generic(const uint8_t *p, size_t nblok, int bits,
                            int blok, int block_bytes, float *out) {
    uint32_t max_neg = 1u << (bits - 1);
    uint32_t mask = (bits >= 32) ? 0xFFFFFFFFu : ((1u << bits) - 1u);

    for (size_t b = 0; b < nblok; b++) {
        const uint8_t *bp = p + b * (size_t)block_bytes;
        float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
        const uint8_t *q = bp + 2;
        uint64_t acc = 0;
        int nbit = 0;

        for (int i = 0; i < blok; i++) {
            while (nbit < bits) {
                acc |= (uint64_t)(*q++) << nbit;
                nbit += 8;
            }
            uint32_t code = (uint32_t)(acc & mask);
            acc >>= bits;
            nbit -= bits;
            out[b * (size_t)blok + i] = (bits == 1)
                ? (code ? s : -s)
                : ((float)code - (float)max_neg) * s;
        }
    }
}

static void dequant_blocks(const Tensor *t, uint64_t b0, size_t nblok,
                           float *out) {
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    if (t->bits == 4 && t->blok == 32 && t->block_bytes == 18) {
        qnm_dequant(base, 0, nblok, 4, 32, out);
    } else {
        dequant_generic(base, nblok, t->bits, t->blok, t->block_bytes, out);
    }
}
static void tensor_to_f32(const Tensor *t, float *out) {
    uint64_t n = tensor_nelem(t);
    if (t->mode == T_QNM) {
        /* dequant_blocks menulis blok penuh (padding); bila n tidak kelipatan
         * blok (mis. q_norm 128 elemen = 4 blok penuh), via buffer sementara. */
        size_t padded = (size_t)t->nblok * (size_t)t->blok;
        if (padded == (size_t)n) {
            dequant_blocks(t, 0, (size_t)t->nblok, out);
        } else {
            float *tmp = xmalloc(padded * sizeof(float));
            dequant_blocks(t, 0, (size_t)t->nblok, tmp);
            memcpy(out, tmp, (size_t)n * sizeof(float));
            free(tmp);
        }
        return;
    }

    const uint8_t *raw = tensor_data(t);
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)n * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_to_f32: dtype '%s' tidak didukung", t->dtype);
    }
}

static void tensor_row_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                           float *out) {
    if (t->mode == T_QNM) {
        uint64_t e0 = (uint64_t)row * ncol;
        uint64_t b0 = e0 / (uint64_t)t->blok;
        uint64_t b1 = (e0 + ncol - 1) / (uint64_t)t->blok;
        size_t nb = (size_t)(b1 - b0 + 1);

        if (e0 % (uint64_t)t->blok == 0 &&
            ncol % (uint64_t)t->blok == 0) {
            dequant_blocks(t, b0, ncol / (uint32_t)t->blok, out);
        } else {
            float *tmp = xmalloc(nb * (size_t)t->blok * sizeof(float));
            dequant_blocks(t, b0, nb, tmp);
            uint64_t skip = e0 - b0 * (uint64_t)t->blok;
            memcpy(out, tmp + skip, (size_t)ncol * sizeof(float));
            free(tmp);
        }
        return;
    }

    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)ncol * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_row_f32: dtype '%s' tidak didukung", t->dtype);
    }
}
static float row_dot_qnm(const Tensor *t, uint32_t row, uint32_t ncol,
                         const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    uint64_t blk = (uint64_t)t->blok;
    uint64_t b0 = e0 / blk;
    uint64_t b1 = (e0 + ncol - 1) / blk;
    float buf[8 * 64];
    float acc = 0.0f;
    uint64_t bi = b0;

    while (bi <= b1) {
        uint64_t nb = b1 - bi + 1;
        if (nb > 8) nb = 8;
        dequant_blocks(t, bi, (size_t)nb, buf);

        uint64_t cstart = bi * blk;
        uint64_t cend = (bi + nb) * blk;
        uint64_t s = e0 > cstart ? e0 : cstart;
        uint64_t e = (e0 + ncol) < cend ? (e0 + ncol) : cend;
        if (e > s) {
            size_t lo = (size_t)(s - cstart);
            size_t xi = (size_t)(s - e0);
            acc += qnm_vec_dot(buf + lo, x + xi, (size_t)(e - s));
        }
        bi += nb;
    }
    return acc;
}

static float row_dot_plain(const Tensor *t, uint32_t row, uint32_t ncol,
                           const float *x) {
    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        return qnm_vec_dot((const float *)raw, x, ncol);
    }
    if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) s += qnm_f16_to_f32(h[i]) * x[i];
        return s;
    }
    if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            s += f * x[i];
        }
        return s;
    }
    fatal("row_dot_plain: dtype '%s' tidak didukung", t->dtype);
    return 0.0f;
}

/* â”€â”€ aktivasi Q16 untuk kernel Q4M x Q16 â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static int g_exact_mode = 0;

/* Dipakai bersama oleh semua thread selama satu matvec.
 * Hanya ditulis oleh thread pemanggil, lalu dibaca paralel. */
typedef struct {
    int16_t *q;
    float   *skala;
    size_t   cap;
} Q16Act;
static Q16Act g_q16act;

typedef struct {
    int8_t *q;
    float  *skala;
    size_t  cap;
} Q8Act;
static Q8Act g_q8act;
static int g_act_q8 = 0;

static int q4m_fast(const Tensor *t, uint32_t ncol) {
    return t->mode == T_QNM && t->bits == 4 && t->blok == 32 &&
           t->block_bytes == 18 && (ncol % 32u) == 0;
}

static void  q16_prepare(const float *x, uint32_t ncol);
static void  q8_prepare(const float *x, uint32_t ncol);
static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x);

static float row_dot(const Tensor *t, uint32_t row, uint32_t ncol,
                     const float *x) {
    if (t->mode != T_QNM) return row_dot_plain(t, row, ncol, x);
    if (!g_exact_mode && q4m_fast(t, ncol))
        return g_act_q8 ? row_dot_qnm_q8(t, row, ncol)
                        : row_dot_qnm_q16(t, row, ncol);
    if (g_exact_mode && q4m_fast(t, ncol))
        return row_dot_qnm_f32(t, row, ncol, x);
    return row_dot_qnm(t, row, ncol, x);
}

/* â”€â”€ matvec paralel â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static int g_nthreads = 1;

static void q16_free(void) {
    witi_aligned_free(g_q16act.q);
    witi_aligned_free(g_q16act.skala);
    g_q16act.q = NULL;
    g_q16act.skala = NULL;
    g_q16act.cap = 0;
}

static void q16_prepare(const float *x, uint32_t ncol) {
    if (g_q16act.cap < ncol) {
        if (g_q16act.cap == 0) atexit(q16_free);
        witi_aligned_free(g_q16act.q);
        witi_aligned_free(g_q16act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q16act.q, 32,
                           cap * sizeof(int16_t)) != 0 ||
            posix_memalign((void **)&g_q16act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q16");
        g_q16act.cap = cap;
    }
    qnm_quantize_q16(x, g_q16act.q, g_q16act.skala, ncol);
}

static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q16(base, g_q16act.q, g_q16act.skala,
                               (size_t)(ncol / (uint32_t)t->blok));
}

static void q8_free(void) {
    witi_aligned_free(g_q8act.q);
    witi_aligned_free(g_q8act.skala);
    g_q8act.q = NULL;
    g_q8act.skala = NULL;
    g_q8act.cap = 0;
}

static void q8_prepare(const float *x, uint32_t ncol) {
    if (g_q8act.cap < ncol) {
        if (g_q8act.cap == 0) atexit(q8_free);
        witi_aligned_free(g_q8act.q);
        witi_aligned_free(g_q8act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q8act.q, 32, cap * sizeof(int8_t)) != 0 ||
            posix_memalign((void **)&g_q8act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q8");
        g_q8act.cap = cap;
    }
    qnm_quantize_q8_0(x, g_q8act.q, g_q8act.skala, ncol);
}

static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q8(base, g_q8act.q, g_q8act.skala,
                              (size_t)(ncol / (uint32_t)t->blok));
}

static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_f32(base, x,
                               (size_t)(ncol / (uint32_t)t->blok));
}

/*
 * Thread pool persisten: membuat thread per matvec sangat mahal: ~7 matvec/layer x 26 layer.
 * Pool ini dibuat sekali dan dipakai ulang untuk semua matvec.
 */
typedef void (*PoolRangeFn)(void *ctx, uint32_t r0, uint32_t r1);

typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE           th[MAX_THREADS];
#else
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t       th[MAX_THREADS];
#endif
    int             nthreads;   /* total worker termasuk thread utama */
    int             started;    /* jumlah thread pool yang dibuat */
    int             shutdown;
    uint64_t        gen;
    int             active;
    PoolRangeFn     fn;
    void           *ctx;
    uint32_t        rows;
} ThreadPool;

static ThreadPool g_pool;
static void pool_shutdown(void);

#ifdef _WIN32
static unsigned __stdcall pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;      /* 1..nthreads-1; 0 = thread utama */
    uint64_t seen = 0;

    EnterCriticalSection(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.gen == seen)
            SleepConditionVariableCS(&g_pool.cv_start, &g_pool.mu, INFINITE);
        if (g_pool.shutdown) break;
        seen = g_pool.gen;

        PoolRangeFn fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        uint32_t rows = g_pool.rows;
        int nt = g_pool.nthreads;
        LeaveCriticalSection(&g_pool.mu);

        uint32_t r0 = (uint32_t)((uint64_t)rows * (uint64_t)tid / (uint64_t)nt);
        uint32_t r1 = (uint32_t)((uint64_t)rows * (uint64_t)(tid + 1) / (uint64_t)nt);
        if (r0 < r1) fn(ctx, r0, r1);

        EnterCriticalSection(&g_pool.mu);
        if (--g_pool.active == 0) WakeConditionVariable(&g_pool.cv_done);
    }
    LeaveCriticalSection(&g_pool.mu);
    return 0;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    InitializeCriticalSection(&g_pool.mu);
    InitializeConditionVariable(&g_pool.cv_start);
    InitializeConditionVariable(&g_pool.cv_done);
    g_pool.nthreads = nt;
    for (int i = 1; i < nt; i++) {
        uintptr_t h = _beginthreadex(NULL, 0, pool_worker,
                                     (void *)(intptr_t)i, 0, NULL);
        if (!h) fatal("gagal membuat thread pool");
        g_pool.th[g_pool.started] = (HANDLE)h;
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    EnterCriticalSection(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.active = g_pool.started;
    g_pool.gen++;
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);

    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)g_pool.nthreads);
    if (r1 > 0) fn(ctx, 0, r1);

    EnterCriticalSection(&g_pool.mu);
    while (g_pool.active > 0)
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.mu, INFINITE);
    LeaveCriticalSection(&g_pool.mu);
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    EnterCriticalSection(&g_pool.mu);
    g_pool.shutdown = 1;
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++) {
        WaitForSingleObject(g_pool.th[i], INFINITE);
        CloseHandle(g_pool.th[i]);
    }
    g_pool.started = 0;
    DeleteCriticalSection(&g_pool.mu);
}
#else
static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;      /* 1..nthreads-1; 0 = thread utama */
    uint64_t seen = 0;

    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.gen == seen)
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        if (g_pool.shutdown) break;
        seen = g_pool.gen;

        PoolRangeFn fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        uint32_t rows = g_pool.rows;
        int nt = g_pool.nthreads;
        pthread_mutex_unlock(&g_pool.mu);

        uint32_t r0 = (uint32_t)((uint64_t)rows * (uint64_t)tid / (uint64_t)nt);
        uint32_t r1 = (uint32_t)((uint64_t)rows * (uint64_t)(tid + 1) / (uint64_t)nt);
        if (r0 < r1) fn(ctx, r0, r1);

        pthread_mutex_lock(&g_pool.mu);
        if (--g_pool.active == 0) pthread_cond_signal(&g_pool.cv_done);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return NULL;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.nthreads = nt;
    for (int i = 1; i < nt; i++) {
        if (pthread_create(&g_pool.th[g_pool.started], NULL, pool_worker,
                           (void *)(intptr_t)i) != 0)
            fatal("gagal membuat thread pool");
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.active = g_pool.started;
    g_pool.gen++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)g_pool.nthreads);
    if (r1 > 0) fn(ctx, 0, r1);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.active > 0)
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    pthread_mutex_unlock(&g_pool.mu);
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.shutdown = 1;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++)
        pthread_join(g_pool.th[i], NULL);
    g_pool.started = 0;
    pthread_mutex_destroy(&g_pool.mu);
    pthread_cond_destroy(&g_pool.cv_start);
    pthread_cond_destroy(&g_pool.cv_done);
}
#endif

typedef struct {
    const Tensor *t;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} MvJob;

static void mv_range(void *arg, uint32_t r0, uint32_t r1) {
    MvJob *j = (MvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->y[r] = row_dot(j->t, r, j->ncol, j->x);
}

/* Jalur cepat Q4M (INT4, blok 32): dispatch dan offset baris di-hoist keluar
 * dari loop per-baris row_dot(). Stride baris tetap (ncol/32)*18 byte dan
 * jumlah blok tetap ncol/32 untuk semua baris tensor q4m_fast. */
typedef struct {
    const uint8_t *base;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
} MvFastJob;

static void mv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const MvFastJob *j = (const MvFastJob *)arg;
    if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++)
            j->y[r] = qnm_vec_dot_q4m_q8(j->base + (size_t)r * j->row_bytes,
                                         j->q8, j->skala, j->nb);
    } else {
        for (uint32_t r = r0; r < r1; r++)
            j->y[r] = qnm_vec_dot_q4m_q16(j->base + (size_t)r * j->row_bytes,
                                          j->q16, j->skala, j->nb);
    }
}

static MvFastJob mv_fast_job(const Tensor *t, float *y, uint32_t ncol) {
    MvFastJob j;
    j.base = tensor_data(t);
    j.y = y;
    j.row_bytes = (size_t)(ncol / 32u) * 18u;
    j.nb = ncol / 32u;
    j.q16 = g_act_q8 ? NULL : g_q16act.q;
    j.q8 = g_act_q8 ? g_q8act.q : NULL;
    j.skala = g_act_q8 ? g_q8act.skala : g_q16act.skala;
    return j;
}

static void matvec(const Tensor *t, const float *x, float *y,
                   uint32_t rows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(t, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        MvFastJob job = mv_fast_job(t, y, ncol);
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            mv_fast_range(&job, 0, rows);
        else
            pool_run(mv_fast_range, &job, rows);
        return;
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++)
            y[r] = row_dot(t, r, ncol, x);
        return;
    }

    MvJob job = { t, x, y, ncol };
    pool_run(mv_range, &job, rows);
}

typedef struct {
    const Tensor *q, *k, *v;
    const float  *x;
    float        *qy, *ky, *vy;
    uint32_t      qrows, krows, ncol;
} QkvJob;

static void qkv_range(void *arg, uint32_t r0, uint32_t r1) {
    QkvJob *j = (QkvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->qy[r] = row_dot(j->q, r, j->ncol, j->x);

    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    for (uint32_t r = kr0; r < kr1; r++) {
        j->ky[r] = row_dot(j->k, r, j->ncol, j->x);
        j->vy[r] = row_dot(j->v, r, j->ncol, j->x);
    }
}

typedef struct {
    const uint8_t *qb, *kb, *vb;
    float        *qy, *ky, *vy;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
    uint32_t      qrows, krows;
} QkvFastJob;

static void qkv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const QkvFastJob *j = (const QkvFastJob *)arg;
    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++)
            j->qy[r] = qnm_vec_dot_q4m_q8(j->qb + (size_t)r * j->row_bytes,
                                         j->q8, j->skala, j->nb);
        for (uint32_t r = kr0; r < kr1; r++) {
            j->ky[r] = qnm_vec_dot_q4m_q8(j->kb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            j->vy[r] = qnm_vec_dot_q4m_q8(j->vb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
        }
    } else {
        for (uint32_t r = r0; r < r1; r++)
            j->qy[r] = qnm_vec_dot_q4m_q16(j->qb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
        for (uint32_t r = kr0; r < kr1; r++) {
            j->ky[r] = qnm_vec_dot_q4m_q16(j->kb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            j->vy[r] = qnm_vec_dot_q4m_q16(j->vb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
        }
    }
}

static void matvec_qkv(const Tensor *q, const Tensor *k, const Tensor *v,
                       const float *x, float *qy, float *ky, float *vy,
                       uint32_t qrows, uint32_t krows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(q, ncol) && q4m_fast(k, ncol) &&
        q4m_fast(v, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        QkvFastJob job = { tensor_data(q), tensor_data(k), tensor_data(v),
                           qy, ky, vy,
                           (size_t)(ncol / 32u) * 18u, ncol / 32u,
                           g_act_q8 ? NULL : g_q16act.q,
                           g_act_q8 ? g_q8act.q : NULL,
                           g_act_q8 ? g_q8act.skala : g_q16act.skala,
                           qrows, krows };
        if (g_nthreads <= 1 || qrows < 128 || ncol < 64)
            qkv_fast_range(&job, 0, qrows);
        else
            pool_run(qkv_fast_range, &job, qrows);
        return;
    }
    if (!g_exact_mode &&
        (q4m_fast(q, ncol) || q4m_fast(k, ncol) || q4m_fast(v, ncol))) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || qrows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < qrows; r++)
            qy[r] = row_dot(q, r, ncol, x);
        for (uint32_t r = 0; r < krows; r++) {
            ky[r] = row_dot(k, r, ncol, x);
            vy[r] = row_dot(v, r, ncol, x);
        }
        return;
    }

    QkvJob job = { q, k, v, x, qy, ky, vy, qrows, krows, ncol };
    pool_run(qkv_range, &job, qrows);
}
typedef struct {
    const Tensor *gate, *up;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} GuJob;

static float silu_apply(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    float e = expf(x);
    return x * e / (1.0f + e);
}

static void gu_range(void *arg, uint32_t r0, uint32_t r1) {
    GuJob *j = (GuJob *)arg;
    for (uint32_t r = r0; r < r1; r++) {
        float g = row_dot(j->gate, r, j->ncol, j->x);
        float u = row_dot(j->up, r, j->ncol, j->x);
        j->y[r] = silu_apply(g) * u;
    }
}

typedef struct {
    const uint8_t *gb, *ub;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
} GuFastJob;

static void gu_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const GuFastJob *j = (const GuFastJob *)arg;
    if (g_act_q8) {
        for (uint32_t r = r0; r < r1; r++) {
            float gv = qnm_vec_dot_q4m_q8(j->gb + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            float uv = qnm_vec_dot_q4m_q8(j->ub + (size_t)r * j->row_bytes,
                                          j->q8, j->skala, j->nb);
            j->y[r] = silu_apply(gv) * uv;
        }
    } else {
        for (uint32_t r = r0; r < r1; r++) {
            float gv = qnm_vec_dot_q4m_q16(j->gb + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            float uv = qnm_vec_dot_q4m_q16(j->ub + (size_t)r * j->row_bytes,
                                           j->q16, j->skala, j->nb);
            j->y[r] = silu_apply(gv) * uv;
        }
    }
}

static void matvec_gate_up(const Tensor *gate, const Tensor *up,
                           const float *x, float *y,
                           uint32_t rows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(gate, ncol) && q4m_fast(up, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        GuFastJob job = { tensor_data(gate), tensor_data(up), y,
                          (size_t)(ncol / 32u) * 18u, ncol / 32u,
                          g_act_q8 ? NULL : g_q16act.q,
                          g_act_q8 ? g_q8act.q : NULL,
                          g_act_q8 ? g_q8act.skala : g_q16act.skala };
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            gu_fast_range(&job, 0, rows);
        else
            pool_run(gu_fast_range, &job, rows);
        return;
    }
    if (!g_exact_mode &&
        (q4m_fast(gate, ncol) || q4m_fast(up, ncol))) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++) {
            float g = row_dot(gate, r, ncol, x);
            float u = row_dot(up, r, ncol, x);
            y[r] = silu_apply(g) * u;
        }
        return;
    }

    GuJob job = { gate, up, x, y, ncol };
    pool_run(gu_range, &job, rows);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  BOBOT MODEL LFM3-1.7B + BUFFER FORWARD
 *
 *  Inventaris per layer (nama checkpoint resmi, 286 tensor total):
 *    operator_norm.weight, post_operator_norm.weight,
 *    ffn_norm.weight, post_ffn_norm.weight              (semua layer)
 *    conv: conv.conv.weight, conv.in_proj.weight, conv.out_proj.weight
 *    attn: self_attn.{q,k,v,o}_proj.weight,
 *          self_attn.{q,k}_norm.weight, self_attn.gate_proj.weight
 *    semua layer: feed_forward.{w1,w2,w3}.weight        (dense)
 *  Embedding tied: lm_head memakai model.embed_tokens.weight.
 *  Norm terakhir: model.embedding_norm.weight.
 * ═══════════════════════════════════════════════════════════════════════════ */
typedef struct {
    int     is_conv;
    int     is_sliding;
    float  *op_norm_w;
    float  *post_op_norm_w;   /* sandwich norm sesudah operator */
    float  *ffn_norm_w;
    float  *post_ffn_norm_w;  /* sandwich norm sesudah FFN */
    /* conv (depthwise, double-gated) */
    Tensor *conv_in, *conv_out;
    float  *conv_kernel;                    /* [H * K] hasil dequant INT8 */
    /* attention */
    Tensor *q, *k, *v, *o;
    Tensor *gate;                           /* self_attn.gate_proj (INT8) */
    float  *q_norm_w, *k_norm_w;
    /* feed-forward dense (semua layer) */
    Tensor *ff_w1, *ff_w3, *ff_w2;
} Layer;

static Layer g_layers[MAX_LAYERS];

static float *load_norm(const Tensor *t, int n, const char *label) {
    if ((int)tensor_nelem(t) != n)
        fatal("norm '%s' punya %llu elemen, seharusnya %d", label,
              (unsigned long long)tensor_nelem(t), n);
    if (t->mode != T_QNM || t->bits != 8)
        fatal("norm '%s' harus INT8 (mode qnm) dari konverter %s", label, LFM_MODEL_ID);
    float *v = xmalloc((size_t)n * sizeof(float));
    tensor_to_f32(t, v);
    return v;
}

static void validate_matrix(const Tensor *t, uint32_t rows, uint32_t cols,
                            const char *label) {
    if (t->ndim != 2 || t->dim[0] != rows || t->dim[1] != cols)
        fatal("bentuk '%s' tidak cocok: %llu x %llu, harus %u x %u",
              label,
              (unsigned long long)(t->ndim > 0 ? t->dim[0] : 0),
              (unsigned long long)(t->ndim > 1 ? t->dim[1] : 0),
              rows, cols);
}

static void require_bits(const Tensor *t, int bits, const char *label) {
    if (t->mode != T_QNM || t->bits != bits)
        fatal("tensor '%s' harus QnM %d-bit dari konverter %s", label, bits, LFM_MODEL_ID);
}

static Tensor *g_final_norm = NULL;
static float  *g_final_w = NULL;
static float  *g_emb_row = NULL;

static void weights_load(void) {
    if (g_cfg.n_layer > (int)(sizeof(g_layers) / sizeof(g_layers[0])))
        fatal("terlalu banyak layer: %d", g_cfg.n_layer);

    const int H = g_cfg.n_embd;
    const int HD = g_cfg.head_dim;

    g_embed = require_tensor("model.embed_tokens.weight");
    require_bits(g_embed, 4, "model.embed_tokens.weight");
    validate_matrix(g_embed, (uint32_t)g_cfg.n_vocab, (uint32_t)H,
                    "model.embed_tokens.weight");
    g_lm_head = g_embed;   /* tie_word_embeddings: tidak ada lm_head terpisah */

    g_final_norm = require_tensor("model.embedding_norm.weight");
    g_final_w = load_norm(g_final_norm, H, "model.embedding_norm.weight");

    int expected = 2;   /* embed_tokens + embedding_norm */

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        memset(L, 0, sizeof(*L));
        char nm[256];
        L->is_conv = g_cfg.layer_is_conv[l];
        L->is_sliding = g_cfg.layer_is_sliding[l];

        snprintf(nm, sizeof(nm), "model.layers.%d.operator_norm.weight", l);
        L->op_norm_w = load_norm(require_tensor(nm), H, nm);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_operator_norm.weight", l);
        L->post_op_norm_w = load_norm(require_tensor(nm), H, nm);
        snprintf(nm, sizeof(nm), "model.layers.%d.ffn_norm.weight", l);
        L->ffn_norm_w = load_norm(require_tensor(nm), H, nm);
        snprintf(nm, sizeof(nm), "model.layers.%d.post_ffn_norm.weight", l);
        L->post_ffn_norm_w = load_norm(require_tensor(nm), H, nm);
        expected += 4;

        if (L->is_conv) {
            snprintf(nm, sizeof(nm), "model.layers.%d.conv.conv.weight", l);
            Tensor *kw = require_tensor(nm);
            require_bits(kw, 8, nm);
            if (kw->ndim != 3 || kw->dim[0] != (uint64_t)H || kw->dim[1] != 1 ||
                kw->dim[2] != (uint64_t)g_cfg.conv_kernel)
                fatal("bentuk '%s' tidak cocok: harus [%d,1,%d]", nm, H, g_cfg.conv_kernel);
            L->conv_kernel = xmalloc((size_t)H * (size_t)g_cfg.conv_kernel * sizeof(float));
            tensor_to_f32(kw, L->conv_kernel);

            snprintf(nm, sizeof(nm), "model.layers.%d.conv.in_proj.weight", l);
            L->conv_in = require_tensor(nm);
            require_bits(L->conv_in, 4, nm);
            validate_matrix(L->conv_in, (uint32_t)(3 * H), (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.conv.out_proj.weight", l);
            L->conv_out = require_tensor(nm);
            require_bits(L->conv_out, 4, nm);
            validate_matrix(L->conv_out, (uint32_t)H, (uint32_t)H, nm);
            expected += 3;
        } else {
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
            L->q = require_tensor(nm);
            require_bits(L->q, 4, nm);
            validate_matrix(L->q, (uint32_t)g_cfg.q_dim, (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
            L->k = require_tensor(nm);
            require_bits(L->k, 4, nm);
            validate_matrix(L->k, (uint32_t)g_cfg.kv_dim, (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
            L->v = require_tensor(nm);
            require_bits(L->v, 4, nm);
            validate_matrix(L->v, (uint32_t)g_cfg.kv_dim, (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
            L->o = require_tensor(nm);
            require_bits(L->o, 4, nm);
            validate_matrix(L->o, (uint32_t)H, (uint32_t)g_cfg.q_dim, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
            L->q_norm_w = load_norm(require_tensor(nm), HD, nm);
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
            L->k_norm_w = load_norm(require_tensor(nm), HD, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.gate_proj.weight", l);
            L->gate = require_tensor(nm);
            require_bits(L->gate, 8, nm);
            validate_matrix(L->gate, (uint32_t)g_cfg.n_head, (uint32_t)H, nm);
            expected += 7;
        }

        /* MLP dense SGLU di SEMUA layer. */
        {
            snprintf(nm, sizeof(nm), "model.layers.%d.feed_forward.w1.weight", l);
            L->ff_w1 = require_tensor(nm);
            require_bits(L->ff_w1, 4, nm);
            validate_matrix(L->ff_w1, (uint32_t)g_cfg.n_ff, (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.feed_forward.w3.weight", l);
            L->ff_w3 = require_tensor(nm);
            require_bits(L->ff_w3, 4, nm);
            validate_matrix(L->ff_w3, (uint32_t)g_cfg.n_ff, (uint32_t)H, nm);

            snprintf(nm, sizeof(nm), "model.layers.%d.feed_forward.w2.weight", l);
            L->ff_w2 = require_tensor(nm);
            require_bits(L->ff_w2, 4, nm);
            validate_matrix(L->ff_w2, (uint32_t)H, (uint32_t)g_cfg.n_ff, nm);
            expected += 3;
        }
    }

    if (g_ntensors != expected)
        fatal("jumlah tensor .qnm %d tidak cocok inventaris %s (%d tensor)",
              g_ntensors, LFM_MODEL_ID, expected);
}

typedef struct {
    float *x, *normed, *proj;
    float *q, *k, *v, *attn;
    float *ff;          /* [n_ff] aktivasi FF */
    float *gate;        /* [n_head] logit gerbang attention per-head */
    float *logits;
    float *scores;
    float *k_cache, *v_cache;
    float *inv_f_full, *inv_f_sliding;    /* [head_dim/2] per tipe attention */
    float *rope_cos, *rope_sin;           /* [head_dim] untuk posisi berjalan */
    float *conv3;       /* [3H] keluaran conv.in_proj */
    float *convx;       /* [H] isian conv depthwise * gerbang C */
    float *conv_state;  /* [n_layer][H][K-1] nilai B*x dua token lalu */
} Run;

static Run g_run;

static void run_init(void) {
    int ne = g_cfg.n_embd;
    int hd = g_cfg.head_dim;
    int half = hd / 2;
    int states = g_cfg.conv_kernel - 1;

    g_run.x = xmalloc((size_t)ne * sizeof(float));
    g_run.normed = xmalloc((size_t)ne * sizeof(float));
    g_run.proj = xmalloc((size_t)ne * sizeof(float));
    g_run.q = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.k = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.v = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.attn = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.ff = xmalloc((size_t)g_cfg.n_ff * sizeof(float));
    g_run.gate = xmalloc((size_t)g_cfg.n_head * sizeof(float));
    g_run.logits = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_run.scores = xmalloc((size_t)g_cfg.n_ctx * sizeof(float));
    g_emb_row = xmalloc((size_t)ne * sizeof(float));

    size_t kv = (size_t)g_cfg.n_attn_layers * (size_t)g_cfg.n_ctx *
                (size_t)g_cfg.kv_dim;
    if (kv > SIZE_MAX / sizeof(float) / 2)
        fatal("KV cache terlalu besar untuk n_ctx=%d", g_cfg.n_ctx);
    g_run.k_cache = xmalloc((kv ? kv : 1) * sizeof(float));
    g_run.v_cache = xmalloc((kv ? kv : 1) * sizeof(float));

    g_run.conv3 = xmalloc((size_t)3 * (size_t)ne * sizeof(float));
    g_run.convx = xmalloc((size_t)ne * sizeof(float));
    g_run.conv_state = xcalloc((size_t)g_cfg.n_layer * (size_t)ne *
                               (size_t)(states > 0 ? states : 1), sizeof(float));

    g_run.inv_f_full = xmalloc((size_t)half * sizeof(float));
    g_run.inv_f_sliding = xmalloc((size_t)half * sizeof(float));
    g_run.rope_cos = xmalloc((size_t)hd * sizeof(float));
    g_run.rope_sin = xmalloc((size_t)hd * sizeof(float));
    /* full_attention: progresi atas head_dim penuh, hanya 32 entri pertama
     * tak-nol (partial_rotary_factor 0.5 -> 64 dimensi berotasi; sisanya
     * inv_freq 0 = identitas). sliding_attention: semua entri berotasi. */
    int n_rot = (int)(LFM_ROPE_PARTIAL_FULL * (double)hd);
    if (n_rot > hd) n_rot = hd;
    for (int i = 0; i < half; i++) {
        double expo = (double)(2 * i) / (double)hd;
        g_run.inv_f_full[i] = (2 * i < n_rot)
            ? (float)(1.0 / pow((double)g_cfg.rope_theta_full, expo)) : 0.0f;
        g_run.inv_f_sliding[i] = (float)(1.0 / pow((double)g_cfg.rope_theta_sliding,
                                                     expo));
    }
}

static void state_reset_conv(void) {
    if (!g_run.conv_state) return;
    int states = g_cfg.conv_kernel - 1;
    if (states < 1) return;
    memset(g_run.conv_state, 0,
           (size_t)g_cfg.n_layer * (size_t)g_cfg.n_embd * (size_t)states * sizeof(float));
}

/* cos/sin sepanjang head_dim dengan layout HF emb=cat(freqs,freqs):
 * pasangan (i, i+half) memakai sudut yang sama di kedua belahan;
 * inv_freq 0 (ekor parsial full_attention) memberi cos=1, sin=0. */
static void rope_prepare(int pos, int is_sliding) {
    int hd = g_cfg.head_dim;
    int half = hd / 2;
    const float *inv = is_sliding ? g_run.inv_f_sliding : g_run.inv_f_full;
    for (int i = 0; i < half; i++) {
        double a = (double)pos * (double)inv[i];
        float c = (float)cos(a);
        float s = (float)sin(a);
        g_run.rope_cos[i] = c;
        g_run.rope_sin[i] = s;
        g_run.rope_cos[i + half] = c;
        g_run.rope_sin[i + half] = s;
    }
}

/* RoPE setengah-putar: pasangan (i, i+half), v_out = v*cos + rotate_half(v)*sin. */
static void rope_apply(float *x, int nhead, int hd) {
    int half = hd / 2;
    for (int h = 0; h < nhead; h++) {
        float *v = x + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float a = v[i];
            float b = v[i + half];
            float c1 = g_run.rope_cos[i];
            float s1 = g_run.rope_sin[i];
            float c2 = g_run.rope_cos[i + half];
            float s2 = g_run.rope_sin[i + half];
            v[i] = a * c1 - b * s1;
            v[i + half] = b * c2 + a * s2;
        }
    }
}

static void rms_norm_w(float *out, const float *x, const float *w, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    double scale = 1.0 / sqrt(ss / (double)n + (double)g_cfg.eps);
    float sc = (float)scale;
    for (int i = 0; i < n; i++) out[i] = x[i] * sc * w[i];
}

static void rms_norm_head_w(float *v, const float *w, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
    float sc = (float)(1.0 / sqrt(ss / (double)n + (double)g_cfg.eps));
    for (int i = 0; i < n; i++) v[i] *= sc * w[i];
}

/* ── forward satu token (Lfm3ForCausalLM) ──────────────────────────────── */
static int g_trace = -1;
static void trace_log(const char *fmt, ...) {
    if (g_trace < 0) {
        const char *e = getenv("QNM_CHAT_TRACE");
        g_trace = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (!g_trace) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

static void dbg_step(const char *msg) {
    static int dbg = -1;
    if (dbg < 0) {
        const char *e = getenv("QNM_DBG");
        dbg = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (dbg) { fprintf(stderr, "[dbg] %s\n", msg); fflush(stderr); }
}

static float sigmoid_f(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

static void forward_token(int tok, int pos, int want_logits) {
    if (pos < 0 || pos >= g_cfg.n_ctx)
        fatal("posisi %d di luar konteks %d", pos, g_cfg.n_ctx);
    if (tok < 0 || tok >= g_cfg.n_vocab)
        fatal("id token %d di luar vocab %d", tok, g_cfg.n_vocab);

    trace_log("[trace] forward tok=%d pos=%d want_logits=%d\n", tok, pos, want_logits);
    const int ne = g_cfg.n_embd;
    const int nh = g_cfg.n_head;
    const int nkv = g_cfg.n_kv;
    const int nrep = nh / nkv;
    const int hd = g_cfg.head_dim;
    const int K = g_cfg.conv_kernel;

    tensor_row_f32(g_embed, (uint32_t)tok, (uint32_t)ne, g_run.x);

    /* RoPE disiapkan per layer attention di dalam loop (theta per tipe). */

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        if (l < 2 || l == g_cfg.n_layer - 1) { char _b[64]; snprintf(_b,sizeof(_b),"fwd: layer %d",l); dbg_step(_b); }

        /* operator: conv depthwise double-gated ATAU attention GQA */
        rms_norm_w(g_run.normed, g_run.x, L->op_norm_w, ne);
        if (L->is_conv) {
            matvec(L->conv_in, g_run.normed, g_run.conv3, (uint32_t)(3 * ne), (uint32_t)ne);
            const float *B = g_run.conv3;
            const float *C = g_run.conv3 + ne;
            const float *inp = g_run.conv3 + 2 * ne;
            float *ostate = g_run.conv_state + (size_t)l * (size_t)ne * (size_t)(K - 1);
            for (int c = 0; c < ne; c++) {
                float bx = B[c] * inp[c];
                float *st = ostate + (size_t)c * (size_t)(K - 1);
                float acc = 0.0f;
                for (int j = 0; j < K - 1; j++)
                    acc += L->conv_kernel[(size_t)c * (size_t)K + (size_t)j] * st[j];
                acc += L->conv_kernel[(size_t)c * (size_t)K + (size_t)(K - 1)] * bx;
                g_run.convx[c] = C[c] * acc;
                for (int j = 0; j < K - 2; j++) st[j] = st[j + 1];
                st[K - 2] = bx;
            }
            matvec(L->conv_out, g_run.convx, g_run.proj, (uint32_t)ne, (uint32_t)ne);
        } else {
            matvec_qkv(L->q, L->k, L->v, g_run.normed,
                       g_run.q, g_run.k, g_run.v,
                       (uint32_t)g_cfg.q_dim, (uint32_t)g_cfg.kv_dim, (uint32_t)ne);
            for (int h = 0; h < nh; h++)
                rms_norm_head_w(g_run.q + (size_t)h * hd, L->q_norm_w, hd);
            for (int h = 0; h < nkv; h++)
                rms_norm_head_w(g_run.k + (size_t)h * hd, L->k_norm_w, hd);
            rope_prepare(pos, L->is_sliding);
            rope_apply(g_run.q, nh, hd);
            rope_apply(g_run.k, nkv, hd);

            size_t slot_base = (size_t)g_cfg.layer_slot[l] * (size_t)g_cfg.n_ctx;
            memcpy(g_run.k_cache + (slot_base + (size_t)pos) * (size_t)g_cfg.kv_dim,
                   g_run.k, (size_t)g_cfg.kv_dim * sizeof(float));
            memcpy(g_run.v_cache + (slot_base + (size_t)pos) * (size_t)g_cfg.kv_dim,
                   g_run.v, (size_t)g_cfg.kv_dim * sizeof(float));

            /* sliding_attention: hanya 256 token terakhir (termasuk posisi
             * berjalan) yang boleh diperhatikan; full_attention: semua. */
            int t0 = 0;
            if (L->is_sliding && pos >= g_cfg.sliding_window)
                t0 = pos - g_cfg.sliding_window + 1;
            int count = pos + 1 - t0;
            for (int h = 0; h < nh; h++) {
                int kvh = h / nrep;
                const float *qh = g_run.q + (size_t)h * hd;
                for (int t = t0; t <= pos; t++) {
                    const float *kh = g_run.k_cache +
                        (slot_base + (size_t)t) * (size_t)g_cfg.kv_dim +
                        (size_t)kvh * hd;
                    g_run.scores[t - t0] = qnm_vec_dot(qh, kh, (size_t)hd) * g_cfg.attn_scale;
                }
                qnm_softmax(g_run.scores, (size_t)count);
                float *ah = g_run.attn + (size_t)h * hd;
                memset(ah, 0, (size_t)hd * sizeof(float));
                for (int t = t0; t <= pos; t++) {
                    const float *vh = g_run.v_cache +
                        (slot_base + (size_t)t) * (size_t)g_cfg.kv_dim +
                        (size_t)kvh * hd;
                    qnm_vec_axpy(vh, g_run.scores[t - t0], ah, (size_t)hd);
                }
            }
            /* Gerbang attention per-head: sigmoid(gate_proj(normed)) dari
             * hidden states yang sama dengan input q/k/v (sebelum RoPE). */
            matvec(L->gate, g_run.normed, g_run.gate,
                   (uint32_t)nh, (uint32_t)ne);
            for (int h = 0; h < nh; h++) {
                float gv = sigmoid_f(g_run.gate[h]);
                float *ah = g_run.attn + (size_t)h * hd;
                for (int d = 0; d < hd; d++) ah[d] *= gv;
            }
            matvec(L->o, g_run.attn, g_run.proj, (uint32_t)ne, (uint32_t)g_cfg.q_dim);
        }
        /* Sandwich norm: operator (attn/conv) dinormalisasi LAGI sebelum
         * residual (in-place aman: rms_norm_w menghitung jumlah kuadrat
         * dari buffer yang sama sebelum menulis elemen mana pun). */
        rms_norm_w(g_run.proj, g_run.proj, L->post_op_norm_w, ne);
        for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];

        /* Feed-forward: MLP dense SGLU di semua layer. */
        rms_norm_w(g_run.normed, g_run.x, L->ffn_norm_w, ne);
        matvec_gate_up(L->ff_w1, L->ff_w3, g_run.normed, g_run.ff,
                       (uint32_t)g_cfg.n_ff, (uint32_t)ne);
        matvec(L->ff_w2, g_run.ff, g_run.proj, (uint32_t)ne,
               (uint32_t)g_cfg.n_ff);
        /* Sandwich norm kedua: sesudah FFN, sebelum residual. */
        rms_norm_w(g_run.proj, g_run.proj, L->post_ffn_norm_w, ne);
        for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];

        if (g_hidden_dump)
            memcpy(g_hidden_dump + (size_t)l * (size_t)ne, g_run.x,
                   (size_t)ne * sizeof(float));
    }

    if (!want_logits) return;

    /* norm terakhir = embedding_norm; lm_head tied ke embed_tokens */
    rms_norm_w(g_run.normed, g_run.x, g_final_w, ne);
    matvec(g_lm_head, g_run.normed, g_run.logits,
           (uint32_t)g_cfg.n_vocab, (uint32_t)ne);
}


/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  SAMPLING
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    float    temp;
    int      top_k;
    float    top_p;
    float    rep_penalty;
    int      rep_window;
    uint64_t rng;
} Sampler;

static Sampler  g_sampler;
static float   *g_sample_buf = NULL;
static uint32_t *g_seen = NULL;
static uint32_t  g_seen_gen = 1;

static uint64_t rng_next(void) {
    uint64_t x = g_sampler.rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_sampler.rng = x;
    return x * 2685821657736338717ULL;
}

static double rng_unit(void) {
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float v; int id; } Cand;

static void heap_down(Cand *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1;
        int r = l + 1;
        int m = i;
        if (l < n && h[l].v < h[m].v) m = l;
        if (r < n && h[r].v < h[m].v) m = r;
        if (m == i) break;
        Cand t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

static int sampler_pick(const int *hist, size_t n_hist) {
    const int nv = g_cfg.n_vocab;
    float *L = g_sample_buf;
    memcpy(L, g_run.logits, (size_t)nv * sizeof(float));

    /* Jangan pernah memilih token kontrol yang tidak diinginkan. */
    for (int i = 0; i < g_n_pieces; i++) {
        if (g_disallow[i]) L[i] = -1e30f;
    }
    /* Token di luar tabel tokenizer (slot gambar/reserved 4B) tidak bisa
     * dicetak oleh tokenizer; blokir agar tidak pernah terpilih. */
    for (int i = g_n_pieces; i < nv; i++) L[i] = -1e30f;

    /* Repetition penalty (hanya token unik di jendela terakhir). */
    if (g_sampler.rep_penalty > 1.0f && g_sampler.rep_window > 0 && n_hist > 0) {
        g_seen_gen++;
        if (g_seen_gen == 0) {
            memset(g_seen, 0, (size_t)nv * sizeof(uint32_t));
            g_seen_gen = 1;
        }
        size_t start = n_hist > (size_t)g_sampler.rep_window
                     ? n_hist - (size_t)g_sampler.rep_window : 0;
        for (size_t i = start; i < n_hist; i++) {
            int id = hist[i];
            if (id < 0 || id >= nv) continue;
            if (g_seen[id] == g_seen_gen) continue;
            g_seen[id] = g_seen_gen;
            float v = L[id];
            if (v > 0.0f) L[id] = v / g_sampler.rep_penalty;
            else          L[id] = v * g_sampler.rep_penalty;
        }
    }

    for (int i = 0; i < nv; i++) if (isnan(L[i])) L[i] = -1e30f;

    /* Greedy. */
    if (g_sampler.temp <= 0.0f) {
        int best = 0;
        float bv = L[0];
        for (int i = 1; i < nv; i++) {
            if (L[i] > bv) { bv = L[i]; best = i; }
        }
        return best;
    }

    float invt = 1.0f / g_sampler.temp;
    for (int i = 0; i < nv; i++) L[i] *= invt;

    int k = g_sampler.top_k;
    if (k <= 0 || k > nv) k = nv;
    if (k > 4096) k = 4096; /* cukup untuk top-p praktis */
    if (k < 1) k = 1;

    Cand *heap = xmalloc((size_t)k * sizeof(Cand));
    for (int i = 0; i < k; i++) {
        heap[i].v = L[i];
        heap[i].id = i;
    }
    for (int i = k / 2 - 1; i >= 0; i--) heap_down(heap, k, i);

    for (int i = k; i < nv; i++) {
        if (L[i] > heap[0].v) {
            heap[0].v = L[i];
            heap[0].id = i;
            heap_down(heap, k, 0);
        }
    }

    Cand *desc = xmalloc((size_t)k * sizeof(Cand));
    int m = k;
    for (int i = 0; i < k; i++) {
        desc[k - 1 - i] = heap[0];
        heap[0] = heap[--m];
        if (m > 0) heap_down(heap, m, 0);
    }
    free(heap);

    double mx = desc[0].v;
    double sum = 0.0;
    for (int i = 0; i < k; i++) {
        double p = exp((double)desc[i].v - mx);
        desc[i].v = (float)p;
        sum += p;
    }
    if (sum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    int keep = k;
    if (g_sampler.top_p > 0.0f && g_sampler.top_p < 1.0f) {
        double target = (double)g_sampler.top_p * sum;
        double cum = 0.0;
        keep = 0;
        for (int i = 0; i < k; i++) {
            cum += desc[i].v;
            keep++;
            if (cum >= target) break;
        }
        if (keep < 1) keep = 1;
    }

    double cum = 0.0;
    for (int i = 0; i < keep; i++) cum += desc[i].v;
    if (cum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    double r = rng_unit() * cum;
    int pick = desc[keep - 1].id;
    for (int i = 0; i < keep; i++) {
        if (r < desc[i].v) { pick = desc[i].id; break; }
        r -= desc[i].v;
    }
    free(desc);
    return pick;
}

static void sampler_seed(int seed) {
    if (seed == 0) {
        seed = (int)(time(NULL) ^ (qnm_getpid() * 2654435761u));
        if (seed == 0) seed = 1;
    }
    g_sampler.rng = (uint64_t)(uint32_t)seed * 2862933555777941757ULL + 1;
    for (int i = 0; i < 8; i++) rng_next();
}

static void sampler_init(int seed) {
    g_sample_buf = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_seen = xcalloc((size_t)g_cfg.n_vocab, sizeof(uint32_t));
    sampler_seed(seed);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  RIWAYAT CHAT + GENERASI
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    IdVec   hist;
    size_t *turn_start;
    size_t  n_turn, cap_turn;
    int     n_past;
} Chat;

static Chat g_chat;
static char *g_system = NULL;

static void chat_reset(void) {
    g_chat.hist.n = 0;
    idvec_push(&g_chat.hist, g_cfg.bos);
    g_chat.n_turn = 0;
    g_chat.n_past = 0;
    state_reset_conv();
}

static void chat_turn_record(size_t start) {
    if (g_chat.n_turn == g_chat.cap_turn) {
        g_chat.cap_turn = g_chat.cap_turn ? g_chat.cap_turn * 2 : 16;
        g_chat.turn_start = xrealloc(g_chat.turn_start,
                                     g_chat.cap_turn * sizeof(size_t));
    }
    g_chat.turn_start[g_chat.n_turn++] = start;
}

/* Buang giliran user+asisten paling lama; pertahankan BOS. */
static int chat_drop_oldest(void) {
    Chat *c = &g_chat;
    if (c->n_turn == 0) return 0;

    if (c->n_turn == 1) {
        c->hist.n = c->turn_start[0];
        c->n_turn = 0;
        c->n_past = 0;
        return 1;
    }

    size_t drop = c->turn_start[1];
    if (drop > c->hist.n) drop = c->hist.n;
    size_t keep = c->hist.n - drop;
    memmove(c->hist.v + 1, c->hist.v + drop, keep * sizeof(int));
    c->hist.n = 1 + keep;

    size_t shift = drop - 1;
    for (size_t i = 0; i + 1 < c->n_turn; i++)
        c->turn_start[i] = c->turn_start[i + 1] - shift;
    c->n_turn--;
    c->n_past = 0;
    return 1;
}

static int chat_append_user(const char *user, int max_new, int verbose) {
    Chat *c = &g_chat;
    int first = (c->n_turn == 0);

    const char *ut = user;
    size_t un = strlen(user);
    trim_range(user, un, &ut, &un);

    StrBuf sb;
    sb_init(&sb);
    /* Template LFM3 (ChatML): BOS sudah ada di hist dari chat_reset;
     * prompt generasi "<|im_start|>assistant\n<think>" (enable_thinking). */
    if (first && g_system && *g_system) {
        sb_append(&sb, "<|im_start|>system\n");
        sb_append(&sb, g_system);
        sb_append(&sb, "<|im_end|>\n");
    }
    sb_append(&sb, "<|im_start|>user\n");
    sb_append_n(&sb, ut, un);
    sb_append(&sb, "<|im_end|>\n<|im_start|>assistant\n<think>");

    dbg_step("prefill: tokenize start");
    trace_log("[trace] tokenize start (len=%zu)\n", sb.n);
    IdVec tv;
    idvec_init(&tv);
    tokenize_text(sb.s ? sb.s : "", sb.n, &tv);
    sb_free(&sb);
    trace_log("[trace] tokenize done (n=%zu)\n", tv.n);
    dbg_step("prefill: tokenize done");

    /* Tanpa batas (-n 0), sisakan hanya ruang untuk penutup giliran. */
    int reserve = max_new > 0 ? max_new + 8 : 8;
    if (reserve > g_cfg.n_ctx / 2) reserve = g_cfg.n_ctx / 2;
    while ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx &&
           c->n_turn > 0) {
        if (verbose)
            engine_logf("[konteks] memangkas giliran lama\n");
        chat_drop_oldest();
    }

    if ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx) {
        engine_logf("qnm_chat: pesan terlalu panjang untuk konteks %d "
                    "(butuh %zu token + ruang jawaban %d)\n",
                g_cfg.n_ctx, c->hist.n + tv.n, reserve);
        idvec_free(&tv);
        return 0;
    }

    size_t start = c->hist.n;
    for (size_t i = 0; i < tv.n; i++) idvec_push(&c->hist, tv.v[i]);
    idvec_free(&tv);
    chat_turn_record(start);

    size_t pstart = (size_t)c->n_past;
    if (pstart > c->hist.n) pstart = 0;
    if (pstart == 0) state_reset_conv();   /* replay dari nol: conv state ikut nol */
    dbg_step("prefill: forward loop start");
    for (size_t i = pstart; i < c->hist.n; i++) {
        if (i == pstart) dbg_step("prefill: first forward");
        forward_token(c->hist.v[i], (int)i,
                      i + 1 == c->hist.n);
    }
    dbg_step("prefill: forward loop done");
    c->n_past = (int)c->hist.n;
    return 1;
}

static void chat_finish_turn(void) {
    Chat *c = &g_chat;
    if (c->hist.n == 0 || c->hist.v[c->hist.n - 1] != g_end_turn_id) {
        if (c->n_past >= g_cfg.n_ctx) return;
        forward_token(g_end_turn_id, c->n_past, 0);
        idvec_push(&c->hist, g_end_turn_id);
        c->n_past++;
    }
    for (int i = 0; i < g_n_nl; i++) {
        if (c->n_past >= g_cfg.n_ctx) break;
        forward_token(g_nl_ids[i], c->n_past, 0);
        idvec_push(&c->hist, g_nl_ids[i]);
        c->n_past++;
    }
}

/* Ringkasan kecepatan generasi; selalu tampil di bawah jawaban. */
static void print_gen_stats(int produced, double dt, int verbose,
                            int stopped, int context_full, int max_new,
                            int n_past) {
    double rate = dt > 0.0 ? (double)produced / dt : 0.0;
    engine_logf("[statistik] %d token, %.2f token/detik, %.3f s",
                produced, rate, dt);
    if (verbose) {
        const char *reason = stopped ? "EOS"
                           : context_full ? "konteks"
                           : max_new > 0 ? "-n" : "selesai";
        engine_logf(", stop=%d, alasan=%s, pos=%d/%d",
                    stopped, reason, n_past, g_cfg.n_ctx);
    }
    engine_logf("\n");
}

static void chat_generate(int max_new, int verbose, qnm_engine_stats *stats) {
    Chat *c = &g_chat;
    double t0 = now_sec();
    int produced = 0;
    int stopped = 0;
    int context_full = 0;
    int cancelled = 0;
    int limit = max_new > 0 ? max_new : INT_MAX;
    dbg_step("chat_generate: start");

    for (;;) {
        if (g_cancel_req) { cancelled = 1; break; }
        if (c->n_past >= g_cfg.n_ctx) {
            context_full = 1;
            break;
        }
        if (produced >= limit) break;

        dbg_step("chat_generate: sampling");
        int tok = sampler_pick(c->hist.v, c->hist.n);
        dbg_step("chat_generate: sampled");
        if (g_stop_flag[tok]) {
            forward_token(tok, c->n_past, 0);
            idvec_push(&c->hist, tok);
            c->n_past++;
            stopped = 1;
            produced++;
            break;
        }

        print_token(tok);
        if (!g_token_cb && (g_stream || isatty(1))) fflush(stdout);

        /* Maju hanya jika masih ada ruang untuk satu token berikutnya. */
        int need = (produced + 1 < limit) &&
                   (c->n_past + 1 < g_cfg.n_ctx);
        dbg_step("chat_generate: forward");
        forward_token(tok, c->n_past, need);
        dbg_step("chat_generate: forward done");
        idvec_push(&c->hist, tok);
        c->n_past++;
        produced++;
        if (!need) {
            if (produced < limit) context_full = 1;
            break;
        }
    }

    double t1 = now_sec();
    chat_finish_turn();
    if (!g_token_cb) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (context_full)
        engine_logf("qnm_chat: batas konteks %d tercapai; "
                    "jawaban dihentikan.\n", g_cfg.n_ctx);

    print_gen_stats(produced, t1 - t0, verbose, stopped, context_full,
                    max_new, c->n_past);

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->tokens = produced;
        stats->seconds = t1 - t0;
        stats->tokens_per_second = t1 > t0 ? (double)produced / (t1 - t0) : 0.0;
        stats->stop_reason = cancelled ? QNM_STOP_CANCEL
                           : stopped ? QNM_STOP_EOS
                           : context_full ? QNM_STOP_CONTEXT
                           : QNM_STOP_LIMIT;
        stats->n_past = c->n_past;
        stats->context_size = g_cfg.n_ctx;
    }
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  CLI
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    const char *model_path;
    const char *prompt;
    const char *system;
    int   max_new;
    int   ctx;
    int   threads;
    int   top_k;
    int   rep_window;
    int   seed;
    float temp;
    float top_p;
    float rep_penalty;
    int   verbose;
    int   stream;              /* --stream: stdout langsung per token */
    int   has_prompt;
} Args;

static void usage(FILE *f, const char *prog) {
    fprintf(f,
"qnm_chat %s — chat LiquidAI/LFM3-1.7B murni C dari berkas .qnm (CPU)\n"
"\n"
"HANYA untuk berkas .qnm hasil konverter quant4acaknvidia.py terbaru\n"
"untuk model %s.\n"
"\n"
"Pemakaian:\n"
"  %s <model.qnm | direktori> [opsi]\n"
"\n"
"Mode:\n"
"  (tanpa -p)              mode chat interaktif\n"
"  -p, --prompt TEKS       jawab satu pertanyaan lalu keluar\n"
"\n"
"Sampling (default mengikuti generation_config resmi):\n"
"  -n, --max-new N         maksimum token jawaban (default 32000;\n"
"                          tetap dibatasi oleh konteks model)\n"
"  -t, --temp F            temperatur; 0 = greedy (default 0.1)\n"
"  --top-k N               top-k (default 50)\n"
"  --top-p F               nucleus (default 1.0 = tanpa batas)\n"
"  --rep-penalty F         repetition penalty sampler (default 1.1)\n"
"  --rep-window N          jendela repetition penalty (default 256)\n"
"  --seed N                seed RNG (default 42; 0 = acak)\n"
"\n"
"Lainnya:\n"
"  -s, --system TEKS       system prompt (default: Bahasa Indonesia)\n"
"  --ctx N                 ukuran konteks (default 4096, maks 262144)\n"
"  --threads N             jumlah thread matriks (default otomatis)\n"
"  --stream                flush stdout setiap token (untuk streaming UI)\n"
"  -v, --verbose           info tambahan ke stderr\n"
"  -h, --help              bantuan ini\n"
"\n"
"Lingkungan:\n"
"  QNM_CHAT_EXACT=1        dot Q4M x FP32 presisi penuh (lebih lambat)\n"
"  QNM_CHAT_NO_POPULATE=1  matikan prefault mmap untuk model > RAM\n"
"\n"
"Contoh:\n"
"  %s /data/LFM3-1.7B-qnm/model.qnm\n"
"  %s /data/LFM3-1.7B-qnm -p \"Jelaskan fotosintesis singkat.\"\n"
"  %s /data/LFM3-1.7B-qnm -p \"Halo\" -t 0.1 --top-k 50\n",
    QNM_CHAT_VERSION, LFM_MODEL_ID, prog, prog, prog, prog);
}


static const char *arg_value(int argc, char **argv, int *i,
                             const char *opt, const char *prog) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "qnm_chat: opsi '%s' butuh nilai\n", opt);
        usage(stderr, prog);
        exit(1);
    }
    return argv[++(*i)];
}

static void args_parse(int argc, char **argv, Args *a) {
    memset(a, 0, sizeof(*a));
    a->max_new = 32000;
    a->ctx = 4096;
    a->threads = 0;
    a->top_k = 50;   /* generation_config resmi */
    a->top_p = 1.0f;
    a->temp = 0.10f;
    a->rep_penalty = 1.1f;   /* generation_config resmi LFM3-1.7B */
    a->rep_window = 256;
    a->seed = 42;
    a->system = "Selalu jawab dan berikan respons dalam Bahasa Indonesia.";

    if (argc < 2) { usage(stderr, argv[0]); exit(1); }
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        usage(stdout, argv[0]);
        exit(0);
    }
    if (argv[1][0] == '-') {
        fprintf(stderr, "qnm_chat: argumen pertama harus berkas .qnm "
                        "atau direktori model\n");
        usage(stderr, argv[0]);
        exit(1);
    }
    a->model_path = argv[1];

    for (int i = 2; i < argc; i++) {
        const char *o = argv[i];
        if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            usage(stdout, argv[0]);
            exit(0);
        } else if (!strcmp(o, "-p") || !strcmp(o, "--prompt")) {
            a->prompt = arg_value(argc, argv, &i, o, argv[0]);
            a->has_prompt = 1;
        } else if (!strcmp(o, "-s") || !strcmp(o, "--system")) {
            a->system = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "-n") || !strcmp(o, "--max-new")) {
            a->max_new = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "-t") || !strcmp(o, "--temp")) {
            a->temp = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-k")) {
            a->top_k = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-p")) {
            a->top_p = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-penalty")) {
            a->rep_penalty = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-window")) {
            a->rep_window = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--seed")) {
            a->seed = (int)strtol(arg_value(argc, argv, &i, o, argv[0]), NULL, 10);
        } else if (!strcmp(o, "--ctx")) {
            a->ctx = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--threads")) {
            a->threads = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "-v") || !strcmp(o, "--verbose")) {
            a->verbose = 1;
        } else if (!strcmp(o, "--stream")) {
            a->stream = 1;
        } else {
            fprintf(stderr, "qnm_chat: opsi tidak dikenal '%s'\n", o);
            usage(stderr, argv[0]);
            exit(1);
        }
    }

    if (a->max_new < 0) a->max_new = 0;
    if (a->temp < 0.0f) a->temp = 0.0f;
    if (a->top_p < 0.0f) a->top_p = 0.0f;
    if (a->top_p > 1.0f) a->top_p = 1.0f;
    if (a->rep_penalty < 1.0f) a->rep_penalty = 1.0f;
    if (a->threads < 0) a->threads = 0;
    if (a->threads > MAX_THREADS) a->threads = MAX_THREADS;
}

static void set_default_threads(int user_threads) {
    if (user_threads > 0) {
        g_nthreads = user_threads;
        return;
    }
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    long n = (long)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (n < 1) n = 1;
    /* Model ~1,7B ini biasanya paling cepat di sekitar 10 thread; lebih
     * dari itu bandwidth memori justru menjadi hambatan. */
    if (n > 10) n = 10;
    g_nthreads = (int)n;
}

static void print_info(const Args *a) {
    int nspec = 0;
    for (int i = 0; i < g_n_pieces; i++) if (g_is_special[i]) nspec++;

    char batas[64];
    if (a->max_new > 0)
        snprintf(batas, sizeof(batas), "%d token", a->max_new);
    else
        snprintf(batas, sizeof(batas), "tanpa batas (EOS/konteks)");

    int n_q4 = 0, n_q8 = 0, n_raw = 0;
    for (int i = 0; i < g_ntensors; i++) {
        if (g_tensors[i].mode == T_QNM && g_tensors[i].bits == 4) n_q4++;
        else if (g_tensors[i].mode == T_QNM) n_q8++;
        else n_raw++;
    }

    fprintf(stderr,
        "qnm_chat %s — %s CPU-only\n"
        "  model   : %s\n"
        "  layer   : %d (conv %d + full_attention %d + sliding_attention %d), hidden %d, head %d/%d, head_dim %d\n"
        "  ff      : dense intermediate %d (semua layer), sandwich norm\n"
        "  vocab   : %d, ctx %d/%d, eps %.1e, rope theta full %.0f / sliding %.0f (jendela %d)\n"
        "  compute : Q4M x %s (tensor: %d INT4, %d INT8, %d raw)\n"
        "  tokenizer: BPE ByteLevel, %d token, %d special\n"
        "  jawaban : %s\n"
        "  threads : %d, temp %.2f, top-k %d, top-p %.2f, rep %.2f\n",
        QNM_CHAT_VERSION, LFM_MODEL_ID, a->model_path,
        g_cfg.n_layer, g_cfg.n_layer - g_cfg.n_attn_layers,
        g_cfg.n_attn_layers - g_cfg.n_sliding_layers, g_cfg.n_sliding_layers,
        g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv, g_cfg.head_dim,
        g_cfg.n_ff,
        g_cfg.n_vocab, g_cfg.n_ctx, g_cfg.ctx_max, g_cfg.eps,
        g_cfg.rope_theta_full, g_cfg.rope_theta_sliding, g_cfg.sliding_window,
        g_exact_mode ? "FP32 (exact)" : (g_act_q8 ? "Q8 integer" : "Q16 integer"),
        n_q4, n_q8, n_raw,
        g_n_pieces, nspec,
        batas,
        g_nthreads, g_sampler.temp, g_sampler.top_k,
        g_sampler.top_p, g_sampler.rep_penalty);
}


static int handle_command(const char *line) {
    if (!strcmp(line, "/quit") || !strcmp(line, "/exit") ||
        !strcmp(line, "/keluar")) {
        return 1;
    }
    if (!strcmp(line, "/help") || !strcmp(line, "/bantuan")) {
        printf("Perintah: /reset, /system TEKS, /temp F, /topk N, "
               "/topp F, /penalty F, /help, /quit\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/reset") || !strcmp(line, "/new")) {
        chat_reset();
        printf("Percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/system ", 8)) {
        free(g_system);
        const char *s = line + 8;
        while (*s == ' ') s++;
        g_system = *s ? xstrdup(s) : NULL;
        chat_reset();
        printf("System prompt diperbarui; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/system")) {
        free(g_system);
        g_system = NULL;
        chat_reset();
        printf("System prompt dihapus; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/temp ", 6)) {
        g_sampler.temp = (float)atof(line + 6);
        if (g_sampler.temp < 0.0f) g_sampler.temp = 0.0f;
        printf("temp = %.3f\n", g_sampler.temp);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topk ", 6)) {
        g_sampler.top_k = atoi(line + 6);
        printf("top-k = %d\n", g_sampler.top_k);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topp ", 6)) {
        g_sampler.top_p = (float)atof(line + 6);
        if (g_sampler.top_p < 0.0f) g_sampler.top_p = 0.0f;
        if (g_sampler.top_p > 1.0f) g_sampler.top_p = 1.0f;
        printf("top-p = %.3f\n", g_sampler.top_p);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/penalty ", 9)) {
        g_sampler.rep_penalty = (float)atof(line + 9);
        if (g_sampler.rep_penalty < 1.0f) g_sampler.rep_penalty = 1.0f;
        printf("repetition penalty = %.3f\n", g_sampler.rep_penalty);
        fflush(stdout);
        return 0;
    }
    printf("Perintah tidak dikenal. Ketik /help.\n");
    fflush(stdout);
    return 0;
}

static void do_oneshot(const Args *a) {
    if (!a->has_prompt) fatal("mode one-shot membutuhkan --prompt");
    if (!chat_append_user(a->prompt, a->max_new, a->verbose))
        exit(1);
    printf("AI: ");
    fflush(stdout);
    chat_generate(a->max_new, a->verbose, NULL);
}

static void do_interactive(const Args *a) {
    int tty = isatty(STDIN_FILENO);

    if (tty) {
        fprintf(stderr, "Ketik /help untuk bantuan, /quit untuk keluar.\n");
    }

    char *line = NULL;
    size_t cap = 0;
    for (;;) {
        if (tty) {
            printf("Pengguna: ");
            fflush(stdout);
        }
#ifdef _WIN32
        ssize_t n = witi_getline(&line, &cap, stdin);
#else
        ssize_t n = getline(&line, &cap, stdin);
#endif
        if (n < 0) break;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
            line[--n] = 0;

        if (tty && n > 0 && line[0] == '/') {
            if (handle_command(line)) break;
            continue;
        }
        if (n == 0) continue;

        if (!chat_append_user(line, a->max_new, a->verbose))
            continue;

        printf("AI: ");
        fflush(stdout);
        chat_generate(a->max_new, a->verbose, NULL);
    }
    free(line);
    if (tty && !feof(stdin)) fputc('\n', stderr);
}

/* Terima berkas .qnm langsung atau direktori yang berisi model.qnm. */
static char *resolve_model_path(const char *arg) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(arg);
    if (attr == INVALID_FILE_ATTRIBUTES)
        fatal("tidak bisa membuka '%s' (Win32 error %lu)",
              arg, (unsigned long)GetLastError());

    if (attr & FILE_ATTRIBUTE_DIRECTORY) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s\\model.qnm", arg);
        DWORD pattr = GetFileAttributesA(path);
        if (pattr == INVALID_FILE_ATTRIBUTES || (pattr & FILE_ATTRIBUTE_DIRECTORY))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }
    return xstrdup(arg);
#else
    struct stat st;
    if (stat(arg, &st) != 0)
        fatal("tidak bisa membuka '%s': %s", arg, strerror(errno));

    if (S_ISREG(st.st_mode))
        return xstrdup(arg);

    if (S_ISDIR(st.st_mode)) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/model.qnm", arg);
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }

    fatal("'%s' bukan berkas .qnm atau direktori model", arg);
    return NULL;
#endif
}

/* ════════════════════════════════════════════════════════════════════════
 *  API DLL — dipakai WinUI 3 melalui P/Invoke
 * ════════════════════════════════════════════════════════════════════════ */

static void engine_copy_err(char *err, int err_cap) {
    if (err && err_cap > 0)
        snprintf(err, (size_t)err_cap, "%s", g_engine_err);
}

static void engine_free_runtime(void) {
    pool_shutdown();

    for (int l = 0; l < g_cfg.n_layer && l < MAX_LAYERS; l++) {
        free(g_layers[l].op_norm_w);
        free(g_layers[l].post_op_norm_w);
        free(g_layers[l].ffn_norm_w);
        free(g_layers[l].post_ffn_norm_w);
        free(g_layers[l].q_norm_w);
        free(g_layers[l].k_norm_w);
        free(g_layers[l].conv_kernel);
        g_layers[l].op_norm_w = g_layers[l].post_op_norm_w = NULL;
        g_layers[l].ffn_norm_w = g_layers[l].post_ffn_norm_w = NULL;
        g_layers[l].q_norm_w = g_layers[l].k_norm_w = NULL;
        g_layers[l].conv_kernel = NULL;
    }
    free(g_final_w);  g_final_w = NULL;
    free(g_emb_row);  g_emb_row = NULL;

    free(g_run.x);        free(g_run.normed);   free(g_run.proj);
    free(g_run.q);        free(g_run.k);        free(g_run.v);
    free(g_run.attn);     free(g_run.ff);       free(g_run.gate);
    free(g_run.logits);   free(g_run.scores);
    free(g_run.k_cache);  free(g_run.v_cache);
    free(g_run.conv3);    free(g_run.convx);    free(g_run.conv_state);
    free(g_run.inv_f_full); free(g_run.inv_f_sliding);
    free(g_run.rope_cos); free(g_run.rope_sin);
    memset(&g_run, 0, sizeof(g_run));

    q16_free();
    q8_free();
    free(g_sample_buf); g_sample_buf = NULL;
    free(g_seen);       g_seen = NULL;

    idvec_free(&g_chat.hist);
    free(g_chat.turn_start);
    g_chat.turn_start = NULL;
    g_chat.n_turn = g_chat.cap_turn = 0;
    g_chat.n_past = 0;

    free(g_system); g_system = NULL;

    if (g_pieces) {
        for (int i = 0; i < g_n_pieces; i++) free(g_pieces[i].s);
    }
    free(g_pieces);     g_pieces = NULL;  g_n_pieces = 0;
    free(g_vocab_hash.ents); g_vocab_hash.ents = NULL;
    free(g_merge_hash.ents); g_merge_hash.ents = NULL;
    free(g_is_special); g_is_special = NULL;
    free(g_stop_flag);  g_stop_flag = NULL;
    free(g_disallow);   g_disallow = NULL;
    free(g_added_s);    g_added_s = NULL;
    free(g_added_len);  g_added_len = NULL;
    free(g_added_id);   g_added_id = NULL;
    g_n_added = 0;

    g_ntensors = 0;

    qnm_mmap_tutup(&g_model.mm);
    memset(&g_model, 0, sizeof(g_model));

    g_token_cb = NULL;
    g_token_ud = NULL;
    g_engine_ready = 0;
}


int QNM_CALL qnm_engine_init(const qnm_engine_options *o,
                             char *err, int err_cap) {
    if (!o || !o->model_path || !*o->model_path) {
        engine_set_err("model_path wajib diisi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (g_engine_ready) {
        engine_set_err("engine sudah diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }

    g_engine_err[0] = 0;
    g_engine_info[0] = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        engine_free_runtime();
        engine_copy_err(err, err_cap);
        return -1;
    }

    set_default_threads(o->threads > MAX_THREADS ? MAX_THREADS : o->threads);
    pool_init(g_nthreads);

    model_load(o->model_path);
    config_load((const char *)g_model.config, g_model.config_n, o->ctx);
    tokenizer_load(g_model.tok_json, g_model.tok_json_n);
    weights_load();
    run_init();

    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    {
        unsigned int seed = o->seed ? o->seed : (unsigned int)time(NULL);
        sampler_init((int)seed);
    }

    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    g_system = (o->system && *o->system) ? xstrdup(o->system) : NULL;
    chat_reset();

    snprintf(g_engine_info, sizeof(g_engine_info),
             "%s layers=%d dim=%d heads=%d kv=%d vocab=%d ctx=%d attn=%d sliding=%d threads=%d",
             LFM_MODEL_ID, g_cfg.n_layer, g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv,
             g_cfg.n_vocab, g_cfg.n_ctx, g_cfg.n_attn_layers, g_cfg.n_sliding_layers,
             g_nthreads);

    g_engine_ready = 1;
    g_engine_guard = 0;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_shutdown(void) {
    if (!g_engine_ready && !g_model.mm.ok) return;
    g_cancel_req = 1;
    engine_free_runtime();
}

int QNM_CALL qnm_engine_generate(const char *prompt_utf8, int max_new,
                                 qnm_token_cb on_token, void *user,
                                 qnm_engine_stats *stats,
                                 char *err, int err_cap) {
    if (!g_engine_ready) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (!prompt_utf8) {
        engine_set_err("prompt tidak boleh NULL");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (stats) memset(stats, 0, sizeof(*stats));

    g_engine_err[0] = 0;
    g_token_cb = on_token;
    g_token_ud = user;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    if (!chat_append_user(prompt_utf8, max_new, 0)) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        engine_set_err("prompt terlalu panjang untuk ukuran konteks");
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    chat_generate(max_new, 0, stats);

    g_engine_guard = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_cancel(void) {
    g_cancel_req = 1;
}

void QNM_CALL qnm_engine_reset(void) {
    if (!g_engine_ready) return;
    g_cancel_req = 0;
    chat_reset();
}

int QNM_CALL qnm_engine_set_options(const qnm_engine_options *o,
                                    char *err, int err_cap) {
    if (!g_engine_ready || !o) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    if (o->system) {
        free(g_system);
        g_system = *o->system ? xstrdup(o->system) : NULL;
    }
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_set_log_callback(qnm_log_cb cb, void *user) {
    g_log_cb = cb;
    g_log_ud = user;
}

const char *QNM_CALL qnm_engine_info(void) {
    return g_engine_info;
}

#ifndef QNM_NO_MAIN
/* Keluaran tokenizer sudah UTF-8. Paksa konsol Windows membaca UTF-8 juga,
 * supaya karakter non-ASCII bukan digit tidak berubah jadi mojibake CP437. */
static void setup_console_utf8(void) {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
}

/* Banner aplikasi: lisensi + status awal (ditampilkan saat aplikasi dijalankan). */
static void print_banner(const char *model_upper) {
    printf("SYSTEM CHAT INTERFACE RIIL AKTIF UNTUK (Model: %s) QNM 4BIT WITI AI POKDARTIK\n",
           model_upper);
    printf("Hak Cipta (c) 2026 oleh Tim Riset Independent Rekayasa AI POKDARTIK\n");
    printf("Perangkat lunak inti ini dilisensikan khusus untuk penggunaan NON-KOMERSIAL,\n");
    printf("pendidikan, riset, dan peninjauan ilmiah (peer-review). Pengguna diizinkan\n");
    printf("untuk mengunduh, menjalankan, dan membagikan kode ini dengan tetap mencantumkan\n");
    printf("kredit/atribusi kepada POKDARTIK. Dilarang keras menggunakannya untuk tujuan komersial.\n");
}

int main(int argc, char **argv) {
    setup_console_utf8();
    Args args;
    args_parse(argc, argv, &args);
    g_stream = args.stream;

    const char *exact = getenv("QNM_CHAT_EXACT");
    g_exact_mode = exact && *exact && strcmp(exact, "0") != 0;
    const char *act = getenv("QNM_CHAT_ACT");
    g_act_q8 = act && !strcmp(act, "q8");

    char *model_path = resolve_model_path(args.model_path);
    args.model_path = model_path;

    set_default_threads(args.threads);
    pool_init(g_nthreads);

    /* Muat container .qnm lebih dulu: config + tokenizer ada di metadata. */
    model_load(model_path);
    config_load((const char *)g_model.config, g_model.config_n, args.ctx);
    print_banner(g_model_type);
    tokenizer_load(g_model.tok_json, g_model.tok_json_n);

    weights_load();
    run_init();

    g_sampler.temp = args.temp;
    g_sampler.top_k = args.top_k;
    g_sampler.top_p = args.top_p;
    g_sampler.rep_penalty = args.rep_penalty;
    g_sampler.rep_window = args.rep_window;
    sampler_init(args.seed);

    g_system = args.system && *args.system ? xstrdup(args.system) : NULL;
    chat_reset();

    if (args.verbose || isatty(STDERR_FILENO)) print_info(&args);

    if (args.has_prompt) {
        do_oneshot(&args);
    } else {
        do_interactive(&args);
    }

    return 0;
}
#endif /* QNM_NO_MAIN */