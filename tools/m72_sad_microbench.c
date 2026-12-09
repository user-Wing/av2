/* Windows one-thread kernel diagnostic. Link the same source with on/off
 * prediction+common archives. Define M72_OLD_PATH=1 for the pre-M72 caller. */
#include <windows.h>
#include <inttypes.h>
#include <stdio.h>
#include "inter_prediction.h"

#ifndef M72_OLD_PATH
#define M72_OLD_PATH 0
#endif
static uint64_t ticks(FILETIME t) { return (uint64_t)t.dwHighDateTime << 32 | t.dwLowDateTime; }

static SvtAv2Error full_odd(const SvtAv2FrameBuffer *src, const SvtAv2FrameBuffer *ref,
    const SvtAv2BlockView *b, SvtAv2EighthPelMotionVector mv, uint64_t limit, uint64_t* cost) {
    uint16_t pred[64 * 64];
    SvtAv2Error err = svt_av2_inter_predict_eighth_sharp(ref, 0, b, mv, pred, b->w);
    if (err != SVT_AV2_ERROR_NONE) return err;
    const uint32_t step = src->bit_depth > 8u ? 2u : 1u;
    uint64_t total = 0;
    for (uint32_t y = 0; y < b->h; ++y) {
        const uint8_t* source = src->planes[0] + (size_t)(b->y+y)*src->strides[0] + (size_t)b->x*step;
        for (uint32_t x = 0; x < b->w; ++x) {
            const int d = (int)svt_av2_sample_load(source + x*step, src->bit_depth) - pred[y*b->w+x];
            total += (uint32_t)(d < 0 ? -d : d);
        }
        if (total > limit) { total = limit + 1u; break; }
    }
    *cost = total;
    return SVT_AV2_ERROR_NONE;
}

static SvtAv2Error run_case(const SvtAv2FrameBuffer *src, const SvtAv2FrameBuffer *ref,
    const SvtAv2BlockView *block, SvtAv2EighthPelMotionVector mv, uint64_t limit, uint64_t* sad) {
#if M72_OLD_PATH
    if (mv.mv_x % 2 == 0 && mv.mv_y % 2 == 0) {
        const SvtAv2QuarterPelMotionVector q2 = {mv.mv_x / 2, mv.mv_y / 2};
        return svt_av2_inter_luma_sad_quarter_sharp(src, ref, block, q2, limit, sad);
    }
    return full_odd(src, ref, block, mv, limit, sad);
#else
    return svt_av2_inter_luma_sad_eighth_sharp(src, ref, block, mv, limit, sad);
#endif
}

static uint32_t rng = UINT32_C(0x18827c13);
static void fill(SvtAv2FrameBuffer* b) {
    const uint32_t step = b->bit_depth > 8u ? 2u : 1u;
    for (uint32_t y = 0; y < b->visible_height; ++y) for (uint32_t x = 0; x < b->visible_width; ++x) {
        rng = 1664525u*rng + 1013904223u;
        svt_av2_sample_store(b->planes[0] + (size_t)y*b->strides[0] + step*x, b->bit_depth,
            (uint16_t)(rng >> (32u - b->bit_depth)));
    }
}

typedef struct Layout { SvtAv2BlockView b; SvtAv2EighthPelMotionVector odd, integer; } Layout;

int main(void) {
    const Layout layouts[] = {
        {{24,24,16,16,NULL}, {3,-1}, {0,0}}, {{32,28,32,32,NULL}, {-3,7}, {8,8}},
        {{44,34,64,64,NULL}, {1,3}, {-16,-8}}, {{0,0,32,32,NULL}, {-3,-1}, {0,0}},
        {{127,95,31,27,NULL}, {0,5}, {-8,-16}}, {{16,32,56,48,NULL}, {-7,0}, {8,-8}},
    };
    const uint32_t turns = 2048u, count = sizeof(layouts) / sizeof(layouts[0]);
    const char* groups[] = {"odd_bounded", "odd_unbounded", "integer_visible"};
    HANDLE thread = GetCurrentThread();
    LARGE_INTEGER freq;
    if (!QueryPerformanceFrequency(&freq)) return 1;
    for (uint32_t depth = 8; depth <= 10; depth += 2) {
        SvtAv2FrameBuffer src = {0}, ref = {0};
        if (svt_av2_picture_alloc_ex(&src, 192u, 160u, depth, SVT_AV2_CHROMA_420) != SVT_AV2_ERROR_NONE ||
            svt_av2_picture_alloc_ex(&ref, 192u, 160u, depth, SVT_AV2_CHROMA_420) != SVT_AV2_ERROR_NONE) return 2;
        fill(&src); fill(&ref);
        for (uint32_t g = 0; g < 3u; ++g) {
            uint64_t limits[sizeof(layouts) / sizeof(layouts[0])];
            uint64_t expect[sizeof(layouts) / sizeof(layouts[0])];
            const unsigned is_integer = g == 2u;
            for (uint32_t i = 0; i < count; ++i) {
                const SvtAv2EighthPelMotionVector mv = is_integer ? layouts[i].integer : layouts[i].odd;
                uint64_t full;
                if (full_odd(&src, &ref, &layouts[i].b, mv, UINT64_MAX, &full) != SVT_AV2_ERROR_NONE) return 3;
                limits[i] = g == 0u ? full * (1u + i % 4u) / 5u : is_integer ? full / 2u : UINT64_MAX;
                expect[i] = full > limits[i] ? limits[i] + 1u : full;
            }
            FILETIME created, ended, k0, k1, u0, u1;
            ULONG64 c0, c1;
            LARGE_INTEGER t0, t1;
            if (!GetThreadTimes(thread, &created, &ended, &k0, &u0) || !QueryThreadCycleTime(thread, &c0) ||
                !QueryPerformanceCounter(&t0)) return 4;
            uint64_t hash = UINT64_C(0xcbf29ce484222325);
            for (uint32_t turn = 0u; turn < turns; ++turn) for (uint32_t i = 0u; i < count; ++i) {
                const SvtAv2EighthPelMotionVector mv = is_integer ? layouts[i].integer : layouts[i].odd;
                uint64_t sad;
                if (run_case(&src, &ref, &layouts[i].b, mv, limits[i], &sad) != SVT_AV2_ERROR_NONE || sad != expect[i]) return 5;
                hash = (hash ^ sad) * UINT64_C(0x100000001b3);
            }
            if (!QueryPerformanceCounter(&t1) || !QueryThreadCycleTime(thread, &c1) ||
                !GetThreadTimes(thread, &created, &ended, &k1, &u1)) return 6;
            printf("{\"case\":\"%s-%u\",\"wall_s\":%.9f,\"thread_cpu_s\":%.9f,\"cycles\":%" PRIu64
                ",\"checksum\":\"%016" PRIx64 "\",\"calls\":%u}\n", groups[g], depth,
                (double)(t1.QuadPart-t0.QuadPart) / (double)freq.QuadPart,
                (double)(ticks(k1)-ticks(k0)+ticks(u1)-ticks(u0))*1e-7, (uint64_t)(c1-c0), hash, turns*count);
        }
        svt_av2_picture_free(&ref);
        svt_av2_picture_free(&src);
    }
    return 0;
}
