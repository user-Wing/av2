/* Windows-only, single-thread diagnostic; not whole-encoder timing. Build the
 * same source with SIMD and scalar libsvt_av2_prediction. */
#include <windows.h>
#include <inttypes.h>
#include <stdio.h>

#include "inter_prediction.h"

static uint32_t rng = 1234u;
static uint32_t next_random(void) {
    rng = rng * UINT32_C(1664525) + UINT32_C(1013904223);
    return rng;
}

static uint64_t ticks(FILETIME t) { return (uint64_t)t.dwHighDateTime << 32 | t.dwLowDateTime; }

typedef struct TestCase {
    uint32_t plane;
    SvtAv2BlockView block;
    SvtAv2QuarterPelMotionVector mv;
} TestCase;

int main(void) {
    SvtAv2FrameBuffer pic;
    if (svt_av2_picture_alloc_ex(&pic, 192, 160, 10, SVT_AV2_CHROMA_420) != SVT_AV2_ERROR_NONE)
        return 1;
    for (uint32_t p = 0; p < 3; ++p)
        for (uint32_t y = 0; y < svt_av2_picture_plane_height(&pic, p); ++y)
            for (uint32_t x = 0; x < svt_av2_picture_plane_width(&pic, p); ++x)
                svt_av2_sample_store(pic.planes[p] + (size_t)y * pic.strides[p] + 2u * x, 10,
                    (uint16_t)(next_random() >> 22));
    const TestCase cases[] = {
        {0, {16,16,32,32,NULL}, {1,3}},   {0, {32,24,64,64,NULL}, {-3,-1}},
        {1, {16,16,16,16,NULL}, {3,-1}},  {2, {16,16,32,32,NULL}, {-3,5}},
        {0, {0,0,32,32,NULL}, {-1,-3}},   {1, {80,64,16,16,NULL}, {1,3}},
        {0, {40,24,32,32,NULL}, {0,1}},   {1, {24,24,16,16,NULL}, {1,0}},
        {0, {24,24,32,32,NULL}, {0,0}},   {2, {8,8,4,4,NULL}, {1,-1}},
        {0, {48,32,16,16,NULL}, {-3,1}},  {1, {24,32,8,8,NULL}, {-1,-3}},
    };
    uint16_t pred[64 * 64];
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    HANDLE thread = GetCurrentThread();
    FILETIME create, end, kernel0, kernel1, user0, user1;
    ULONG64 cycles0, cycles1;
    LARGE_INTEGER f, t0, t1;
    if (!QueryPerformanceFrequency(&f) || !GetThreadTimes(thread, &create, &end, &kernel0, &user0) ||
        !QueryThreadCycleTime(thread, &cycles0) || !QueryPerformanceCounter(&t0)) return 2;
    const uint32_t turns = 6144u;
    for (uint32_t i = 0; i < turns; ++i)
        for (size_t j = 0; j < sizeof(cases) / sizeof(cases[0]); ++j) {
            const TestCase* c = &cases[j];
            if (svt_av2_inter_predict_quarter_sharp(&pic, c->plane, &c->block, c->mv, pred, 64u) !=
                    SVT_AV2_ERROR_NONE) return 3;
            hash = (hash ^ pred[64u * ((i + 3u) % c->block.h) + (i % c->block.w)]) * UINT64_C(0x100000001b3);
        }
    if (!QueryPerformanceCounter(&t1) || !QueryThreadCycleTime(thread, &cycles1) ||
        !GetThreadTimes(thread, &create, &end, &kernel1, &user1)) return 4;
    const double s = (double)(t1.QuadPart - t0.QuadPart) / (double)f.QuadPart;
    const double cpu = (double)(ticks(kernel1) - ticks(kernel0) + ticks(user1) - ticks(user0)) * 1e-7;
    printf("{\"wall_s\":%.9f,\"thread_cpu_s\":%.9f,\"thread_cycles\":%" PRIu64
        ",\"checksum\":\"%016" PRIx64 "\",\"calls\":%u}\n",
        s, cpu, (uint64_t)(cycles1 - cycles0), hash, turns * (uint32_t)(sizeof(cases) / sizeof(cases[0])));
    svt_av2_picture_free(&pic);
    return 0;
}
