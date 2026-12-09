/* Windows one-thread forward DCT diagnostic; same inputs across on/off libs.
 * The 64-sided case is not mixed with unchanged small transforms. */
#include <windows.h>
#include <inttypes.h>
#include <stdio.h>
#include "transform.h"

static uint32_t seed = UINT32_C(0xf6d22da1);
static uint32_t next(void) { seed = seed * UINT32_C(1664525) + UINT32_C(1013904223); return seed; }

int main(void) {
    static const uint8_t dims[][2] = {{64,64},{64,32},{32,64},{32,32},{16,16},{8,8}};
    static int16_t input[16][4096];
    int32_t out[1024];
    LARGE_INTEGER hz;
    HANDLE thr = GetCurrentThread();
    if (!QueryPerformanceFrequency(&hz)) return 1;
    for (uint32_t dep = 8u; dep <= 10u; dep += 2u) for (uint32_t shape = 0; shape < sizeof(dims)/sizeof(dims[0]); ++shape) {
        uint32_t w = dims[shape][0], h = dims[shape][1];
        size_t nc = svt_av2_tx_coeff_count(w,h);
        if (!nc) return 2;
        for (uint32_t i = 0u; i < 16u; ++i) for (uint32_t j = 0u; j < w*h; ++j)
            input[i][j] = (int16_t)((int)(next() >> (32u-dep)) - (1 << (dep-1u)) + (int)((i+j)%5));
        uint64_t hash = UINT64_C(0x84222325cbf29ce4);
        ULONG64 c0, c1;
        LARGE_INTEGER t0,t1;
        if (!QueryThreadCycleTime(thr,&c0) || !QueryPerformanceCounter(&t0)) return 3;
        unsigned const n = (unsigned)(8192u * 256u / (w*h));
        for (uint32_t i = 0u; i < n; ++i) {
            if (svt_av2_fwd_transform_bd(input[i%16u],out,w,h,dep) != SVT_AV2_TX_OK) return 4;
            hash = (hash ^ (uint32_t)out[(i * 339u + i / 17u) % nc]) * UINT64_C(0x100000001b3);
        }
        if (!QueryPerformanceCounter(&t1) || !QueryThreadCycleTime(thr,&c1)) return 5;
        printf("{\"case\":\"%ux%u-%u\",\"cycles\":%" PRIu64 ",\"wall_s\":%.9f,\"checksum\":\"%016" PRIx64 "\",\"calls\":%u}\n",
            w,h,dep,(uint64_t)(c1-c0),(double)(t1.QuadPart-t0.QuadPart)/(double)hz.QuadPart,hash,n);
    }
    return 0;
}
