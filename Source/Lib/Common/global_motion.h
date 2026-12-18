#ifndef SVT_AV2_GLOBAL_MOTION_H
#define SVT_AV2_GLOBAL_MOTION_H

#include <stdint.h>

typedef struct SvtAv2GlobalMotion {
    int32_t zoom; /* Global rotzoom scale minus one, in units of 1/1024. */
    int32_t tx, ty; /* Translation in eighth-luma-sample units. */
} SvtAv2GlobalMotion;

static inline int32_t svt_av2_global_motion_q2(int64_t value) {
    return value < 0 ? -(int32_t)((-value + 128) / 256) : (int32_t)((value + 128) / 256);
}

static inline void svt_av2_global_motion_vector(const SvtAv2GlobalMotion* model,
    uint32_t x, uint32_t y, uint32_t width, uint32_t height, int32_t* dx, int32_t* dy) {
    *dx = svt_av2_global_motion_q2((int64_t)model->zoom * (x + width / 2u - 1u) + 128 * model->tx);
    *dy = svt_av2_global_motion_q2((int64_t)model->zoom * (y + height / 2u - 1u) + 128 * model->ty);
}

#endif
