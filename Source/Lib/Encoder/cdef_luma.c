/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include "cdef_luma.h"

#include <stdlib.h>

static int floor_log2(int value) {
    int bits = 0;
    while (value > 1) { value >>= 1; ++bits; }
    return bits;
}

/* Equivalent to the line-length-weighted AVM cdef_find_dir_c scores. */
static int find_direction(const uint16_t* src, int stride, int shift, int* variance) {
    /* 840 divided by each line's length for diagonal, oblique and axial lines. */
    static const uint16_t weights[3][15] = {
        {840,420,280,210,168,140,120,105,120,140,168,210,280,420,840},
        {420,210,140,105,105,105,105,105,140,210,420},
        {105,105,105,105,105,105,105,105}
    };
    int sums[8][15] = {{0}};
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const int value = (src[y * stride + x] >> shift) - 128;
            const int line[8] = {y+x, y+x/2, y, 3+y-x/2, 7+y-x, 3-y/2+x, x, y/2+x};
            for (int d = 0; d < 8; ++d) sums[d][line[d]] += value;
        }
    }
    int cost[8] = {0}, best = 0;
    for (int d = 0; d < 8; ++d) {
        const uint16_t* weight = weights[d & 1 ? 1 : d & 2 ? 2 : 0];
        for (int i = 0; i < 15; ++i)
            cost[d] += sums[d][i] * sums[d][i] * weight[i];
        if (cost[d] > cost[best]) best = d;
    }
    *variance = (cost[best] - cost[(best + 4) & 7]) >> 10;
    return best;
}

static int adjust_strength(uint32_t primary, int variance, int shift) {
    const int scale = SVT_AV2_MIN(12, floor_log2(variance >> 6));
    return (((int)primary << shift) * (4 + scale) + 8) >> 4;
}

static uint16_t filter_pixel(const uint16_t* pixels, int width, int height,
    int x, int y, int dir, int strength, int damp, int odd) {
    static const int dx[8][2] = {{1,2},{1,2},{1,2},{1,2},{1,2},{0,1},{0,0},{0,-1}};
    static const int dy[8][2] = {{-1,-2},{0,-1},{0,0},{0,1},{1,2},{1,2},{1,2},{1,2}};
    const int center = pixels[y * width + x];
    int sum = 0;
    for (int k = 0; k < 2; ++k) for (int sign = -1; sign <= 1; sign += 2) {
        const int xx = x + sign * dx[dir][k], yy = y + sign * dy[dir][k];
        if (xx < 0 || xx >= width || yy < 0 || yy >= height) continue;
        const int delta = pixels[yy * width + xx] - center;
        const int magnitude = abs(delta);
        const int amount = SVT_AV2_MIN(magnitude, SVT_AV2_MAX(0, strength - (magnitude >> damp)));
        const int tap = k ? 2 + odd : 4 - odd;
        sum += tap * (delta < 0 ? -amount : amount);
    }
    return (uint16_t)(center + ((8 + sum - (sum < 0)) >> 4));
}

static uint32_t select_strength(const uint16_t* pixels, const SvtAv2FrameBuffer* source,
    uint32_t predicted, uint64_t lambda_q8, int row_step) {
    const int width = (int)source->visible_width, height = (int)source->visible_height;
    const int shift = (int)source->bit_depth - 8, step = shift ? 2 : 1;
    const int cols = width / 8, count = cols * (height / 8);
    const int interval = 61;
    const uint32_t strengths[2] = {predicted, SVT_AV2_MIN(15u, SVT_AV2_MAX(4u, 2u * predicted))};
    uint64_t unfiltered = 0, filtered[2] = {0, 0};
    for (int block = 0; block < count; block += interval) {
        const int bx = (block % cols) * 8, by = (block / cols) * 8;
        int variance;
        const int dir = find_direction(pixels + by * width + bx, width, shift, &variance);
        if (!variance) continue;
        const int sample_y = by + (block / interval) % row_step;
        for (int y = sample_y; y < by + 8; y += row_step) for (int x = bx; x < bx + 8; ++x) {
            const int original = svt_av2_sample_load(source->planes[0] +
                (size_t)y * source->strides[0] + x * step, source->bit_depth);
            const int delta = original - pixels[y * width + x];
            unfiltered += (uint32_t)(delta * delta);
        }
        for (int i = 0; i < 2; ++i) {
            const int strength = adjust_strength(strengths[i], variance, shift);
            const int damp = SVT_AV2_MAX(0, 4 + shift - floor_log2(strength));
            const int odd = (strength >> shift) & 1;
            for (int y = sample_y; y < by + 8; y += row_step) for (int x = bx; x < bx + 8; ++x) {
                const int original = svt_av2_sample_load(source->planes[0] +
                    (size_t)y * source->strides[0] + x * step, source->bit_depth);
                const int delta = original - filter_pixel(pixels, width, height, x, y, dir, strength, damp, odd);
                filtered[i] += (uint32_t)(delta * delta);
            }
        }
    }
    const int best = filtered[1] < filtered[0];
    /* 16 strength bits at the frame lambda, scaled to the luma SSE sample. */
    const uint64_t penalty = (lambda_q8 << (2 * shift)) / (64u * interval * (unsigned)row_step);
    return filtered[best] + penalty < unfiltered ? strengths[best] : 0u;
}

static SvtAv2Error filter_frame(SvtAv2FrameBuffer* recon, const SvtAv2FrameBuffer* source,
    uint64_t lambda_q8, int row_step, uint32_t* primary, uint16_t** deblocked) {
    if (!recon || !recon->planes[0] || !*primary || *primary > 15u ||
        (recon->bit_depth != 8u && recon->bit_depth != 10u) ||
        recon->visible_width < 8u || recon->visible_height < 8u ||
        (recon->visible_width & 7u) || (recon->visible_height & 7u) ||
        recon->visible_width > 4096u || recon->visible_height > 2160u)
        return SVT_AV2_ERROR_INVALID_PARAMETER;
    const int width = (int)recon->visible_width, height = (int)recon->visible_height;
    const int shift = (int)recon->bit_depth - 8, step = shift ? 2 : 1;
    uint16_t* src = (uint16_t*)malloc((size_t)width * height * sizeof(*src));
    if (!src) return SVT_AV2_ERROR_OUT_OF_MEMORY;
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = recon->planes[0] + (size_t)y * recon->strides[0];
        for (int x = 0; x < width; ++x) src[y * width + x] = svt_av2_sample_load(row + x * step, recon->bit_depth);
    }
    if (source) {
        *primary = select_strength(src, source, *primary, lambda_q8, row_step);
        if (!*primary) {
            free(src);
            return SVT_AV2_ERROR_NONE;
        }
    }
    for (int by = 0; by < height; by += 8) for (int bx = 0; bx < width; bx += 8) {
        int variance;
        const int dir = find_direction(src + by * width + bx, width, shift, &variance);
        if (!variance) continue;
        const int strength = adjust_strength(*primary, variance, shift);
        if (!strength) continue;
        const int damp = SVT_AV2_MAX(0, 4 + shift - floor_log2(strength));
        const int odd = (strength >> shift) & 1;
        for (int y = by; y < by + 8; ++y) for (int x = bx; x < bx + 8; ++x) {
            svt_av2_sample_store(recon->planes[0] + (size_t)y * recon->strides[0] + x * step, recon->bit_depth,
                filter_pixel(src, width, height, x, y, dir, strength, damp, odd));
        }
    }
    if (deblocked) *deblocked = src;
    else free(src);
    return SVT_AV2_ERROR_NONE;
}

SvtAv2Error svt_av2_cdef_luma_apply(SvtAv2FrameBuffer* recon, uint32_t primary, uint16_t** deblocked) {
    return filter_frame(recon, NULL, 0u, 1, &primary, deblocked);
}

SvtAv2Error svt_av2_cdef_luma_auto(SvtAv2FrameBuffer* recon, const SvtAv2FrameBuffer* source,
    uint32_t qstep_8bit, uint64_t lambda_q8, int row_step, uint32_t* primary, uint16_t** deblocked) {
    /* AVM pick_cdef_from_qp's inter luma primary estimate seeds the shortlist. */
    const double q = qstep_8bit;
    const int predicted = (int)(q * (0.0068615186 - 0.0000023593946 * q) + 0.52709886);
    *primary = (uint32_t)SVT_AV2_MAX(1, SVT_AV2_MIN(15, predicted));
    return filter_frame(recon, source, lambda_q8, row_step, primary, deblocked);
}
