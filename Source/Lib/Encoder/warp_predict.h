#ifndef SVT_AV2_WARP_PREDICT_H
#define SVT_AV2_WARP_PREDICT_H

#include <stdint.h>
#include "../Common/block_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

/* AV2 wmmat[0..5] in Q16: tx, ty, xx, xy, yx, yy. */
typedef struct SvtAv2WarpModel {
    int32_t m[6];
} SvtAv2WarpModel;

/* Source positions relative to the current luma top left and MVs, all Q3. */
typedef struct SvtAv2WarpSample {
    int32_t x, y, mv_x, mv_y;
} SvtAv2WarpSample;

/* Fit a local model for one 32x32 luma block at global pixel (x, y). The
 * caller supplies samples from av2_findSamples order: above, left, then any
 * available top-left and top-right, with the matching reference's block MV.
 * Only the first eight are considered; the fit does its own MV rejection.
 * Returns 0 for an unusable model (including the unsupported extended filter)
 * and does not write out on failure. */
int svt_av2_warp_fit(SvtAv2WarpModel *out, uint32_t x, uint32_t y, int32_t mv_x, int32_t mv_y,
                     const SvtAv2WarpSample *sample, uint32_t count);

/* Return the Q3 MV at the center of the luma 8x8 cell at global pixel (x, y),
 * rounded and clamped as in AV2 assign_warpmv. Even in a quarter-pel frame
 * the derived sub-MV remains Q3, not rounded to an even Q3 value. */
void svt_av2_warp_submv(const SvtAv2WarpModel *model, uint32_t x, uint32_t y, int32_t *mv_x, int32_t *mv_y);

/* Predict an unscaled, single-reference 32x32 luma or 16x16 4:2:0 chroma
 * block; (x, y) and (width, height) belong to the reference's plane. Reference
 * samples are uint8_t for bd=8, little-endian 16-bit words for bd=10;
 * stride_bytes is in bytes and dst_stride is in uint16_t samples. Edges are extended by clamping
 * to the visible reference. Returns 0 for unsupported or invalid inputs. */
int svt_av2_warp_predict(const SvtAv2WarpModel *model, const uint8_t *ref, uint32_t stride_bytes, uint32_t width,
                         uint32_t height, uint32_t bd, uint32_t x, uint32_t y, uint32_t subsampling, uint16_t *dst,
                         uint32_t dst_stride);

int svt_av2_warp_predict_plane(const SvtAv2WarpModel* model, const SvtAv2FrameBuffer* ref,
    uint32_t plane, const SvtAv2BlockView* block, uint16_t* dst);

int svt_av2_warp_predict_compound(const SvtAv2WarpModel models[2], const SvtAv2FrameBuffer* first,
    const SvtAv2FrameBuffer* second, uint32_t plane, const SvtAv2BlockView* block, uint16_t* dst);

#ifdef __cplusplus
}
#endif

#endif // SVT_AV2_WARP_PREDICT_H
