#ifndef SVT_AV2_INTER_PREDICTION_H
#define SVT_AV2_INTER_PREDICTION_H
#include "motion_estimation.h"
/* Fixed AV2 BILINEAR frame filter. Destination stride is uint16 samples. */
SvtAv2Error svt_av2_inter_predict(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2MotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);

/* Each component is in units of 1/2 luma sample, regardless of plane. */
typedef struct SvtAv2HalfPelMotionVector {
    int32_t mv_x;
    int32_t mv_y;
} SvtAv2HalfPelMotionVector;

/* Single unscaled reference with fixed AV2 BILINEAR and edge replication.
 * The block is in plane coordinates; destination stride is in uint16 samples. */
SvtAv2Error svt_av2_inter_predict_half(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2HalfPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);

/* Single unscaled reference with fixed AV2 MULTITAP_SHARP (4-tap REGULAR
 * on each plane axis of at most four samples). Same units as BILINEAR above. */
SvtAv2Error svt_av2_inter_predict_half_sharp(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2HalfPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);

/* Each component is in units of 1/4 luma sample, regardless of plane. */
typedef struct SvtAv2QuarterPelMotionVector {
    int32_t mv_x;
    int32_t mv_y;
} SvtAv2QuarterPelMotionVector;

/* Same fixed filter and geometry as half_sharp; quarter-luma MV units. */
SvtAv2Error svt_av2_inter_predict_quarter_sharp(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2QuarterPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);

/* Exact fixed SHARP predictor in eighth-luma units; can represent odd
 * spatially projected MVP components even in a quarter-precision frame.
 * This private entry does not change which MVs the bitstream writer accepts. */
typedef struct SvtAv2EighthPelMotionVector {
    int32_t mv_x, mv_y;
} SvtAv2EighthPelMotionVector;

SvtAv2Error svt_av2_inter_predict_compound(const SvtAv2FrameBuffer* first, const SvtAv2FrameBuffer* second,
    uint32_t plane, const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv0,
    SvtAv2EighthPelMotionVector mv1, int regular, uint16_t* prediction);
SvtAv2Error svt_av2_inter_predict_compound_weighted(const SvtAv2FrameBuffer* first, const SvtAv2FrameBuffer* second,
    uint32_t plane, const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv0,
    SvtAv2EighthPelMotionVector mv1, int regular, int first_weight, uint16_t* prediction);
/* Fill luma_mask on plane 0; use that same mask for U and V. */
SvtAv2Error svt_av2_inter_predict_compound_masked(const SvtAv2FrameBuffer* first, const SvtAv2FrameBuffer* second,
    uint32_t plane, const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv0,
    SvtAv2EighthPelMotionVector mv1, int regular, uint8_t* luma_mask, int diff_weight, uint16_t* prediction);
void svt_av2_inter_wedge_mask(uint8_t* mask, uint32_t w, uint32_t h, uint32_t angle,
    uint32_t distance, uint32_t sign);
SvtAv2Error svt_av2_inter_predict_eighth_regular(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);
#define SVT_AV2_INTER_KERNEL_SMOOTH 2
SvtAv2Error svt_av2_inter_predict_eighth_smooth(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);
SvtAv2Error svt_av2_inter_luma_sad_eighth_regular(const SvtAv2FrameBuffer* source,
    const SvtAv2FrameBuffer* reference, const SvtAv2BlockView* block,
    SvtAv2EighthPelMotionVector mv, uint64_t limit, uint64_t* sad);

SvtAv2Error svt_av2_inter_predict_eighth_sharp(const SvtAv2FrameBuffer* reference, uint32_t plane,
    const SvtAv2BlockView* block, SvtAv2EighthPelMotionVector mv, uint16_t* prediction,
    uint32_t prediction_stride);

/* Exact SAD between a stored 8/10-bit row and up to 64 predicted samples. */
uint64_t svt_av2_prediction_row_sad(const uint8_t* source, const uint16_t* predicted,
    uint32_t count, uint32_t depth);
/* Luma-only shortlist metric for width <= 64. Exact SHARP SAD if <= limit,
 * otherwise returns limit+1. UINT64_MAX requests the complete cost. This
 * function never writes reconstructed samples; reference extension and the
 * two convolution rounding stages are shared with the normal predictor. */
SvtAv2Error svt_av2_inter_luma_sad_quarter_sharp(const SvtAv2FrameBuffer* source,
    const SvtAv2FrameBuffer* reference, const SvtAv2BlockView* block,
    SvtAv2QuarterPelMotionVector mv, uint64_t limit, uint64_t* sad);
/* Same metric/limit contract on the actual eighth-luma lattice. On failure
 * neither entry modifies *sad. */
SvtAv2Error svt_av2_inter_luma_sad_eighth_sharp(const SvtAv2FrameBuffer* source,
    const SvtAv2FrameBuffer* reference, const SvtAv2BlockView* block,
    SvtAv2EighthPelMotionVector mv, uint64_t limit, uint64_t* sad);
#endif
