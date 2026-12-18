#ifndef SVT_AV2_MOTION_SYNTAX_H
#define SVT_AV2_MOTION_SYNTAX_H
#include "entropy_encoder.h"
#include "block_geometry.h"
#include "../Common/global_motion.h"

#define SVT_AV2_WEDGE_ANGLES 20u
#define SVT_AV2_WEDGE_MASK_MAX (2u + 8u * SVT_AV2_WEDGE_ANGLES)

static inline int svt_av2_wedge_has_zero_distance(uint32_t angle) {
    return angle > 0u && angle < 10u && angle != 5u;
}

/* One entry per Y/U/V group; signed MV components normally use the frame's
 * native luma units: integer (±16), half (±32), or quarter (±64). The
 * projected two-reference profile uses exact eighth-luma components (±128)
 * despite coding their differences on the frame's quarter lattice. */
typedef struct SvtAv2TileBlockMode {
    uint32_t is_inter;
    int32_t mv_x, mv_y;
    uint32_t reference_rank; /* Rank 2 denotes compound prediction. */
    int32_t second_x, second_y; /* Second vector in the same units as the first. */
    uint8_t interpolation_flip; /* 1=alternate REGULAR/SHARP, 2=SMOOTH. */
    uint8_t skip_mode;
    uint8_t drl_index;
    uint8_t integer_mv; /* Integer explicit MVD on a quarter-pel frame. */
    uint8_t cwp_index; /* Opposite-side compound weight index, zero is equal. */
    uint8_t blend_mask; /* 0=unmasked, 1/2=DIFFWTD, 3+ encodes a wedge angle, distance and sign. */
    uint8_t interintra; /* Zero is simple translation, 1..4 are the blend modes. */
    uint8_t bawp; /* 1=implicit, 2/3=explicit low/high scale. */
    uint8_t bawp_chroma;
    uint8_t global_motion; /* GLOBALMV or GLOBAL_GLOBALMV with frame rotzoom. */
} SvtAv2TileBlockMode;
typedef struct SvtAv2MotionCell {
    int32_t mv_x, mv_y;
    uint8_t valid, is_inter, is_new, skip_txfm; /* is_inter: 0 intra, 1 + inter rank. */
    int32_t second_x, second_y;
    uint8_t interpolation_filter, skip_mode;
    uint8_t integer_mv;
    uint8_t masked_compound;
    uint8_t use_amvd;
    uint8_t width_mi;
    uint8_t mvp_source_counts; /* low 2 bits: refmvbank; next 2 bits: TMVP */
    uint8_t derived_mvd_sign;
    uint8_t global_motion;
} SvtAv2MotionCell;
typedef struct SvtAv2RefMvQueue {
    int32_t mv[4][2];
    uint32_t count;
} SvtAv2RefMvQueue;
typedef struct SvtAv2RefMvBank {
    SvtAv2RefMvQueue single[2];
    uint32_t sb_hits, remain_hits, unit_hits;
    uint32_t moving_compound;
} SvtAv2RefMvBank;
typedef struct SvtAv2MotionSyntax {
    SvtAv2MotionCell* cells;
    uint32_t cols, rows;
    uint32_t mv_half; /* Historical name: 0=integer, 1=half, 2=quarter. */
    uint32_t wide_motion;
    uint32_t switchable_filter, regular_filter;
    uint32_t skip_mode, camera_skip;
    uint32_t max_drl_bits_minus_one;
    uint32_t drl_reorder;
    uint32_t enable_refmvbank;
    uint32_t num_same_ref_compound;
    uint32_t derive_mvd_sign;
    uint32_t enable_bawp;
    uint32_t flex_mv_precision;
    uint32_t enable_cwp;
    uint32_t enable_masked_compound;
    uint32_t enable_interintra;
    uint32_t video_amvd;
    uint32_t two_refs; /* Set by the tile writer from its verified frame header. */
    uint32_t compound_average; /* Inter leaves use the two zero global motion vectors. */
    uint32_t opposite_directions; /* Rank 0 is future and rank 1 is past at a paired midpoint. */
    uint32_t ref_distance[2]; /* Both nonzero only for supported two-reference projection. */
    const struct TemporalMvpField* temporal_mvp; /* Immutable for RD, trials and tile replay. */
    SvtAv2GlobalMotion global_motion[2];
    SvtAv2RefMvBank bank;
} SvtAv2MotionSyntax;
typedef struct SvtAv2MotionPrefix {
    const SvtAv2BlockView* blocks;
    const SvtAv2MotionCell* cells;
    size_t count;
} SvtAv2MotionPrefix;
/* Exact DRL0 predictor. The optional speculative earlier leaves shadow only
 * their own coordinates; the committed grid and CDF are never mutated. */
int svt_av2_motion_predict(const SvtAv2MotionSyntax* state, const SvtAv2BlockView* block,
    uint32_t rank, const SvtAv2MotionPrefix* prefix, int32_t* mv_x, int32_t* mv_y);
int svt_av2_motion_predict_index(const SvtAv2MotionSyntax* state, const SvtAv2BlockView* block,
    uint32_t rank, uint32_t index, const SvtAv2MotionPrefix* prefix, int32_t* mv_x, int32_t* mv_y);
int svt_av2_motion_camera_skip(const SvtAv2MotionSyntax* state, const SvtAv2BlockView* block,
    const SvtAv2MotionPrefix* prefix, SvtAv2TileBlockMode* mode);
int svt_av2_motion_skip_matches(const SvtAv2MotionSyntax* state, const SvtAv2BlockView* block,
    const SvtAv2MotionPrefix* prefix, const SvtAv2TileBlockMode* mode);
int svt_av2_motion_syntax_init(SvtAv2MotionSyntax* state, uint32_t width, uint32_t height);
int svt_av2_motion_syntax_init_precision(SvtAv2MotionSyntax* state, uint32_t width,
    uint32_t height, uint32_t mv_half);
void svt_av2_motion_syntax_free(SvtAv2MotionSyntax* state);
int svt_av2_motion_write_block_delta(SvtAv2MotionSyntax* state, SvtAv2EntropyEncoder* enc,
    const SvtAv2BlockView* block, const SvtAv2TileBlockMode* mode, uint32_t skip_txfm, const int* delta,
    int (*write_tools)(void*, const SvtAv2BlockView*), void* tools);
int svt_av2_motion_write_block(SvtAv2MotionSyntax* state, SvtAv2EntropyEncoder* enc,
    const SvtAv2BlockView* block, const SvtAv2TileBlockMode* mode, uint32_t skip_txfm);
int svt_av2_motion_write_difference(SvtAv2EntropyEncoder* enc, int32_t dx, int32_t dy);
static inline int svt_av2_motion_derived_sign_matches(int32_t dx, int32_t dy) {
    return (((uint32_t)dx ^ (uint32_t)dy) & 1u) == (uint32_t)(dx ? dx < 0 : dy < 0);
}
static inline int svt_av2_motion_integer_delta(int32_t target, int32_t predictor,
    int projected, int32_t* delta) {
    const int32_t unit = projected ? 8 : 4;
    if (target % unit || predictor % unit) return 0;
    const int32_t integer_delta = (target - predictor) / unit;
    if (integer_delta < -32 || integer_delta > 32) return 0;
    *delta = integer_delta;
    return 1;
}
#endif
