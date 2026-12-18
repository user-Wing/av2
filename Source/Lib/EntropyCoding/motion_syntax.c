#include "motion_syntax.h"
#include "entropy_models.h"
#include "motion_two_ref_mvp.h"
#include "temporal_mvp.h"
#include <stdlib.h>
#include <string.h>

/* Fixed AVM entropy_inits_modes.h and entropy_inits_mv.h forward boundaries.
 * These are the static CDFs; the optional PRIMARY_REF_NONE adaptive bank uses
 * the same defaults and is updated independently for each frame. */
static const uint16_t mode_cdf[5][2] = {
    {10043,11100},{21561,21758},{25411,25714},{14117,14341},{18288,18577}};
static const uint16_t inter_cdf[4] = {1522,14381,10455,27796};
static const uint16_t drl_cdf[5] = {15721,21115,19567,17602,13319};
static const uint16_t drl_second_cdf[5] = {18692,19343,18207,17908,18304};
static const uint16_t drl_third_cdf[5] = {22157,23233,22782,22353,22457};
static int symbol(SvtAv2EntropyEncoder* e, uint16_t cdf, uint32_t model, uint32_t v) {
    return svt_av2_entropy_encode_model(e, model, &cdf, 2u, v);
}
static int literal(SvtAv2EntropyEncoder* e, uint32_t value, uint32_t bits) {
    return svt_av2_entropy_encode_literal(e, value, (int)bits);
}
static int motion_write_wedge(SvtAv2EntropyEncoder* e, uint32_t mask) {
    const uint32_t wedge = (mask - 3u) / 2u, angle = wedge / 4u, distance = wedge % 4u;
    const uint32_t first_distance = !svt_av2_wedge_has_zero_distance(angle);
    if (angle >= SVT_AV2_WEDGE_ANGLES || distance < first_distance) return SVT_AV2_ENTROPY_ERROR_RANGE;
    const uint32_t quad = angle / 5u;
    const uint32_t angle_model = SVT_AV2_MODEL_WEDGE_ANGLE + quad;
    const uint32_t dist_model = first_distance ? SVT_AV2_MODEL_WEDGE_DIST_AXIAL : SVT_AV2_MODEL_WEDGE_DIST;
    int st = svt_av2_entropy_encode_default_model(e, 0u, SVT_AV2_MODEL_WEDGE_QUAD, 4u, quad);
    if (!st) st = svt_av2_entropy_encode_default_model(e, 0u, angle_model, 5u, angle % 5u);
    if (!st) st = svt_av2_entropy_encode_default_model(e, 0u, dist_model,
        4u - first_distance, distance - first_distance);
    if (!st) st = literal(e, (mask - 3u) & 1u, 1u);
    return st;
}
static int motion_write_amvd_flag(SvtAv2EntropyEncoder* e,
    const SvtAv2MotionCell* const neigh[4], uint32_t ref, int compound, uint32_t use_amvd) {
    static const uint16_t cdf[2][3] = {{5980u, 6091u, 6237u}, {16246u, 9696u, 8791u}};
    uint32_t ctx = 0u, seen = 0u;
    for (uint32_t i = 0u; i < 4u && seen < 2u; ++i) {
        if (!neigh[i]) continue;
        ++seen;
        ctx += neigh[i]->is_inter == ref && neigh[i]->use_amvd;
    }
    const uint32_t group = !compound;
    return symbol(e, cdf[group][ctx], SVT_AV2_MODEL_AMVD_MODE + group * 3u + ctx, use_amvd);
}

static uint32_t amvd_quarter_index(int32_t delta) {
    static const int32_t magnitudes[] = {1, 2, 3, 4, 8, 16, 32, 64};
    for (uint32_t i = 0u; i < sizeof(magnitudes) / sizeof(magnitudes[0]); ++i)
        if (abs(delta) == magnitudes[i]) return i + 1u;
    return 0u;
}

static int motion_write_amvd_difference(SvtAv2EntropyEncoder* e, uint32_t index, uint32_t vertical,
    uint32_t negative) {
    static const uint16_t joint_cdf[3] = {4u, 17705u, 32748u};
    static const uint16_t mag_cdf[2][7] = {
        {10549u, 15298u, 16241u, 22533u, 27449u, 30520u, 32080u},
        {9414u, 14965u, 15966u, 22465u, 27468u, 30628u, 32144u}
    };
    int st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_AMVD_JOINT, joint_cdf, 4u, 1u + vertical);
    if (!st) st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_AMVD_MAG + 1u - vertical,
        mag_cdf[1u - vertical], 8u, index - 1u);
    return st ? st : literal(e, negative, 1u);
}

static int quniform(SvtAv2EntropyEncoder* e, uint32_t n, uint32_t value) {
    uint32_t l = 0;
    while ((1u << l) < n) ++l;
    if (l == 0) return 0;
    const uint32_t m = (1u << l) - n;
    if (value < m) return literal(e, value, l - 1u);
    int st = literal(e, m + ((value - m) >> 1), l - 1u);
    return st != 0 ? st : literal(e, (value - m) & 1u, 1u);
}
static int motion_write_difference(SvtAv2EntropyEncoder* e, int32_t dx, int32_t dy,
    uint32_t mv_half, int wide, int derive_sign) {
    const int32_t limit = mv_half == 2u ? svt_av2_motion_q3_limit(wide) : mv_half ? 64 : 32;
    if (dx < -limit || dx > limit || dy < -limit || dy > limit ||
        (derive_sign && !svt_av2_motion_derived_sign_matches(dx, dy)))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const uint32_t x = (uint32_t)abs(dx), y = (uint32_t)abs(dy), shell = x + y;
    uint32_t cls = 0;
    while ((2u << cls) <= shell) ++cls;
    const uint32_t offset = shell - (cls == 0u ? 0u : (1u << cls));
    static const uint16_t class_cdf[6] = {8680,13723,18208,22686,26722,30020};
    /* AVM v1.0.0 default_nmv_context, precision HALF_PEL = 4. */
    static const uint16_t half_class_0[6] = {4324,15300,23690,28697,31282,32359};
    static const uint16_t half_class_1[7] = {19707,28414,31240,31648,32692,32717,32721};
    /* QTR_PEL = 5: 16 classes split 8+8, rather than HALF_PEL's 7+8. */
    static const uint16_t quarter_class_0[7] = {7497,17301,23848,27438,29395,30879,32003};
    static const uint16_t quarter_class_1[7] = {18469,27427,31562,32652,32724,32728,32732};
    static const uint16_t low[2] = {14587,20966};
    static const uint16_t bits[9] = {17943,18934,18928,18696,19044,20362,20426,22563,22190};
    const uint32_t first_class_in_set1 = mv_half == 2u ? 8u : 7u;
    const uint32_t set = cls >= first_class_in_set1;
    int st = symbol(e, 31579, SVT_AV2_MODEL_MV_SET, set);
    if (st == 0) {
        if (mv_half == 2u) st = set ? svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_MV_QUARTER_CLASS1,
                                      quarter_class_1, 8u, cls - first_class_in_set1) :
                                      svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_MV_QUARTER_CLASS0, quarter_class_0, 8u, cls);
        else if (mv_half) st = set ? svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_MV_HALF_CLASS1, half_class_1, 8u, cls - 7u) :
                                     svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_MV_HALF_CLASS0, half_class_0, 7u, cls);
        else st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_MV_CLASS, class_cdf, 7u, cls);
    }
    if (cls < 2u) {
        if (st == 0) st = symbol(e, low[cls], SVT_AV2_MODEL_MV_LOW + cls, offset);
    } else if (cls == 2u) {
        for (uint32_t i = 0; i < 3u && st == 0; ++i) {
            st = i == 0u ? symbol(e, 13189, SVT_AV2_MODEL_MV_CLASS2, offset != i) : literal(e, offset != i, 1u);
            if (offset == i) break;
        }
    } else {
        for (uint32_t i = 0; i < cls && st == 0; ++i) {
            /* [0][i] is shared across precisions, including the legacy
             * HALF_BIT6 ID. Class 8 consumes bit 7 even at shell 256. */
            const uint32_t model = i < 6u ? SVT_AV2_MODEL_MV_BITS + i :
                i == 6u ? SVT_AV2_MODEL_MV_HALF_BIT6 : i == 7u ? SVT_AV2_MODEL_MV_QUARTER_BIT7 : SVT_AV2_MODEL_MV_QUARTER_BIT8;
            st = symbol(e, bits[i], model, (offset >> i) & 1u);
        }
    }
    const uint32_t maximum = shell >> 1, pair = x < shell - x ? x : shell - x;
    static const uint16_t greater[2] = {5663,4856};
    for (uint32_t i = 0; i < maximum && i < 2u && st == 0; ++i) {
        st = symbol(e, greater[i], SVT_AV2_MODEL_MV_GREATER + i, pair != i);
        if (pair == i) break;
    }
    if (st == 0 && maximum > 2u && pair >= 2u) st = quniform(e, maximum - 1u, pair - 2u);
    if (st == 0 && shell > 0u && !(pair == maximum && (shell & 1u) == 0u)) {
        static const uint16_t col[4] = {13445,13541,14045,12888};
        st = symbol(e, col[cls < 3u ? cls : 3u], SVT_AV2_MODEL_MV_COL + (cls < 3u ? cls : 3u), x > maximum);
    }
    if (st == 0 && y && (!derive_sign || x)) st = literal(e, dy < 0, 1u);
    if (st == 0 && x && !derive_sign) st = literal(e, dx < 0, 1u);
    return st;
}
int svt_av2_motion_write_difference(SvtAv2EntropyEncoder* e, int32_t dx, int32_t dy) {
    return motion_write_difference(e, dx, dy, 0u, 0, 0);
}

static int amvd_saves_rate(const SvtAv2EntropyEncoder* e, const SvtAv2MotionCell* const neigh[4],
    uint32_t ref, int32_t dx, int32_t dy, int wide, uint32_t index) {
    SvtAv2EntropyEncoder probe = *e;
    probe.rate_only = SVT_AV2_ENTROPY_READONLY_RATE;
    probe.rate_q12 = 0u;
    if (motion_write_amvd_flag(&probe, neigh, ref, 0, 0u) ||
        motion_write_difference(&probe, dx, dy, 2u, wide, 0)) return 0;
    const uint64_t ordinary = probe.rate_q12;
    probe.rate_q12 = 0u;
    return !motion_write_amvd_flag(&probe, neigh, ref, 0, 1u) &&
        !motion_write_amvd_difference(&probe, index, dy != 0, dx < 0 || dy < 0) &&
        probe.rate_q12 < ordinary;
}
int svt_av2_motion_syntax_init(SvtAv2MotionSyntax* s, uint32_t w, uint32_t h) {
    return svt_av2_motion_syntax_init_precision(s, w, h, 0u);
}
int svt_av2_motion_syntax_init_precision(SvtAv2MotionSyntax* s, uint32_t w, uint32_t h,
    uint32_t mv_half) {
    memset(s, 0, sizeof(*s));
    if (mv_half > 2u) return SVT_AV2_ENTROPY_ERROR_RANGE;
    s->cols = w / 4u; s->rows = h / 4u;
    s->mv_half = mv_half;
    s->cells = (SvtAv2MotionCell*)calloc((size_t)s->cols * s->rows, sizeof(*s->cells));
    return s->cells == NULL ? SVT_AV2_ENTROPY_ERROR_NO_SPACE : 0;
}
void svt_av2_motion_syntax_free(SvtAv2MotionSyntax* s) {
    free(s->cells); memset(s, 0, sizeof(*s));
}
static const SvtAv2MotionCell* cell(const SvtAv2MotionSyntax* s, int32_t x, int32_t y) {
    if (x < 0 || y < 0 || (uint32_t)x >= s->cols || (uint32_t)y >= s->rows) return NULL;
    const SvtAv2MotionCell* c = s->cells + (size_t)y * s->cols + (uint32_t)x;
    return c->valid ? c : NULL;
}
/* Speculative leaves belong to the current SB and are visible only to this
 * query. An intra match hides any backing cell and cannot supply a vector. */
static const SvtAv2MotionCell* mvp_cell(const SvtAv2MotionSyntax* s,
    const SvtAv2MotionPrefix* prefix, int32_t x, int32_t y) {
    if (prefix && x >= 0 && y >= 0) {
        const uint32_t px = (uint32_t)x * 4u, py = (uint32_t)y * 4u;
        for (size_t i = 0; i < prefix->count; ++i) {
            const SvtAv2BlockView* b = &prefix->blocks[i];
            if (px >= b->x && px < b->x + b->w && py >= b->y && py < b->y + b->h)
                return &prefix->cells[i];
        }
    }
    return cell(s,x,y);
}

static void motion_bank_insert(SvtAv2RefMvBank* bank, const SvtAv2MotionCell* c) {
    ++bank->sb_hits;
    if (c->is_inter == 3u || c->skip_mode) {
        bank->moving_compound |= c->mv_x || c->mv_y || c->second_x || c->second_y;
        return;
    }
    SvtAv2RefMvQueue* queue = &bank->single[c->is_inter - 1u];
    uint32_t i = 0u;
    while (i < queue->count && (queue->mv[i][0] != c->mv_x || queue->mv[i][1] != c->mv_y)) ++i;
    if (i == queue->count) {
        if (queue->count < 4u) ++queue->count;
        else i = 0u;
    }
    for (; i + 1u < queue->count; ++i) {
        queue->mv[i][0] = queue->mv[i + 1u][0];
        queue->mv[i][1] = queue->mv[i + 1u][1];
    }
    queue->mv[i][0] = c->mv_x;
    queue->mv[i][1] = c->mv_y;
}

static void motion_bank_begin(const SvtAv2MotionSyntax* s, SvtAv2RefMvBank* bank,
    uint32_t x4, uint32_t y4) {
    if (!x4) memset(bank, 0, sizeof(*bank));
    bank->sb_hits = bank->remain_hits = bank->unit_hits = 0u;
    if (!y4) return;
    for (uint32_t i = 0u; i < 16u && x4 + i < s->cols && bank->sb_hits < 4u;) {
        const SvtAv2MotionCell* c = cell(s, (int32_t)(x4 + (i & ~1u)), (int32_t)y4 - 1);
        if (c && c->is_inter) motion_bank_insert(bank, c);
        i += c && c->width_mi ? c->width_mi : 1u;
    }
}

static void motion_bank_record(SvtAv2RefMvBank* bank, const SvtAv2BlockView* b,
    const SvtAv2MotionCell* c) {
    const uint32_t units = (b->w < 8u ? 1u : b->w / 8u) * (b->h < 8u ? 1u : b->h / 8u);
    if (!((b->x | b->y) & 63u)) {
        bank->remain_hits = units < 4u ? 4u : units;
        bank->unit_hits = 0u;
    } else if (!((b->x | b->y) & 7u)) {
        bank->remain_hits += units;
        bank->unit_hits = 0u;
    }
    if (c->is_inter && bank->remain_hits && bank->unit_hits < 16u && bank->sb_hits < 64u) {
        --bank->remain_hits;
        ++bank->unit_hits;
        motion_bank_insert(bank, c);
    }
}

static const SvtAv2RefMvBank* motion_bank_for_block(const SvtAv2MotionSyntax* s,
    const SvtAv2BlockView* b, const SvtAv2MotionPrefix* prefix, SvtAv2RefMvBank* scratch) {
    if (!prefix) return &s->bank;
    *scratch = s->bank;
    motion_bank_begin(s, scratch, (b->x / 64u) * 16u, (b->y / 64u) * 16u);
    for (size_t i = 0; i < prefix->count; ++i)
        motion_bank_record(scratch, &prefix->blocks[i], &prefix->cells[i]);
    return scratch;
}

/* Check a superset of the paired MVP scan, including row-buffer alignment
 * and the outer left column. AV2 falls back to the zero global motion pair. */
static int motion_skip_zero(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    const SvtAv2MotionPrefix* prefix) {
    if (!s->skip_mode || b->w < 8u || b->h < 8u ||
        (s->two_refs && (s->compound_average != 2u || s->ref_distance[0] != s->ref_distance[1]))) return 0;
    if (s->enable_refmvbank) {
        SvtAv2RefMvBank scratch;
        const SvtAv2RefMvBank* bank = motion_bank_for_block(s, b, prefix, &scratch);
        if (bank->moving_compound) return 0;
        for (uint32_t rank = 0u; rank <= s->two_refs; ++rank) {
            const SvtAv2RefMvQueue* queue = &bank->single[rank];
            for (uint32_t i = 0u; i < queue->count; ++i)
                if (queue->mv[i][0] || queue->mv[i][1]) return 0;
        }
    }
    const int32_t x = (int32_t)(b->x / 4u), y = (int32_t)(b->y / 4u);
    const int32_t w = (int32_t)(b->w / 4u), h = (int32_t)(b->h / 4u);
    for (int32_t row = y - 1; row <= y + h; ++row) {
        const int32_t end = row == y - 1 ? x + w : x - 1;
        for (int32_t col = x - 3; col <= end; ++col) {
            const SvtAv2MotionCell* c = mvp_cell(s, prefix, col, row);
            if (c && c->is_inter && (c->mv_x || c->mv_y || c->second_x || c->second_y)) return 0;
        }
    }
    return 1;
}

static int32_t clamp_mv(int32_t value, int32_t min, int32_t max) {
    return value < min ? min : value > max ? max : value;
}

static uint32_t motion_stack_position(int32_t mv[6][2], uint32_t count,
    int32_t x, int32_t y, uint32_t* comparisons) {
    if (*comparisons >= 16u) return count;
    uint32_t i = 0u;
    while (i < count && (mv[i][0] != x || mv[i][1] != y)) ++i;
    *comparisons += i + (i < count);
    return i;
}

/* AVM swaps only the heaviest nearest spatial candidate with index zero.
 * A top-left match can supply a vector but contributes no weight. */
static uint32_t motion_spatial_stack(const SvtAv2MotionCell* const spatial[9],
    uint32_t rank, uint32_t reorder, int32_t mv[6][2], uint32_t above_weight,
    uint32_t positions, uint32_t* comparisons, int same_ref) {
    uint32_t weight[6] = {0u};
    uint32_t count = 0u, nearest = 0u;
    for (uint32_t i = 0u; i < positions && count < 6u; ++i) {
        const SvtAv2MotionCell* c = spatial[i];
        if (!c || (c->is_inter != rank + 1u && c->is_inter != 3u)) continue;
        const unsigned first = c->is_inter == 3u && rank == 1u;
        const unsigned last = first || (same_ref && c->is_inter == 3u);
        for (unsigned second = first; second <= last && count < 6u; ++second) {
            const int32_t x = second ? c->second_x : c->mv_x;
            const int32_t y = second ? c->second_y : c->mv_y;
            const uint32_t j = motion_stack_position(mv, count, x, y, comparisons);
            if (j == count) {
                mv[count][0] = x;
                mv[count++][1] = y;
            }
            if (i < 7u) {
                nearest = count;
                weight[j] += i == 1u || i == 3u ? above_weight : i != 6u;
            }
        }
    }
    if (!reorder || nearest < (reorder == 1u ? 4u : 2u)) return count;
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < nearest; ++i)
        if (weight[i] > weight[best]) best = i;
    if (best) {
        const int32_t x = mv[0][0], y = mv[0][1];
        mv[0][0] = mv[best][0]; mv[0][1] = mv[best][1];
        mv[best][0] = x; mv[best][1] = y;
    }
    return count;
}

/* SB64, ordinary translational references, DRL0. Probe the bottom-right
 * sample first and the centre only if the first cannot supply a candidate. */
static int motion_temporal_candidate(const SvtAv2MotionSyntax* s, int32_t x, int32_t y,
    int32_t w, int32_t h, uint32_t rank, TemporalMvpVector* mv) {
    const int32_t step_w = w >= 16 ? 4 : 2, step_h = h >= 16 ? 4 : 2;
    const int32_t dx[2] = {w - step_w, w / 2}, dy[2] = {h - step_h, h / 2};
    const int available[2] = {dx[0] >= 0 && dy[0] >= 0, w >= 3 * step_w || h >= 3 * step_h};
    for (unsigned i = 0; i < 2u; ++i) {
        if (available[i] && x + dx[i] < (int32_t)s->cols && y + dy[i] < (int32_t)s->rows &&
            temporal_mvp_candidate(s->temporal_mvp, (y + dy[i]) / 2, (x + dx[i]) / 2, (int)rank, mv))
            return 1;
    }
    return 0;
}

static int motion_predict_index(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    uint32_t rank, uint32_t index, const SvtAv2MotionPrefix* prefix, int32_t* out_x, int32_t* out_y,
    uint32_t* mvp_source) {
    if (!s || !b || !out_x || !out_y || rank > s->two_refs)
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const int projected = s->two_refs && s->ref_distance[0] != 0u;
    const uint8_t reference_plus_one = (uint8_t)(1u + rank);
    const int32_t x = (int32_t)(b->x / 4u), y = (int32_t)(b->y / 4u);
    const int32_t w = (int32_t)(b->w / 4u), h = (int32_t)(b->h / 4u);
    /* AVM clamps spatial predictors to the MI grid plus a 16-pixel margin. */
    const int32_t unit = projected ? 32 : s->mv_half == 2u ? 16 : s->mv_half ? 8 : 4;
    const int32_t left = -(x+w+4)*unit, top = -(y+h+4)*unit;
    const int32_t right = ((int32_t)s->cols-x+4)*unit, bottom = ((int32_t)s->rows-y+4)*unit;
    const SvtAv2MotionCell* spatial[4] = {mvp_cell(s,prefix,x-1,y+h-1),mvp_cell(s,prefix,x+w-1,y-1),
        mvp_cell(s,prefix,x-1,y),mvp_cell(s,prefix,x,y-1)};
    /* Retain the legacy integer scan. HALF and QUARTER follow AVM at the SB row boundary,
     * where above MVP samples (unlike mode-context samples) use an 8x8 grid. */
    const SvtAv2MotionCell* candidates[9] = {spatial[0],spatial[1],spatial[2],spatial[3],
        mvp_cell(s, prefix,x-1,y+h),mvp_cell(s, prefix,x+w,y-1),mvp_cell(s, prefix,x-1,y-1),mvp_cell(s, prefix,x-3,y+h-1),mvp_cell(s, prefix,x-3,y)};
    if (s->mv_half) {
        const int32_t sb_mi = 16; /* 64x64 SB, 4x4 MI */
        const int sb_row_boundary = y % sb_mi == 0;
        const int32_t aligned_x = x & ~1;
        const int32_t above_end = sb_row_boundary ? aligned_x + (w > 2 ? w - 2 : 0) : x + w - 1;
        const int32_t above_right = sb_row_boundary ? aligned_x + (w > 2 ? w : 2) : x + w;
        const int32_t above_left = sb_row_boundary ? aligned_x - 2 : x - 1;
        const int32_t outer_left = x - 3 + (w == 1 ? x & 1 : 0);
        candidates[1] = mvp_cell(s, prefix, above_end, y - 1);
        candidates[2] = h > 1 ? spatial[2] : NULL;
        candidates[3] = w > (sb_row_boundary ? 2 : 1) ? mvp_cell(s, prefix, sb_row_boundary ? aligned_x : x, y - 1) : NULL;
        candidates[4] = y % sb_mi + h < sb_mi ? candidates[4] : NULL;
        candidates[5] = sb_row_boundary || x % sb_mi + w < sb_mi ? mvp_cell(s, prefix, above_right, y - 1) : NULL;
        candidates[6] = mvp_cell(s, prefix, above_left, y - 1);
        candidates[7] = mvp_cell(s, prefix, outer_left, y + h - 1);
        candidates[8] = h > 1 ? mvp_cell(s, prefix, outer_left, y) : NULL;
    }
    if (index && (s->temporal_mvp || index > 3u || index > 1u + s->max_drl_bits_minus_one ||
            s->mv_half != 2u || (s->two_refs && !projected) ||
            b->w != b->h || (b->w != 16u && b->w != 32u && b->w != 64u) ||
            b->x % b->w || b->y % b->h))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const int same_ref = s->num_same_ref_compound && !s->two_refs;
    if (s->drl_reorder || s->enable_refmvbank || same_ref) {
        int32_t mv[6][2];
        const uint32_t weight = !(y % 16 == 0 && x % 2 != 0);
        uint32_t comparisons = 0u;
        uint32_t count = motion_spatial_stack(candidates, rank, s->drl_reorder, mv, weight,
            s->enable_refmvbank || same_ref ? 9u : 7u, &comparisons, same_ref);
        const uint32_t spatial_count = count;
        if (s->enable_refmvbank && index >= count) {
            SvtAv2RefMvBank scratch;
            const SvtAv2RefMvQueue* queue =
                &motion_bank_for_block(s, b, prefix, &scratch)->single[rank];
            const int32_t scale = projected ? 8 : 1 << s->mv_half;
            for (uint32_t i = queue->count; i && count <= index; --i) {
                const int32_t mx = queue->mv[i - 1u][0], my = queue->mv[i - 1u][1];
                if (motion_stack_position(mv, count, mx, my, &comparisons) != count) continue;
                const int32_t ref_x = (int32_t)b->x + mx / scale;
                const int32_t ref_y = (int32_t)b->y + my / scale;
                if (ref_x <= -(int32_t)b->w || ref_y <= -(int32_t)b->h ||
                    ref_x >= (int32_t)s->cols * 4 || ref_y >= (int32_t)s->rows * 4) continue;
                mv[count][0] = mx;
                mv[count++][1] = my;
            }
        }
        if (index < count) {
            *out_x = clamp_mv(mv[index][0], left, right);
            *out_y = clamp_mv(mv[index][1], top, bottom);
            for (uint32_t i = 0u; i < index; ++i)
                if (*out_x == clamp_mv(mv[i][0], left, right) && *out_y == clamp_mv(mv[i][1], top, bottom))
                    return SVT_AV2_ENTROPY_ERROR_RANGE;
            if (mvp_source) *mvp_source = index >= spatial_count;
            return 0;
        }
    }
    if (index) {
        /* Distinct direct entries from the first four positions precede
         * fallback neighbours, projections and the global zero candidate. */
        uint32_t found = 0u;
        int32_t candidate_x[4], candidate_y[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            const SvtAv2MotionCell* c = candidates[i];
            if (!c || (c->is_inter != reference_plus_one && !(projected && c->is_inter == 3u)))
                continue;
            const int second = c->is_inter == 3u && rank == 1u;
            const int32_t cand_x = second ? c->second_x : c->mv_x;
            const int32_t cand_y = second ? c->second_y : c->mv_y;
            uint32_t earlier = 0u;
            while (earlier < found && (candidate_x[earlier] != cand_x || candidate_y[earlier] != cand_y))
                ++earlier;
            if (earlier != found) continue;
            if (found == index) {
                *out_x = clamp_mv(cand_x, left, right);
                *out_y = clamp_mv(cand_y, top, bottom);
                for (uint32_t j = 0u; j < found; ++j)
                    if (*out_x == clamp_mv(candidate_x[j], left, right) && *out_y == clamp_mv(candidate_y[j], top, bottom))
                        return SVT_AV2_ENTROPY_ERROR_RANGE;
                return 0;
            }
            candidate_x[found] = cand_x;
            candidate_y[found++] = cand_y;
        }
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    }
    int32_t px = 0, py = 0;
    TemporalMvpVector temporal;
    int temporal_wins = 0;
    const int have_temporal = projected && s->temporal_mvp &&
        motion_temporal_candidate(s, x, y, w, h, rank, &temporal);
    const SvtAv2MotionCell* first = NULL;
    /* For one-sided references at distance <=2, TMVP precedes even the
     * immediate neighbours. Otherwise it follows the first six direct
     * positions and precedes above-left, outer-left and all derived SMVP. */
    const uint32_t temporal_position = !s->opposite_directions && s->ref_distance[rank] <= 2u ? 0u : 6u;
    for (uint32_t i = 0u; i < 9u; ++i) {
        if (have_temporal && i == temporal_position) { temporal_wins = 1; break; }
        const SvtAv2MotionCell* candidate = candidates[i];
        if (candidate == NULL || !candidate->is_inter) continue;
        if (!projected || candidate->is_inter == 3u || candidate->is_inter == reference_plus_one) { first = candidate; break; }
        /* AVM derives spatial predictors only from references on the same temporal side. */
        if (!s->opposite_directions && first == NULL) first = candidate;
    }
    if (temporal_wins) {
        if (mvp_source) *mvp_source = 4u;
        px = temporal.col;
        py = temporal.row;
    } else if (first != NULL) {
        const int second = first->is_inter == 3u && rank == 1u;
        px = second ? first->second_x : first->mv_x;
        py = second ? first->second_y : first->mv_y;
        if (projected && first->is_inter != 3u && first->is_inter != reference_plus_one) {
            const uint32_t from = s->ref_distance[first->is_inter - 1u], to = s->ref_distance[rank];
            if (!svt_av2_mvp_project_q3_range(s->wide_motion, px, to, from, &px) || !svt_av2_mvp_project_q3_range(s->wide_motion, py, to, from, &py))
                return SVT_AV2_ENTROPY_ERROR_RANGE;
        }
    }
    if (s->global_motion[rank].zoom && !temporal_wins && (!first || first->global_motion)) {
        svt_av2_global_motion_vector(&s->global_motion[rank], b->x, b->y, b->w, b->h, &px, &py);
        if (projected) { px *= 2; py *= 2; }
    }
    *out_x = clamp_mv(px, left, right);
    *out_y = clamp_mv(py, top, bottom);
    return 0;
}

int svt_av2_motion_predict_index(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    uint32_t rank, uint32_t index, const SvtAv2MotionPrefix* prefix, int32_t* out_x, int32_t* out_y) {
    return motion_predict_index(s, b, rank, index, prefix, out_x, out_y, NULL);
}

int svt_av2_motion_predict(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    uint32_t rank, const SvtAv2MotionPrefix* prefix, int32_t* out_x, int32_t* out_y) {
    return svt_av2_motion_predict_index(s, b, rank, 0u, prefix, out_x, out_y);
}

/* AVM setup_ref_mv_list puts the first direct pair ahead of derived SMVP
 * when TMVP, reordering and the ref-MV bank are off. At a full SB the above
 * scan is on the preceding row's 8x8 grid, and bottom-left is unavailable.
 * With no pair and no single candidates, the stack starts with the global MV. */
int svt_av2_motion_camera_skip(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    const SvtAv2MotionPrefix* prefix, SvtAv2TileBlockMode* mode) {
    if (!s->camera_skip || !s->skip_mode || b->w != 64u || b->h != 64u ||
        ((b->x | b->y) & 63u) || !s->opposite_directions || !s->two_refs ||
        s->mv_half != 2u || s->ref_distance[0] != s->ref_distance[1] ||
        s->temporal_mvp || s->drl_reorder || s->enable_refmvbank || s->enable_cwp ||
        s->num_same_ref_compound || s->compound_average != 2u ||
        s->global_motion[0].zoom * s->global_motion[1].zoom >= 0)
        return 0;

    const int32_t x = (int32_t)(b->x / 4u), y = (int32_t)(b->y / 4u);
    const SvtAv2MotionCell* candidates[] = {
        mvp_cell(s, prefix, x - 1, y + 15), mvp_cell(s, prefix, x + 14, y - 1),
        mvp_cell(s, prefix, x - 1, y),      mvp_cell(s, prefix, x, y - 1),
        mvp_cell(s, prefix, x + 16, y - 1), mvp_cell(s, prefix, x - 2, y - 1),
        mvp_cell(s, prefix, x - 3, y + 15), mvp_cell(s, prefix, x - 3, y),
    };
    uint32_t singles = 0u;
    const SvtAv2MotionCell* direct = NULL;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(*candidates); ++i) {
        const SvtAv2MotionCell* candidate = candidates[i];
        if (!candidate || !candidate->is_inter) continue;
        if (candidate->is_inter == 3u) {
            /* The nonadjacent positions have extra decoder availability tests. */
            if (i >= 6u) return 0;
            direct = candidate;
            break;
        }
        singles |= candidate->is_inter;
    }
    if (!direct && singles) return 0;

    *mode = (SvtAv2TileBlockMode){.is_inter = 1u, .reference_rank = 2u, .skip_mode = 1u};
    if (direct && !direct->global_motion) {
        mode->mv_x = direct->mv_x;
        mode->mv_y = direct->mv_y;
        mode->second_x = direct->second_x;
        mode->second_y = direct->second_y;
    } else {
        /* A neighbouring GLOBAL_GLOBALMV is re-evaluated at the current block. */
        svt_av2_global_motion_vector(&s->global_motion[0], b->x, b->y, b->w, b->h, &mode->mv_x, &mode->mv_y);
        svt_av2_global_motion_vector(&s->global_motion[1], b->x, b->y, b->w, b->h, &mode->second_x, &mode->second_y);
        mode->mv_x *= 2;
        mode->mv_y *= 2;
        mode->second_x *= 2;
        mode->second_y *= 2;
    }
    const int32_t left = -(x + 20) * 32, top = -(y + 20) * 32;
    const int32_t right = ((int32_t)s->cols - x + 4) * 32;
    const int32_t bottom = ((int32_t)s->rows - y + 4) * 32;
    mode->mv_x = clamp_mv(mode->mv_x, left, right);
    mode->mv_y = clamp_mv(mode->mv_y, top, bottom);
    mode->second_x = clamp_mv(mode->second_x, left, right);
    mode->second_y = clamp_mv(mode->second_y, top, bottom);
    return 1;
}

int svt_av2_motion_skip_matches(const SvtAv2MotionSyntax* s, const SvtAv2BlockView* b,
    const SvtAv2MotionPrefix* prefix, const SvtAv2TileBlockMode* m) {
    SvtAv2TileBlockMode camera;
    if (svt_av2_motion_camera_skip(s, b, prefix, &camera))
        return m->reference_rank == 2u && m->mv_x == camera.mv_x && m->mv_y == camera.mv_y &&
            m->second_x == camera.second_x && m->second_y == camera.second_y;
    if (!(m->mv_x || m->mv_y || m->second_x || m->second_y))
        return !s->global_motion[1].zoom && motion_skip_zero(s, b, prefix);
    if (!s->skip_mode || b->w < 8u || b->h < 8u || !s->two_refs ||
        s->compound_average != 2u || s->ref_distance[0] != s->ref_distance[1] ||
        !s->opposite_directions || s->drl_reorder || s->enable_refmvbank ||
        s->enable_cwp || s->num_same_ref_compound || m->reference_rank != 2u) return 0;
    /* With TMVP and reordering disabled, a direct pair at bottom-left is
     * the first entry of the skip stack. Both logical ranks are fixed. */
    const int32_t x = (int32_t)(b->x / 4u), bottom = (int32_t)((b->y + b->h) / 4u) - 1;
    const SvtAv2MotionCell* left = mvp_cell(s, prefix, x - 1, bottom);
    if (!left || left->is_inter != 3u) return 0;
    int32_t x0, y0, x1, y1;
    return !svt_av2_motion_predict(s, b, 0u, prefix, &x0, &y0) &&
        !svt_av2_motion_predict(s, b, 1u, prefix, &x1, &y1) &&
        x0 == m->mv_x && y0 == m->mv_y && x1 == m->second_x && y1 == m->second_y;
}

int svt_av2_motion_write_block_delta(SvtAv2MotionSyntax* s, SvtAv2EntropyEncoder* e,
    const SvtAv2BlockView* b, const SvtAv2TileBlockMode* m, uint32_t skip_txfm, const int* delta,
    int (*write_tools)(void*, const SvtAv2BlockView*), void* tools) {
    const int projected = s->two_refs && s->ref_distance[0] != 0u;
    const int32_t q3_limit = svt_av2_motion_q3_limit(s->wide_motion);
    const int32_t limit = projected ? q3_limit : s->mv_half == 2u ? q3_limit / 2 : s->mv_half ? 32 : 16;
    if (m->is_inter > 1u || m->mv_x < -limit || m->mv_x > limit || m->mv_y < -limit || m->mv_y > limit)
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const int same_ref = s->num_same_ref_compound && !s->two_refs;
    const uint32_t rank = s->two_refs || same_ref ? m->reference_rank : 0u;
    const int compound = m->is_inter && (s->compound_average || same_ref) && rank == 2u;
    const uint32_t skip_mode = s->skip_mode ? m->skip_mode : 0u;
    if (m->cwp_index && (!compound || !s->enable_cwp || !s->opposite_directions ||
        s->skip_mode || m->cwp_index > 4u)) return SVT_AV2_ENTROPY_ERROR_RANGE;
    const int mask_allowed = s->enable_masked_compound && compound && !skip_mode && b->w >= 8u && b->h >= 8u;
    if (m->blend_mask && (!mask_allowed || m->cwp_index || m->blend_mask > SVT_AV2_WEDGE_MASK_MAX))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const uint32_t short_side = b->w < b->h ? b->w : b->h;
    const uint32_t long_side = b->w > b->h ? b->w : b->h;
    const int compound_allowed = short_side >= 8u || (short_side == 4u && long_side >= 16u);
    if ((compound && !compound_allowed) || (same_ref && !compound && rank != 0u))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (m->global_motion && (!s->global_motion[0].zoom || !m->is_inter || skip_mode ||
        (compound ? !s->global_motion[1].zoom : s->two_refs || rank) ||
        s->mv_half != 2u || short_side < (compound ? 16u : 8u)))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    const int compound_global = compound && (m->global_motion ||
        (!s->global_motion[1].zoom && !(m->mv_x || m->mv_y || m->second_x || m->second_y)));
    const int interintra_allowed = s->enable_interintra && m->is_inter && !compound && !skip_mode &&
        !m->bawp && long_side <= 64u && (short_side >= 8u || (short_side == 4u && long_side >= 16u));
    const int bawp_allowed = s->enable_bawp && m->is_inter && !compound && !skip_mode && short_side >= 8u;
    if ((m->bawp && (!bawp_allowed || m->bawp > 3u)) || (m->bawp_chroma && !m->bawp))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (m->interintra && (!interintra_allowed || m->interintra > 4u))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (m->drl_index && (!m->is_inter || compound || skip_mode || m->drl_index > 3u ||
        m->drl_index > 1u + s->max_drl_bits_minus_one))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (m->integer_mv && (!m->is_inter || compound || skip_mode || !s->flex_mv_precision || s->mv_half != 2u))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (s->enable_refmvbank && !((b->x | b->y) & 63u))
        motion_bank_begin(s, &s->bank, b->x / 4u, b->y / 4u);
    if (skip_mode && (skip_mode > 1u || !m->is_inter || (s->two_refs && !compound) ||
        !svt_av2_motion_skip_matches(s, b, NULL, m))) return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (s->two_refs && ((!compound && rank > m->is_inter) || ((!projected || !m->is_inter) && (m->mv_x || m->mv_y))))
        return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (projected && m->is_inter) {
        const int square = b->w == b->h &&
            (b->w == 8u || b->w == 16u || b->w == 32u || b->w == 64u);
        const int rect = (b->w == 32u && b->h == 16u) || (b->w == 16u && b->h == 32u) ||
            (b->w == 64u && b->h == 32u) || (b->w == 32u && b->h == 64u) ||
            (b->w == 16u && b->h == 8u && (b->y / 4u + 2u == s->rows) && (s->rows & 15u)) ||
            (b->w == 64u && (b->h == 16u || b->h == 8u) && (s->rows & 15u) &&
             (b->y / 64u == s->rows / 16u));
        if (s->mv_half != 2u || !(square || rect) || b->x % b->w || b->y % b->h)
            return SVT_AV2_ENTROPY_ERROR_RANGE;
    }
    const uint8_t reference_plus_one = m->is_inter ? (uint8_t)(same_ref && skip_mode ? 3u : 1u + rank) : 0u;
    const int32_t x = (int32_t)(b->x / 4u), y = (int32_t)(b->y / 4u);
    const int32_t w = (int32_t)(b->w / 4u), h = (int32_t)(b->h / 4u);
    /* av2_get_intra_inter_context uses the first two available spatial entries. */
    const SvtAv2MotionCell* neigh[4] = {cell(s,x-1,y+h-1),cell(s,x+w-1,y-1),cell(s,x-1,y),cell(s,x,y-1)};
    uint32_t count = 0, intra = 0;
    for (uint32_t i = 0; i < 4u && count < 2u; ++i)
        if (neigh[i]) { ++count; intra += !neigh[i]->is_inter; }
    const uint32_t ictx = count == 2u ? (intra == 2u ? 3u : intra) : (intra ? 2u : 0u);
    const SvtAv2MotionCell* spatial[4] = {cell(s,x-1,y+h-1),cell(s,x+w-1,y-1),cell(s,x-1,y),cell(s,x,y-1)};
    uint32_t left = 0, above = 0, any_new = 0;
    for (uint32_t i = 0; i < 4u; ++i) if (spatial[i] && spatial[i]->is_inter &&
        ((!s->two_refs && !same_ref) || spatial[i]->is_inter == reference_plus_one ||
            (!compound && spatial[i]->is_inter == 3u))) {
        if (i == 0u || i == 2u) left = 1u; else above = 1u;
        /* NEAR_NEWMV contributes NEW only to its second single-reference stack. */
        if (compound || spatial[i]->is_inter != 3u || rank == 1u)
            any_new |= spatial[i]->is_new;
    }
    const uint32_t ctx = left + above + 2u * any_new;
    int32_t dx = 0, dy = 0;
    uint32_t mvp_source[2] = {0u, 0u};
    if (m->is_inter && !compound && !skip_mode && !m->global_motion) {
        int32_t px, py;
        const int pred = motion_predict_index(s, b, rank, m->drl_index, NULL, &px, &py, &mvp_source[0]);
        if (pred != 0) return pred;
        if (m->integer_mv) {
            if (!svt_av2_motion_integer_delta(m->mv_x, px, projected, &dx) ||
                !svt_av2_motion_integer_delta(m->mv_y, py, projected, &dy) || (!dx && !dy))
                return SVT_AV2_ENTROPY_ERROR_RANGE;
        } else if (projected) {
            if (!svt_av2_mvp_quarter_delta_range(s->wide_motion, m->mv_x, px, &dx) || !svt_av2_mvp_quarter_delta_range(s->wide_motion, m->mv_y, py, &dy))
                return SVT_AV2_ENTROPY_ERROR_RANGE;
        } else {
            dx = m->mv_x - px; dy = m->mv_y - py;
        }
    }
    uint32_t is_new = m->is_inter && (dx != 0 || dy != 0);
    uint32_t amvd_index = 0u;
    int st = 0;
    if (s->skip_mode && b->w >= 8u && b->h >= 8u) {
        uint32_t ctx_mode = 0u;
        count = 0u;
        for (uint32_t i = 0u; i < 4u && count < 2u; ++i)
            if (neigh[i]) { ++count; ctx_mode += neigh[i]->skip_mode; }
        static const uint16_t mode_skip_cdf[3] = {30964,21769,12484};
        st = symbol(e, mode_skip_cdf[ctx_mode], SVT_AV2_MODEL_SKIP_MODE + ctx_mode, skip_mode);
    }
    if (st == 0 && !skip_mode)
        st = symbol(e, inter_cdf[ictx], SVT_AV2_MODEL_INTRA_INTER + ictx, m->is_inter);
    uint32_t skip_ctx = 0;
    count = 0;
    for (uint32_t i = 0; i < 4u && count < 2u; ++i)
        if (neigh[i]) { ++count; skip_ctx += neigh[i]->skip_txfm; }
    static const uint16_t skip_cdf[6] = {25865,14316,4598,25612,12366,3320};
    if (skip_mode) skip_ctx += 3u;
    if (st == 0 && m->is_inter) st = symbol(e, skip_cdf[skip_ctx], SVT_AV2_MODEL_SKIP + skip_ctx, skip_txfm);
    if (st == 0 && write_tools) st = write_tools(tools, b);
    if (!st && delta) {
        static const uint16_t delta_cdf[7] = {16594,23325,26424,28225,29358,30099,30613};
        const uint32_t dq = (uint32_t)abs(*delta)/4u;
        if (*delta%4 || dq>=7u) return SVT_AV2_ENTROPY_ERROR_RANGE;
        st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_VIDEO_DELTA_Q, delta_cdf, 8u, dq);
        if (!st && dq) st=svt_av2_entropy_encode_bit(e, *delta<0);
    }
    if (st == 0 && m->is_inter && (s->compound_average || same_ref) && compound_allowed && !skip_mode) {
        unsigned type[2] = {0,0}, n = 0;
        for (unsigned i=0; i<4 && n<2; ++i) if (neigh[i]) type[n++]=neigh[i]->is_inter;
        /* For the distinct pair, rank zero is future and rank one past. */
        unsigned cc;
        if (!n) cc=1u;
        else if (n==1u) cc=type[0]==3u ? 3u : !same_ref && type[0]==1u;
        else if (type[0]!=3u && type[1]!=3u) cc=!same_ref && ((type[0]==1u) ^ (type[1]==1u));
        else if (type[0]==3u && type[1]==3u) cc=4u;
        else cc=2u+(type[type[0]==3u] != (same_ref ? 1u : 2u));
        static const uint16_t comp[5] = {26924,25000,17949,13581,7034};
        st = symbol(e, comp[cc], SVT_AV2_MODEL_COMP_INTER + cc, (unsigned)compound);
    }
    if (!st && compound && !skip_mode) {
        static const uint16_t types[5][4] = {
            {12177,20001,23193,24448},{21192,25117,27806,27948},{26779,28724,30192,30249},
            {12506,17871,21295,21389},{16948,20335,22582,22617}};
        const int near = !compound_global;
        if (ctx >= 5u) return SVT_AV2_ENTROPY_ERROR_RANGE;
        /* With one logical reference both ranks are implicit. A distinct
         * pair must reject rank zero for the second reference. */
        if (s->two_refs && s->num_same_ref_compound) {
            uint32_t rank0 = 0u, rank1 = 0u;
            for (uint32_t i = 0u, n = 0u; i < 4u && n < 2u; ++i) {
                if (!neigh[i]) continue;
                ++n;
                rank0 += neigh[i]->is_inter == 1u || neigh[i]->is_inter == 3u;
                rank1 += neigh[i]->is_inter >= 2u;
            }
            const uint32_t ref_ctx = rank0 > rank1 ? 2u : rank0 == rank1 ? 1u : 0u;
            static const uint16_t first_cdf[3] = {9272u,1385u,521u};
            static const uint16_t second_cdf[3] = {30729u,30432u,11634u};
            if (s->num_same_ref_compound == 2u)
                st = symbol(e, first_cdf[ref_ctx], SVT_AV2_MODEL_COMP_REF0 + ref_ctx, 1u);
            if (!st) st = symbol(e, second_cdf[ref_ctx], SVT_AV2_MODEL_COMP_REF1_SAME_SIDE + ref_ctx, 0u);
        }
        if (near) {
            int32_t x0, y0;
            if (motion_predict_index(s,b,0,0,NULL,&x0,&y0,&mvp_source[0]) || x0 != m->mv_x || y0 != m->mv_y)
                return SVT_AV2_ENTROPY_ERROR_RANGE;
            if (same_ref) {
                dx = m->second_x - x0;
                dy = m->second_y - y0;
                if (!dx && !dy) return SVT_AV2_ENTROPY_ERROR_RANGE;
                mvp_source[1] = mvp_source[0];
            } else {
                int32_t x1, y1;
                if (motion_predict_index(s,b,1,0,NULL,&x1,&y1,&mvp_source[1]) ||
                    !svt_av2_mvp_quarter_delta_range(s->wide_motion,m->second_x,x1,&dx) ||
                    !svt_av2_mvp_quarter_delta_range(s->wide_motion,m->second_y,y1,&dy))
                    return SVT_AV2_ENTROPY_ERROR_RANGE;
            }
            is_new = dx != 0 || dy != 0;
        }
        if (same_ref) {
            static const uint16_t cdf[5][3] = {
                {6386u,23344u,23348u},{10945u,24709u,24714u},{11517u,25230u,25258u},
                {7563u,22176u,22180u},{6629u,20955u,20966u}};
            if (!st) st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_COMP_SAME_MODE + ctx, cdf[ctx], 4u, near ? 1u : 2u);
        } else {
            if (!st) st = symbol(e, 24720, SVT_AV2_MODEL_COMP_JOINT, 0u);
            if (!st) st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_COMP_MODE+ctx, types[ctx], 5u, near ? is_new : 3u);
        }
        if (!st && near && is_new && s->video_amvd)
            st = motion_write_amvd_flag(e, neigh, 1u, 1, 0u);
        /* Each reference in these compound modes uses DRL index zero. */
        for (unsigned i = 0; near && i < 2u && !st; ++i)
            st = symbol(e, drl_cdf[ctx], SVT_AV2_MODEL_DRL + ctx, 0u);
    } else if (st == 0 && m->is_inter && s->two_refs && !skip_mode) {
        /* AV2 single-reference rank 0: count the first two line neighbours,
         * counting intra as available but not as a reference. */
        uint32_t rank0 = 0, rank1 = 0;
        count = 0;
        for (uint32_t i = 0; i < 4u && count < 2u; ++i) if (neigh[i]) {
            ++count;
            rank0 += neigh[i]->is_inter == 1u || neigh[i]->is_inter == 3u;
            rank1 += neigh[i]->is_inter >= 2u;
        }
        const uint32_t ref_ctx = rank0 > rank1 ? 2u : rank0 == rank1 ? 1u : 0u;
        static const uint16_t ref_cdf[3] = {26469,13631,2599};
        /* The three contexts do not share training counters. Each model is
         * part of the ordinary frame-local bank and so follows trial rollback. */
        st = symbol(e, ref_cdf[ref_ctx], SVT_AV2_MODEL_SINGLE_REF + ref_ctx, rank == 0u);
    }
    if (st == 0 && skip_mode) st = symbol(e, 21634, SVT_AV2_MODEL_SKIP_DRL, 0u);
    else if (st == 0 && m->is_inter && !compound) {
        st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_INTER_MODE + ctx, mode_cdf[ctx], 3u,
            m->global_motion ? 1u : is_new ? 2u : 0u);
        if (!st && is_new && s->video_amvd) {
            if (s->video_amvd >= 2u && s->mv_half == 2u && !s->flex_mv_precision && (!dx || !dy))
                amvd_index = amvd_quarter_index(dx ? dx : dy);
            if (s->video_amvd == 3u && amvd_index &&
                !amvd_saves_rate(e, neigh, reference_plus_one, dx, dy, s->wide_motion, amvd_index))
                amvd_index = 0u;
            st = motion_write_amvd_flag(e, neigh, reference_plus_one, 0, amvd_index != 0u);
        }
        if (!st && bawp_allowed) st = symbol(e, 26456u, SVT_AV2_MODEL_BAWP, m->bawp != 0u);
        if (!st && m->bawp) {
            const uint32_t bawp_ctx = is_new ? (amvd_index ? 1u : 2u) : 0u;
            static const uint16_t cdf[3] = {26966u, 15275u, 14613u};
            st = symbol(e, cdf[bawp_ctx], SVT_AV2_MODEL_BAWP_EXPLICIT + bawp_ctx, m->bawp > 1u);
            if (!st && m->bawp > 1u)
                st = symbol(e, 21998u, SVT_AV2_MODEL_BAWP_SCALE, m->bawp - 2u);
            if (!st) st = symbol(e, 5121u, SVT_AV2_MODEL_BAWP + 1u, m->bawp_chroma);
        }
        if (!st && interintra_allowed) {
            static const uint16_t use_cdf[4] = {20569,17106,20948,25796};
            static const uint16_t mode_cdfs[4][3] = {{1819,16131,26802},{1442,15840,28441},
                {1995,15814,28221},{3564,15440,28048}};
            const uint32_t group = short_side < 8u ? 0u : short_side < 16u ? 1u : short_side < 32u ? 2u : 3u;
            st = symbol(e, use_cdf[group], SVT_AV2_MODEL_INTERINTRA_USE + group, m->interintra != 0u);
            if (!st && m->interintra) {
                st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_INTERINTRA_PRED + group, mode_cdfs[group],
                    4u, m->interintra - 1u);
                if (!st && short_side >= 8u)
                    st = symbol(e, 16758u, SVT_AV2_MODEL_INTERINTRA_WEDGE, 0u);
            }
        }
        static const uint16_t* const drl_rows[] = {drl_cdf, drl_second_cdf, drl_third_cdf};
        static const uint32_t drl_models[] = {SVT_AV2_MODEL_DRL, SVT_AV2_MODEL_DRL_SECOND, SVT_AV2_MODEL_DRL_THIRD};
        for (uint32_t i = 0u; !st && !m->global_motion && i <= s->max_drl_bits_minus_one; ++i) {
            const uint32_t row = i < 2u ? i : 2u;
            const uint32_t more = i < m->drl_index;
            st = symbol(e, drl_rows[row][ctx], drl_models[row] + ctx, more);
            if (!more) break;
        }
    }
    if (st == 0 && is_new && s->flex_mv_precision && s->mv_half) {
        uint32_t mpp_ctx = 0u, down_ctx = 0u, n = 0u;
        for (uint32_t i = 0u; i < 4u && n < 2u; ++i) {
            if (!neigh[i] || ((i & 1u) && !(y % 16))) continue;
            ++n;
            if (!neigh[i]->is_inter) continue;
            mpp_ctx += !neigh[i]->integer_mv;
            down_ctx |= neigh[i]->integer_mv;
        }
        static const uint16_t mpp_cdf[3] = {20650, 15758, 4571};
        st = symbol(e, mpp_cdf[mpp_ctx], SVT_AV2_MODEL_PB_MV_MPP + mpp_ctx, !m->integer_mv);
        if (!st && m->integer_mv) {
            static const uint16_t down_cdf[2][2] = {{31340, 32505}, {32197, 32676}};
            st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_PB_MV_DOWN + down_ctx, down_cdf[down_ctx], 3u, 0u);
        }
    }
    const int derive_sign = s->derive_mvd_sign && is_new && m->integer_mv && !m->interintra;
    if (st == 0 && is_new)
        st = amvd_index ? motion_write_amvd_difference(e, amvd_index, dy != 0, dx < 0 || dy < 0) :
            motion_write_difference(e, dx, dy, m->integer_mv ? 0u : s->mv_half, s->wide_motion, derive_sign);
    uint8_t filter = skip_mode ? 2u : 0u;
    if (!st && mask_allowed) {
        static const uint16_t mask_cdf[12] = {17510,10382,8336,6054,5764,7154,15013,8426,8278,4856,3464,5295};
        static const uint8_t ctx_map[3][3] = {{0u,1u,2u},{1u,3u,4u},{2u,4u,5u}};
        uint32_t context[2] = {0u, 0u}, n = 0u;
        for (uint32_t i = 0u; i < 4u && n < 2u; ++i) {
            if (!neigh[i]) continue;
            context[n++] = neigh[i]->is_inter == 3u ? neigh[i]->masked_compound :
                s->opposite_directions && neigh[i]->is_inter == 1u ? 2u : 0u;
        }
        const uint32_t row = ctx_map[context[0]][context[1]] +
            6u * (s->ref_distance[0] == s->ref_distance[1]);
        st = symbol(e, mask_cdf[row], SVT_AV2_MODEL_COMP_MASK_GROUP + row, m->blend_mask != 0u);
        if (!st && m->blend_mask) {
            /* Every compound shape supported here also permits a wedge. */
            st = symbol(e, 16894u, SVT_AV2_MODEL_COMP_MASK_TYPE, m->blend_mask < 3u);
            if (!st) st = m->blend_mask < 3u ? literal(e, m->blend_mask == 2u, 1u) :
                motion_write_wedge(e, m->blend_mask);
        }
    }
    if (m->cwp_index && (compound_global || is_new)) return SVT_AV2_ENTROPY_ERROR_RANGE;
    if (st == 0 && s->enable_cwp && compound && !skip_mode && !compound_global && !is_new && !m->blend_mask) {
        static const uint16_t cwp_cdf[4] = {21704,15990,12544,25638};
        for (uint32_t i = 0u; i < 4u && !st; ++i) {
            const int more = m->cwp_index != i;
            st = symbol(e, cwp_cdf[i], SVT_AV2_MODEL_CWP_INDEX + i, (uint32_t)more);
            if (!more) break;
        }
    }
    if (st == 0 && m->is_inter && !skip_mode && !compound_global && !m->global_motion && s->switchable_filter) {
        /* Filter contexts hide above-SB neighbours. Intra and other
         * references still occupy one of the two available slots. */
        uint32_t filters[2] = {3u, 3u}, n = 0u;
        const uint32_t reference = compound ? 1u : reference_plus_one;
        for (uint32_t i = 0u; i < 4u && n < 2u; ++i) {
            if (!neigh[i] || ((i & 1u) && !(y % 16))) continue;
            if (neigh[i]->is_inter == reference || neigh[i]->is_inter == 3u)
                filters[n] = neigh[i]->interpolation_filter;
            ++n;
        }
        const uint32_t fctx = filters[0] == filters[1] || filters[1] == 3u ? filters[0] :
            filters[0] == 3u ? filters[1] : 3u;
        static const uint16_t cdf[8][2] = {
            {29975,32748},{2076,32703},{19,1768},{17314,27415},
            {31286,31994},{9581,32608},{535,1036},{24819,27722}
        };
        const uint32_t index = 4u * (uint32_t)compound + fctx;
        filter = m->interpolation_flip == 2u ? 1u :
            (s->regular_filter ^ m->interpolation_flip) ? 0u : 2u;
        st = svt_av2_entropy_encode_model(e, SVT_AV2_MODEL_INTER_FILTER + index, cdf[index], 3u, filter);
    }
    if (st == 0) {
        SvtAv2MotionCell value = {m->mv_x,m->mv_y,1u,reference_plus_one,(uint8_t)is_new,(uint8_t)skip_txfm,
            compound ? m->second_x : 0,compound ? m->second_y : 0, filter,(uint8_t)skip_mode,m->integer_mv,
            m->blend_mask != 0u, amvd_index != 0u, (uint8_t)w, (uint8_t)(mvp_source[0] + mvp_source[1]),
            (uint8_t)derive_sign};
        value.global_motion = m->global_motion;
        if (s->enable_refmvbank) motion_bank_record(&s->bank, b, &value);
        for (int32_t yy = y; yy < y + h && yy < (int32_t)s->rows; ++yy)
            for (int32_t xx = x; xx < x + w && xx < (int32_t)s->cols; ++xx)
                s->cells[(size_t)yy * s->cols + (uint32_t)xx] = value;
    }
    return st;
}

int svt_av2_motion_write_block(SvtAv2MotionSyntax* s, SvtAv2EntropyEncoder* e,
    const SvtAv2BlockView* b, const SvtAv2TileBlockMode* m, uint32_t skip_txfm) {
    return svt_av2_motion_write_block_delta(s,e,b,m,skip_txfm,NULL,NULL,NULL);
}
