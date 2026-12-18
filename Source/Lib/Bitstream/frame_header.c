/*
 * SVT-AV2 - minimal AV2 frame header writer (T005). See frame_header.h for the
 * frozen M1 bit layout and the spec references.
 */
#include "frame_header.h"

#define SVT_AV2_FRAME_DEFAULT_BASE_Q_IDX 100u

/* MAX_TILE_COLS / MAX_TILE_ROWS (spec 5.18.7.3; AVM avm/av2/common/enums.h:193-194). */
#define SVT_AV2_FRAME_MAX_TILE_COLS 64u
#define SVT_AV2_FRAME_MAX_TILE_ROWS 64u

/* tile_log2(blk, target) = smallest k with blk << k >= target (spec 5.18.7.3;
 * AVM avm/av2/common/tile_common.h:99-104). */
static uint32_t frame_tile_log2(uint32_t blk_size, uint32_t target) {
    uint32_t k = 0;
    while ((blk_size << k) < target) {
        ++k;
    }
    return k;
}

static uint32_t frame_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

void svt_av2_frame_header_config_default(SvtAv2FrameHeaderConfig* cfg,
                                         uint32_t width, uint32_t height) {
    if (cfg == NULL) {
        return;
    }
    cfg->tile_cols_log2 = 0u;
    cfg->frame_width = width;
    cfg->frame_height = height;
    cfg->base_q_idx = SVT_AV2_FRAME_DEFAULT_BASE_Q_IDX;
    cfg->frame_width_bits_minus_1 = 0u; /* 0 => derive from frame_width */
    cfg->frame_height_bits_minus_1 = 0u;
    cfg->sb_shift = SVT_AV2_FRAME_SB_SHIFT_64;
    cfg->multi_frame = 0u;
    cfg->paired_role = 0u;
    cfg->order_hint = 0u;
    cfg->order_hint_bits = 8u;
    cfg->max_drl_bits_minus_one = 0u;
    cfg->drl_reorder = 0u;
    cfg->enable_refmvbank = 0u;
    cfg->num_same_ref_compound = 0u;
    cfg->enable_mvd_sign_derive = 0u;
    cfg->enable_inter_ddt = 0u;
    cfg->disable_inter_screen = 0u;
    cfg->video_bawp = 0u;
    cfg->video_parity_hiding = cfg->allow_parity_hiding = 0u;
    cfg->video_tcq = cfg->use_tcq = 0u;
    cfg->flex_mv_precision = 0u;
    cfg->video_cwp = 0u;
    cfg->video_inter_ist = 0u;
    cfg->short_refresh = 0u;
    cfg->video_masked_compound = 0u;
    cfg->video_cctx = 0u;
    cfg->video_interintra = 0u;
    cfg->video_amvd = 0u;
    cfg->tx_part_select = 0u;
    cfg->reduced_tx_set = 0u;
    cfg->inter_frame = 0u;
    cfg->mv_half = 0u;
    cfg->wide_motion = 0u;
    cfg->switchable_filter = 0u;
    cfg->skip_mode = 0u;
    cfg->regular_filter = 0u;
    cfg->sharp_filter = 0u;
    cfg->retain_reference = 0u;
    cfg->dual_ref = 0u;
    cfg->refresh_mask = 0u;
    cfg->reference_slot = cfg->secondary_slot = cfg->pyramid_slots = cfg->compound_average = cfg->inter_intra_search = 0u;
    cfg->logical_ref_count = 0u;
    cfg->ref_distance[0] = cfg->ref_distance[1] = 0u;
    cfg->primary_models = NULL;
    cfg->primary_model_rank = 0u;
    cfg->enable_ref_frame_mvs = cfg->reduced_ref_frame_mvs_mode = cfg->allow_ref_frame_mvs = 0u;
    cfg->temporal_mvp = NULL;
    cfg->enable_global_motion = 0u;
    cfg->global_motion[0] = cfg->global_motion[1] = (SvtAv2GlobalMotion){0};
    cfg->bit_depth = 8u;
    cfg->chroma_format = 1u;
    cfg->m5_intra_modes = 0u;
    cfg->partition_decisions = NULL;
    cfg->partition_decision_count = 0u;
    cfg->entropy_adaptation = 0u;
    cfg->enable_mrls = 0u;
    cfg->enable_cfl_intra = 0u;
    cfg->enable_intra_ist = 0u;
    cfg->enable_ibp = 0u;
    cfg->uv_delta_q = 0;
    cfg->sb_qindex=NULL;
    cfg->qm_level = cfg->qm_uv_level = 0u;
    cfg->enable_intra_edge_filter = 0u;
    cfg->enable_mhccp = 0u;
    cfg->ccso64 = NULL;
    cfg->video_ccso = 0u;
    cfg->gdf_flags = NULL;
    cfg->enable_gdf = cfg->gdf_code = 0u;
    cfg->enable_cdef = cfg->cdef_primary = 0u;
    cfg->enable_pc_wiener = 0u;
    cfg->video_restoration = 0u;
    cfg->pc_wiener_unit = 0u;
    memset(cfg->pc_wiener_none_mask, 0, sizeof(cfg->pc_wiener_none_mask));
    cfg->deblock_y = 0u;cfg->deblock_delta = 0;cfg->deblock_delta_h = 0;
}

/* ceil_log2(v) for v >= 1: the number of bits needed for v - 1. Mirrors
 * sequence_header.c's seq_bits_for_value(). */
static uint32_t frame_bits_for_value(uint32_t value) {
    uint32_t bits = 1;
    while ((value >> bits) != 0u) {
        ++bits;
    }
    return bits;
}

void svt_av2_frame_header_sb_grid(const SvtAv2FrameHeaderConfig* cfg,
                                  uint32_t* sb_cols,
                                  uint32_t* sb_rows) {
    if (cfg == NULL) {
        return;
    }
    /* miCols = 2 * ((frameWidth + 7) >> 3) = ceil(frameWidth / 4) in 4x4 units
     * (spec 5.18.7.3). */
    const uint32_t sb_size = 1u << cfg->sb_shift;
    const uint32_t mi_cols = 2u * ((cfg->frame_width + 7u) >> 3);
    const uint32_t mi_rows = 2u * ((cfg->frame_height + 7u) >> 3);
    if (sb_cols != NULL) {
        *sb_cols = (mi_cols + sb_size - 1u) >> cfg->sb_shift;
    }
    if (sb_rows != NULL) {
        *sb_rows = (mi_rows + sb_size - 1u) >> cfg->sb_shift;
    }
}

uint32_t svt_av2_frame_header_tile_params_bits(const SvtAv2FrameHeaderConfig* cfg) {
    if (cfg == NULL) {
        return SVT_AV2_FRAME_TILE_PARAMS_ERROR;
    }
    uint32_t sb_cols = 0;
    uint32_t sb_rows = 0;
    svt_av2_frame_header_sb_grid(cfg, &sb_cols, &sb_rows);
    if (sb_cols == 0u || sb_rows == 0u) {
        return SVT_AV2_FRAME_TILE_PARAMS_ERROR;
    }

    /* frame_width_bits_minus_1 / frame_height_bits_minus_1 hold "bits - 1"
     * (the field width is one more than the stored value). 0 means "derive
     * from the frame size": ceil_log2(size) - 1. Both are bounded by f(4), so
     * a stored value > 15 cannot be represented at all. */
    uint32_t width_bits_minus_1 = cfg->frame_width_bits_minus_1;
    if (width_bits_minus_1 == 0u) {
        width_bits_minus_1 = frame_bits_for_value(cfg->frame_width) - 1u;
    } else {
        width_bits_minus_1 -= 1u;
    }
    uint32_t height_bits_minus_1 = cfg->frame_height_bits_minus_1;
    if (height_bits_minus_1 == 0u) {
        height_bits_minus_1 = frame_bits_for_value(cfg->frame_height) - 1u;
    } else {
        height_bits_minus_1 -= 1u;
    }
    const uint32_t width_bits = width_bits_minus_1 + 1u;
    const uint32_t height_bits = height_bits_minus_1 + 1u;
    if (width_bits_minus_1 > 15u || height_bits_minus_1 > 15u ||
        cfg->frame_width == 0u || cfg->frame_height == 0u) {
        return SVT_AV2_FRAME_TILE_PARAMS_ERROR;
    }
    const uint32_t width_minus_1 = cfg->frame_width - 1u;
    const uint32_t height_minus_1 = cfg->frame_height - 1u;

    /* seq_level_idx != 31 path. seq_tier is 0 here (all M2 configurations use
     * tier 0): the header writer never emits seq_tier for level < 4 and writes
     * 0 for levels >= 4. */
    const uint32_t sb_size_log2 = cfg->sb_shift + 2u; /* MI_SIZE_LOG2 == 2 */
    const uint32_t max_tile_width_sb = (4u * 4096u) >> sb_size_log2;
    const uint32_t max_tile_area_sb = (4u * (4096u * 2304u)) >> (2u * sb_size_log2 + 2u);

    const uint32_t min_log2_cols = frame_tile_log2(max_tile_width_sb, sb_cols);
    const uint32_t max_log2_cols = frame_tile_log2(1u, frame_min_u32(sb_cols, SVT_AV2_FRAME_MAX_TILE_COLS));
    const uint32_t max_log2_rows = frame_tile_log2(1u, frame_min_u32(sb_rows, SVT_AV2_FRAME_MAX_TILE_ROWS));

    /* minLog2Tiles = Max(minLog2TileCols, tile_log2(maxTileAreaSb, sbRows*sbCols)). */
    uint32_t min_log2_tiles = frame_tile_log2(max_tile_area_sb, sb_rows * sb_cols);
    if (min_log2_cols > min_log2_tiles) {
        min_log2_tiles = min_log2_cols;
    }

    /* uniform_tile_spacing_flag = 1, single tile per axis: tileColsLog2 stops
     * at minLog2TileCols, then tileRowsLog2 = Min(minLog2Tiles - tileColsLog2,
     * maxLog2TileRows). */
    const uint32_t min_log2_rows = (min_log2_tiles > min_log2_cols)
                                       ? (min_log2_tiles - min_log2_cols)
                                       : 0u;
    const uint32_t col_stop = frame_min_u32(min_log2_rows, max_log2_rows);

    uint32_t bits = 1u; /* uniform_tile_spacing_flag */
    if (max_log2_cols > min_log2_cols) {
        bits += 1u; /* first zero terminates the unary increment loop */
    }
    if (max_log2_rows > col_stop) {
        bits += 1u;
    }

    /* The f(4) fields must be able to carry size - 1; sequence_header.c
     * already enforces this, so reaching here with a value that does not fit
     * means a caller built cfg by hand. */
    if (width_minus_1 >= (1u << width_bits) || height_minus_1 >= (1u << height_bits)) {
        return SVT_AV2_FRAME_TILE_PARAMS_ERROR;
    }
    return bits;
}

/* Subexponential coding with the identity transform as the reference. */
static int write_global_delta(SvtAv2BitWriter* bw, int32_t delta, uint32_t limit) {
    if (delta < -(int32_t)limit || delta > (int32_t)limit)
        return SVT_AV2_BW_ERROR_RANGE;
    uint32_t value = (uint32_t)(delta < 0 ? -2 * delta - 1 : 2 * delta);
    uint32_t remaining = 2u * limit + 1u;
    for (uint32_t group = 0u; ; ++group) {
        const uint32_t bits = group ? group + 2u : 3u;
        const uint32_t span = 1u << bits;
        if (remaining <= 3u * span) {
            const uint32_t width = frame_bits_for_value(remaining);
            const uint32_t short_count = (1u << width) - remaining;
            return svt_av2_bit_writer_write_bits(bw,
                value < short_count ? value : value + short_count, width - (value < short_count));
        }
        const int more = value >= span;
        const int error = svt_av2_bit_writer_write_bit(bw, more);
        if (error) return error;
        if (!more) return svt_av2_bit_writer_write_bits(bw, value, bits);
        remaining -= span;
        value -= span;
    }
}

int svt_av2_frame_header_write(SvtAv2BitWriter* bw,
                               const SvtAv2FrameHeaderConfig* cfg) {
    if (bw == NULL || cfg == NULL) {
        return SVT_AV2_BW_ERROR_NULL;
    }
    if (cfg->enable_ref_frame_mvs > 1u ||
        cfg->reduced_ref_frame_mvs_mode > cfg->enable_ref_frame_mvs ||
        cfg->allow_ref_frame_mvs > cfg->enable_ref_frame_mvs)
        return SVT_AV2_BW_ERROR_RANGE;
    if ((cfg->enable_ref_frame_mvs &&
         (cfg->multi_frame != 1u || cfg->sb_shift != SVT_AV2_FRAME_SB_SHIFT_64)) ||
        (cfg->allow_ref_frame_mvs && (!cfg->inter_frame || cfg->logical_ref_count != 2u)))
        return SVT_AV2_BW_ERROR_UNSUPPORTED;
    if (cfg->deblock_y>3u || cfg->deblock_delta< -2 || cfg->deblock_delta>1 ||
        cfg->deblock_delta_h< -2 || cfg->deblock_delta_h>1 ||
        (cfg->deblock_y && cfg->sb_shift!=4u))
        return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->video_ccso > 1u || (cfg->video_ccso && !cfg->multi_frame) ||
        svt_av2_ccso64_validate(cfg->ccso64, cfg->frame_width, cfg->frame_height,
        cfg->bit_depth, cfg->chroma_format) != 0 ||
        (cfg->ccso64 && (cfg->sb_shift != 4u || (cfg->multi_frame &&
            (!cfg->video_ccso || !cfg->inter_frame || cfg->gdf_flags)))))
        return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->inter_frame > 1u || (cfg->inter_frame && !cfg->multi_frame) ||
        (cfg->primary_models != NULL && (!cfg->inter_frame || cfg->entropy_adaptation != 1u)) ||
        (cfg->primary_model_rank && (!cfg->primary_models || cfg->primary_model_rank >= cfg->logical_ref_count)))
        return SVT_AV2_BW_ERROR_UNSUPPORTED;
    if (((cfg->video_parity_hiding || cfg->video_tcq || cfg->flex_mv_precision || cfg->video_cwp ||
          cfg->max_drl_bits_minus_one || cfg->drl_reorder || cfg->enable_refmvbank || cfg->num_same_ref_compound ||
          cfg->video_inter_ist || cfg->video_masked_compound ||
          cfg->video_cctx || cfg->video_interintra || cfg->video_amvd || cfg->video_bawp ||
          cfg->enable_mvd_sign_derive || cfg->enable_inter_ddt) && !cfg->multi_frame) ||
        cfg->video_parity_hiding > 1u || cfg->allow_parity_hiding > cfg->video_parity_hiding ||
        cfg->video_tcq > 1u || cfg->use_tcq > cfg->video_tcq ||
        (cfg->use_tcq && cfg->allow_parity_hiding) || cfg->max_drl_bits_minus_one > 4u || cfg->drl_reorder > 2u ||
        cfg->enable_refmvbank > 1u || cfg->num_same_ref_compound > 2u ||
        (cfg->enable_refmvbank && cfg->sb_shift != SVT_AV2_FRAME_SB_SHIFT_64) ||
        cfg->enable_mvd_sign_derive > 1u || cfg->enable_inter_ddt > 1u || cfg->disable_inter_screen > 1u ||
        (cfg->disable_inter_screen && (!cfg->inter_frame || !cfg->mv_half)) ||
        cfg->flex_mv_precision > 2u || cfg->video_cwp > 6u || cfg->video_inter_ist > 5u ||
        cfg->video_masked_compound > 4u || cfg->video_cctx > 8u ||
        cfg->video_interintra > 6u || cfg->video_amvd > 3u || cfg->video_bawp > 6u ||
        (cfg->tx_part_select && (cfg->tx_part_select > 1u || !cfg->inter_frame ||
            !cfg->entropy_adaptation || cfg->sb_shift != 4u)) ||
        (cfg->short_refresh && (cfg->short_refresh > 1u || !cfg->multi_frame || !cfg->pyramid_slots ||
         (cfg->refresh_mask & (cfg->refresh_mask - 1u)))))
        return SVT_AV2_BW_ERROR_RANGE;
    const int hidden = cfg->paired_role == SVT_AV2_HIDDEN_ANCHOR ||
        cfg->paired_role == SVT_AV2_HIDDEN_MIDPOINT || cfg->paired_role == SVT_AV2_HIDDEN_BRANCH;
    if (cfg->paired_role > SVT_AV2_HIDDEN_BRANCH || (cfg->paired_role && (!cfg->multi_frame || !cfg->inter_frame ||
        !cfg->dual_ref || (hidden ? (!cfg->refresh_mask || (cfg->refresh_mask & (cfg->refresh_mask - 1u))) : cfg->refresh_mask != 0u)))) return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->mv_half > 2u || cfg->retain_reference > 1u || cfg->sharp_filter > 1u ||
        (cfg->wide_motion && cfg->mv_half != 2u) ||
        (cfg->wide_motion > 2u && (cfg->wide_motion < 64u || cfg->wide_motion > 504u)) ||
        cfg->regular_filter > 1u || (cfg->regular_filter && (!cfg->sharp_filter || cfg->mv_half != 2u)) ||
        cfg->switchable_filter > 1u || (cfg->switchable_filter && (!cfg->inter_frame || cfg->mv_half != 2u)) ||
        cfg->skip_mode > 1u || (cfg->skip_mode && (!cfg->inter_frame || cfg->mv_half != 2u ||
            (cfg->logical_ref_count == 2u && cfg->compound_average != 2u))) ||
        cfg->compound_average > 2u || (cfg->compound_average && (cfg->logical_ref_count != 2u ||
            cfg->ref_distance[0] != cfg->ref_distance[1] || cfg->paired_role < SVT_AV2_ONLY_MIDPOINT)) ||
        (cfg->pyramid_slots && ((cfg->pyramid_slots < 4u || cfg->pyramid_slots > 6u) || !cfg->dual_ref)) ||
        cfg->dual_ref > 1u || cfg->refresh_mask > (cfg->pyramid_slots ? (1u<<cfg->pyramid_slots)-1u : 3u) ||
        cfg->reference_slot > (cfg->pyramid_slots ? cfg->pyramid_slots-1u : 1u) ||
        (cfg->pyramid_slots && cfg->logical_ref_count == 2u &&
            (cfg->secondary_slot >= cfg->pyramid_slots || cfg->secondary_slot == cfg->reference_slot)) ||
        cfg->logical_ref_count > 2u)
        return SVT_AV2_BW_ERROR_RANGE;
    if (((cfg->mv_half || cfg->retain_reference) && !cfg->inter_frame) ||
        (cfg->sharp_filter && !cfg->mv_half) ||
        (cfg->dual_ref && (!cfg->multi_frame || cfg->retain_reference)) ||
        ((cfg->refresh_mask || cfg->reference_slot) && (!cfg->dual_ref || !cfg->inter_frame)) ||
        (cfg->logical_ref_count == 2u && (!cfg->dual_ref || !cfg->inter_frame)))
        return SVT_AV2_BW_ERROR_UNSUPPORTED;
    if ((cfg->bit_depth != 8u && cfg->bit_depth != 10u) ||
        (cfg->chroma_format != 1u && !(cfg->bit_depth == 10u && cfg->chroma_format == 3u)))
        return SVT_AV2_BW_ERROR_UNSUPPORTED;
    if (cfg->base_q_idx == 0u || cfg->base_q_idx > (cfg->bit_depth == 10u ? 511u : 255u)) {
        /* Nonzero actual qindex keeps coded_lossless false. The field is
         * eight bits at depth 8, nine bits at depth 10. */
        return SVT_AV2_BW_ERROR_RANGE;
    }
    if (cfg->qm_uv_level && (!cfg->qm_level || cfg->qm_uv_level == 1u ||
        cfg->qm_uv_level == 11u || cfg->qm_uv_level > 12u)) return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->qm_level == 1u || cfg->qm_level == 11u || cfg->qm_level > 12u || cfg->entropy_adaptation > 1u || cfg->enable_mrls > 1u || cfg->enable_mhccp > 1u ||
        !svt_av2_frame_header_video_cfl_valid(cfg)) return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->enable_gdf > 1u || cfg->gdf_code > 16u || (cfg->gdf_code && (!cfg->enable_gdf ||
        (cfg->inter_frame && !cfg->multi_frame) || cfg->sb_shift != 4u)) || (cfg->enable_gdf && !cfg->multi_frame && !cfg->gdf_code))
        return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->enable_cdef > 1u || (cfg->enable_cdef && !cfg->multi_frame) ||
        cfg->cdef_primary > 15u || (cfg->cdef_primary &&
            (cfg->chroma_format != 1u || (cfg->multi_frame && !cfg->enable_cdef))))
        return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->pc_wiener_unit && cfg->pc_wiener_unit != 64u && cfg->pc_wiener_unit != 128u &&
        cfg->pc_wiener_unit != 256u) return SVT_AV2_BW_ERROR_RANGE;
    if (cfg->video_restoration > 1u || (cfg->video_restoration && !cfg->multi_frame) ||
        cfg->enable_pc_wiener > 1u || (cfg->enable_pc_wiener &&
        ((cfg->multi_frame && (!cfg->video_restoration || !cfg->inter_frame || cfg->sb_qindex)) ||
         cfg->sb_shift != 4u ||
         (cfg->frame_width & 7u) || (cfg->frame_height & 7u) ||
         cfg->frame_width > 4096u || cfg->frame_height > 2160u))) return SVT_AV2_BW_ERROR_RANGE;
    const uint32_t tile_bits = svt_av2_frame_header_tile_params_bits(cfg);
    if (tile_bits == SVT_AV2_FRAME_TILE_PARAMS_ERROR) {
        return SVT_AV2_BW_ERROR_RANGE;
    }

    int st;

    /* cur_mfh_id, seq_header_id_in_frame_header: both uvlc()==0 -> single "1"
     * bit each. The frame uses the first sequence header (id 0). */
    if ((st = svt_av2_bit_writer_write_uvlc(bw, 0u)) != SVT_AV2_BW_OK) {
        return st;
    }
    if ((st = svt_av2_bit_writer_write_uvlc(bw, 0u)) != SVT_AV2_BW_OK) {
        return st;
    }

    if (cfg->inter_frame && (st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0) return st;
    if (cfg->multi_frame != 0u) {
        /* single_picture_header_flag == 0: immediate_output_frame (OLK, not a
         * bridge frame => written) and frame_size_override_flag == 0 so the
         * frame size comes from the sequence header (spec 5.18.2 p.98; AVM
         * decodeframe.c:8100-8102, :8167). order_hint is written below using the sequence
         * header's signalled width. */
        if ((st = svt_av2_bit_writer_write_bit(bw, !hidden)) != SVT_AV2_BW_OK) {
            return st;
        }
        if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != SVT_AV2_BW_OK) {
            return st;
        }
    }

    if (cfg->multi_frame && (!cfg->order_hint_bits || cfg->order_hint_bits > 16u ||
        cfg->order_hint >= (1u << cfg->order_hint_bits))) return SVT_AV2_BW_ERROR_RANGE;
    /* Use the width signalled by this sequence. */
    if (cfg->multi_frame != 0u &&
        (st = svt_av2_bit_writer_write_bits(bw, cfg->order_hint, cfg->order_hint_bits)) != SVT_AV2_BW_OK) return st;

    if (cfg->inter_frame) {
        /* Explicit logical primary with a seed, NONE otherwise. */
        const uint32_t primary = cfg->primary_models ? 16u | cfg->primary_model_rank : 31u;
        if ((st = svt_av2_bit_writer_write_bits(bw, primary, 5u)) != 0) return st;
        const uint32_t ref_slot_bits = cfg->pyramid_slots >= 5u ? 3u : cfg->pyramid_slots ? 2u : 1u;
        if (cfg->short_refresh) {
            if ((st = svt_av2_bit_writer_write_bit(bw, cfg->refresh_mask != 0u)) != 0) return st;
            if (cfg->refresh_mask) {
                uint32_t slot = 0u;
                while (!(cfg->refresh_mask & (1u << slot))) ++slot;
                if ((st = svt_av2_bit_writer_write_bits(bw, slot, ref_slot_bits)) != 0) return st;
            }
        } else if ((st = svt_av2_bit_writer_write_bits(bw,
                       cfg->dual_ref ? cfg->refresh_mask : !cfg->retain_reference,
                       cfg->pyramid_slots ? cfg->pyramid_slots : cfg->dual_ref ? 2u : 1u)) != 0) return st;
        if ((st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0) return st; /* explicit map */
        const uint32_t two_refs = cfg->logical_ref_count == 2u;
        if ((st = svt_av2_bit_writer_write_bits(bw, 1u + two_refs, 3u)) != 0) return st;
        /* ceil(log2(NumRefFrames)) is zero with one slot, one with two. */
        if (cfg->dual_ref && (st = svt_av2_bit_writer_write_bits(bw, cfg->reference_slot, ref_slot_bits)) != 0) return st;
        if (two_refs && (st = svt_av2_bit_writer_write_bits(bw, cfg->pyramid_slots ? cfg->secondary_slot : 1u ^ cfg->reference_slot, ref_slot_bits)) != 0) return st;
        /* AVM reads this after the explicit map and before screen-content flags.
         * SB64 infers sampling step 1; TIP, trajectory and BRU remain disabled. */
        if (cfg->enable_ref_frame_mvs &&
            (st = svt_av2_bit_writer_write_bit(bw, cfg->allow_ref_frame_mvs)) != 0) return st;
        if ((st = svt_av2_bit_writer_write_bit(bw, !cfg->disable_inter_screen)) != 0) return st;
        if (!cfg->disable_inter_screen &&
            (st = svt_av2_bit_writer_write_bit(bw, !cfg->mv_half)) != 0) return st; /* force integer MV */
        if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != 0) return st; /* intrabc */
        /* AV2 v1.0.0: a 1 selects quarter-pel; 0,0 selects half-pel. */
        if (cfg->mv_half == 1u && (st = svt_av2_bit_writer_write_bits(bw, 0u, 2u)) != 0) return st;
        if (cfg->mv_half == 2u && (st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0) return st;
        if ((st = svt_av2_bit_writer_write_bit(bw, cfg->switchable_filter)) != 0) return st;
        if (!cfg->switchable_filter &&
            (st = svt_av2_bit_writer_write_bits(bw, cfg->regular_filter ? 0u : cfg->sharp_filter ? 2u : 3u, 2u)) != 0)
            return st;
    } else {
    /* screen_content_params(): seq_force_screen_content_tools == SELECT, so one
     * bit; value 0 also forces force_integer_mv = 0 (no further bits). */
    if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != SVT_AV2_BW_OK) {
        return st;
    }
    /* intrabc_params(): allow_intrabc = 0. */
    if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != SVT_AV2_BW_OK) {
        return st;
    }
    }
    /* R7 frame-local adaptation; PRIMARY_REF_NONE still resets each frame. */
    if ((st = svt_av2_bit_writer_write_bit(bw, !cfg->entropy_adaptation)) != SVT_AV2_BW_OK) {
        return st;
    }

    /* Single tile: each available unary increment loop stops at its FIRST
     * zero. Its maximum number of iterations is not its encoded length. */
    if ((st = svt_av2_bit_writer_write_bit(bw, 1u)) != SVT_AV2_BW_OK) {
        return st;
    }
    if (cfg->tile_cols_log2) {
        if (cfg->tile_cols_log2 > 3u || cfg->multi_frame || cfg->inter_frame ||
            cfg->frame_width < (128u << cfg->tile_cols_log2) || cfg->frame_height <= 64u)
            return SVT_AV2_BW_ERROR_RANGE;
        for (uint32_t i=0; i<cfg->tile_cols_log2; ++i)
            if ((st=svt_av2_bit_writer_write_bit(bw, 1u)) != 0) return st;
    }
    for (uint32_t i = 1u; i < tile_bits; ++i) {
        if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != SVT_AV2_BW_OK) {
            return st;
        }
    }
    /* Single-picture syntax infers average CDF. Four bytes delimit each tile except the last. */
    if (cfg->tile_cols_log2 && (st=svt_av2_bit_writer_write_bits(bw, 3u, 2u)) != 0) return st;

    /* quantization_params(): base_q_idx is f(BitDepth == 8 ? 8 : 9). No delta_q
     * because y_dc_delta_q_enabled/uv_*_delta_q_enabled are all 0 (T004). */
    if ((st = svt_av2_bit_writer_write_bits(bw, cfg->base_q_idx, cfg->bit_depth == 10u ? 9u : 8u)) !=
        SVT_AV2_BW_OK) {
        return st;
    }
    /* segmentation_params(): segmentation_enabled = 0. */
    if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != SVT_AV2_BW_OK) {
        return st;
    }
    /* Closed-loop KEY resets the decoder's predefined matrices. */
    if ((st = svt_av2_bit_writer_write_bit(bw, cfg->qm_level != 0u)) != 0) return st;
    if (cfg->qm_level) {
        if ((st = svt_av2_bit_writer_write_bits(bw, cfg->qm_level, 4u)) != 0) return st;
        const unsigned same=!cfg->qm_uv_level || cfg->qm_uv_level==cfg->qm_level;
        if ((st=svt_av2_bit_writer_write_bit(bw,same)) != 0) return st;
        if (!same && (st=svt_av2_bit_writer_write_bits(bw,cfg->qm_uv_level,4u)) != 0) return st;
    }
    if ((st=svt_av2_bit_writer_write_bit(bw,cfg->sb_qindex!=NULL)) != 0) return st;
    if (cfg->sb_qindex && (st=svt_av2_bit_writer_write_bits(bw,2u,2u)) != 0) return st;
    if (cfg->video_tcq && (st = svt_av2_bit_writer_write_bit(bw, cfg->use_tcq)) != 0) return st;
    if (cfg->video_parity_hiding && !cfg->use_tcq &&
        (st = svt_av2_bit_writer_write_bit(bw, cfg->allow_parity_hiding)) != 0)
        return st;
    /* AVM Y direction flags, UV flags, V delta, then H delta/inheritance. */
    if ((st=svt_av2_bit_writer_write_bit(bw,(cfg->deblock_y&1u)!=0u))!=0) return st;
    if ((st=svt_av2_bit_writer_write_bit(bw,(cfg->deblock_y&2u)!=0u))!=0) return st;
    if (cfg->deblock_y) {
        if ((st=svt_av2_bit_writer_write_bits(bw,0u,2u))!=0) return st;
        if (cfg->deblock_y&1u) {
            if ((st=svt_av2_bit_writer_write_bit(bw,cfg->deblock_delta!=0))!=0) return st;
            if (cfg->deblock_delta && (st=svt_av2_bit_writer_write_bits(bw,
                (uint32_t)(cfg->deblock_delta+2),2u))!=0) return st;
        }
        if (cfg->deblock_y&2u) {
            const int previous=(cfg->deblock_y&1u)?cfg->deblock_delta:0;
            const int explicit_delta=cfg->deblock_delta_h!=previous;
            if ((st=svt_av2_bit_writer_write_bit(bw,(uint32_t)explicit_delta))!=0) return st;
            if (explicit_delta && (st=svt_av2_bit_writer_write_bits(bw,
                (uint32_t)(cfg->deblock_delta_h+2),2u))!=0) return st;
        }
    }
    if (cfg->enable_gdf) {
        if (cfg->multi_frame && (st = svt_av2_bit_writer_write_bit(bw, cfg->gdf_code != 0u)) != 0) return st;
        if (cfg->gdf_code) {
            if ((cfg->frame_width > 64u || cfg->frame_height > 64u) &&
                (st = svt_av2_bit_writer_write_bit(bw, cfg->gdf_flags != NULL)) != 0) return st;
            if ((st = svt_av2_bit_writer_write_bits(bw, cfg->gdf_code - 1u, 4u)) != 0) return st;
        }
    }
    /* Multi-frame KEY and P signal a frame flag when the sequence enables CDEF.
     * A single-picture stream infers the flag from the sequence header. */
    if (cfg->enable_cdef) {
        if ((st = svt_av2_bit_writer_write_bit(bw, cfg->cdef_primary != 0u)) != 0) return st;
    }
    if (cfg->cdef_primary) {
        /* Damping 4, one strength, filter skipped blocks. UV strength is zero. */
        if ((st = svt_av2_bit_writer_write_bits(bw, 1u, 2u)) != 0 ||
            (st = svt_av2_bit_writer_write_bits(bw, 0u, 3u)) != 0 ||
            (st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0 ||
            (st = svt_av2_bit_writer_write_bit(bw, 0u)) != 0 ||
            (st = svt_av2_bit_writer_write_bits(bw, cfg->cdef_primary * 4u, 6u)) != 0 ||
            (st = svt_av2_bit_writer_write_bits(bw, 4u, 3u)) != 0) return st;
    }
    if (cfg->video_restoration && !cfg->enable_pc_wiener) {
        if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != 0) return st; /* Y RESTORE_NONE */
    }
    if (cfg->enable_pc_wiener) {
        /* PC-Wiener type 1, followed by the AVM luma unit-size tree for SB64. */
        const int small = cfg->pc_wiener_unit == 64u || cfg->pc_wiener_unit == 128u;
        if ((st = svt_av2_bit_writer_write_bits(bw, small ? 8u + (cfg->pc_wiener_unit == 128u) : 3u,
                                                 small ? 4u : 2u)) != 0) return st;
    }
    if (cfg->video_ccso && (st = svt_av2_bit_writer_write_bit(bw, cfg->ccso64 != NULL)) != 0) return st;
    if (cfg->ccso64 != NULL) {
        if ((st = svt_av2_bit_writer_write_bit(bw, 0u)) != 0) return st; /* Yoff */
        for (uint32_t p = 0u; p < 2u; ++p) {
            if ((st = svt_av2_bit_writer_write_bit(bw, cfg->ccso64->enabled[p])) != 0) return st;
            if (!cfg->ccso64->enabled[p]) continue;
            if (cfg->video_ccso && (st = svt_av2_bit_writer_write_bits(bw, 0u, 2u)) != 0) return st; /* reuse flags */
            if ((st = svt_av2_bit_writer_write_bits(bw, 34u, 6u)) != 0) return st; /* BO1,scale00,band010 */
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int offset = cfg->ccso64->offset[p][b];
                const uint32_t index = offset == 0 ? 0u : offset == 1 ? 1u : 2u;
                for (uint32_t i = 0u; i <= index; ++i)
                    if ((st = svt_av2_bit_writer_write_bit(bw, i != index)) != 0) return st;
            }
        }
    }
    /* The non-lossless path signals SELECT or LARGEST. */
    if ((st = svt_av2_bit_writer_write_bit(bw, cfg->tx_part_select)) != SVT_AV2_BW_OK) {
        return st;
    }
    if (cfg->inter_frame && (st = svt_av2_bit_writer_write_bit(bw, cfg->compound_average ||
        (cfg->num_same_ref_compound && cfg->logical_ref_count < 2u))) != 0) return st; /* REFERENCE_MODE_SELECT */
    /* AVM v1.0.0 permits skip mode even with a single reference. */
    if (cfg->inter_frame && (st = svt_av2_bit_writer_write_bit(bw, cfg->skip_mode)) != 0) return st;
    if (cfg->inter_frame && cfg->video_bawp && (st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0) return st;
    /* reduced_tx_set: 2 implies intra DCT; inter small transforms signal DCT_IDTX. */
    if ((st = svt_av2_bit_writer_write_bits(bw, cfg->reduced_tx_set, 2u)) != SVT_AV2_BW_OK) {
        return st;
    }
    if (cfg->inter_frame && cfg->enable_global_motion) {
        const int use_global = cfg->global_motion[0].zoom || cfg->global_motion[1].zoom;
        if ((st = svt_av2_bit_writer_write_bit(bw, use_global)) != 0) return st;
        if (use_global) {
            const uint32_t refs = cfg->logical_ref_count == 2u ? 2u : 1u;
            /* The last quasi-uniform symbol selects the identity base. */
            if ((st = svt_av2_bit_writer_write_bits(bw, refs == 2u ? 3u : 1u, refs)) != 0) return st;
            for (uint32_t rank = 0; rank < refs; ++rank) {
                const SvtAv2GlobalMotion* model = &cfg->global_motion[rank];
                if ((st = svt_av2_bit_writer_write_bit(bw, model->zoom != 0)) != 0) return st;
                if (model->zoom &&
                    ((st = svt_av2_bit_writer_write_bit(bw, 1u)) != 0 || /* ROTZOOM */
                     (st = write_global_delta(bw, model->zoom, 511u)) != 0 ||
                     (st = write_global_delta(bw, 0, 511u)) != 0 ||
                     (st = write_global_delta(bw, model->tx, 16383u)) != 0 ||
                     (st = write_global_delta(bw, model->ty, 16383u)) != 0))
                    return st;
            }
        }
    }

    /* gdf_params()/cdef_params()/lr_params()
     * /film_grain_config() all emit
     * zero bits for this configuration. */
    return SVT_AV2_BW_OK;
}
