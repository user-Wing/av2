#include "temporal_mvp.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Frozen AVM 1cfda4f: mv.h (packing), mvref_common.c (field storage,
 * process order and projection), mvref_common.h / tip.h (scaling and bounds). */
enum {
    GRID_PIXELS = 8,
    SB64_GRID = 8,
    SB64_COL_MARGIN = SB64_GRID / 2,
    MV_SAVE_LIMIT = 2047,
    MV_PROJECTION_LIMIT = 65535,
    MAX_FRAME_DISTANCE = 31,
    MAX_RELATIVE_DISTANCE = 127,
    Q14_ONE = 16384,
    INITIAL_PROCESS_LIMIT = 3
};

static const TemporalMvpSavedCell empty_saved_cell = {{-1, -1}, {0, 0}, {0, 0}};
static const TemporalMvpReference absent_reference = {-1, -1, 1};

static size_t grid_index(int row, int col, int cols) {
    return (size_t)row * (size_t)cols + (size_t)col;
}

static size_t grid_count(int width, int height, size_t element_size, int *rows, int *cols) {
    if (width <= 0 || height <= 0) return 0;
    *rows = height / GRID_PIXELS + (height % GRID_PIXELS != 0);
    *cols = width / GRID_PIXELS + (width % GRID_PIXELS != 0);
    if ((size_t)*rows > SIZE_MAX / element_size / (size_t)*cols) return 0;
    return (size_t)*rows * (size_t)*cols;
}

static int reference_valid(TemporalMvpReference ref, int allow_missing) {
    return ref.restricted <= 1 &&
        ((ref.order_hint >= 0 && ref.display_order_hint >= 0) ||
         (allow_missing && ref.restricted && ref.order_hint == -1 && ref.display_order_hint == -1));
}

static int history_present(TemporalMvpReference ref) {
    return !ref.restricted && ref.display_order_hint >= 0;
}

static int relative_distance(int32_t a, int32_t b) {
    /* The decoder clips resolved display distances to [-127,127] before
     * its 30-bit sign operation, which is an identity on this interval. */
    const int64_t diff = (int64_t)a - b;
    if (diff > MAX_RELATIVE_DISTANCE) return MAX_RELATIVE_DISTANCE;
    if (diff < -MAX_RELATIVE_DISTANCE) return -MAX_RELATIVE_DISTANCE;
    return (int)diff;
}

int temporal_mvp_frame_init(TemporalMvpFrame *frame, int width, int height,
                            TemporalMvpReference picture, int is_inter,
                            const TemporalMvpReference *refs, int ref_count) {
    if (!frame || frame->cells || !reference_valid(picture, 0) ||
        (is_inter != 0 && is_inter != 1) || ref_count < 0 || ref_count > TEMPORAL_MVP_MAX_REFS ||
        (ref_count && (!refs || !is_inter))) return 0;
    TemporalMvpFrame next = {0};
    for (int rank = 0; rank < TEMPORAL_MVP_MAX_REFS; ++rank) {
        next.refs[rank] = rank < ref_count ? refs[rank] : absent_reference;
        if (!reference_valid(next.refs[rank], 1)) return 0;
    }
    const size_t count = grid_count(width, height, sizeof(*next.cells), &next.rows, &next.cols);
    if (!count) return 0;
    next.cells = malloc(count * sizeof(*next.cells));
    if (!next.cells) return 0;
    for (size_t i = 0; i < count; ++i) next.cells[i] = empty_saved_cell;
    next.picture = picture;
    next.is_inter = is_inter;
    next.ref_count = ref_count;
    next.width = width;
    next.height = height;
    *frame = next;
    return 1;
}

void temporal_mvp_frame_destroy(TemporalMvpFrame *frame) {
    if (!frame) return;
    free(frame->cells);
    memset(frame, 0, sizeof(*frame));
}

static int8_t pack_component(int32_t component) {
    const int magnitude = abs((int)component);
    int step = 0;
    while ((magnitude >> step) >= 32) ++step;
    const int packed = (magnitude >> step) + 16 * step;
    return (int8_t)(component < 0 ? -packed : packed);
}

static int32_t unpack_component(int8_t component) {
    const int magnitude = abs(component);
    const int step = magnitude >= 32 ? (magnitude >> 4) - 1 : 0;
    const int unpacked = (magnitude - 16 * step) << step;
    return component < 0 ? -unpacked : unpacked;
}

static void copy_slot(TemporalMvpSavedCell *to, int dst, const TemporalMvpSavedCell *from, int src) {
    to->rank[dst] = from->rank[src];
    to->packed_row[dst] = from->packed_row[src];
    to->packed_col[dst] = from->packed_col[src];
}

static void normalize_slots(const TemporalMvpFrame *frame, TemporalMvpSavedCell *cell) {
    if (cell->rank[0] == TEMPORAL_MVP_NO_REF) {
        copy_slot(cell, 0, cell, 1);
    } else if (cell->rank[1] == TEMPORAL_MVP_NO_REF) {
        copy_slot(cell, 1, cell, 0);
    } else {
        const int32_t hint0 = frame->refs[cell->rank[0]].display_order_hint;
        const int32_t hint1 = frame->refs[cell->rank[1]].display_order_hint;
        const int32_t current = frame->picture.display_order_hint;
        const int both_past = hint0 < current && hint1 < current;
        const int both_future = hint0 > current && hint1 > current;
        if (((both_past || both_future) && hint0 < hint1) || (hint0 > current && hint1 < current)) {
            const TemporalMvpSavedCell original = *cell;
            copy_slot(cell, 0, &original, 1);
            copy_slot(cell, 1, &original, 0);
        }
    }
}

int temporal_mvp_frame_save_block(TemporalMvpFrame *frame, int mi_row, int mi_col,
                                  int mi_width, int mi_height, const int *block_refs,
                                  const TemporalMvpVector *vectors, int count) {
    if (!frame || !frame->cells || mi_row < 0 || mi_col < 0 || mi_width <= 0 || mi_height <= 0 ||
        count < 0 || count > TEMPORAL_MVP_MAX_REFS || (count && (!frame->is_inter || !block_refs || !vectors)))
        return 0;
    const int mi_cols = frame->cols * 2;
    const int mi_rows = frame->rows * 2;
    if (mi_col >= mi_cols || mi_row >= mi_rows) return 0;
    if (mi_width > mi_cols - mi_col) mi_width = mi_cols - mi_col;
    if (mi_height > mi_rows - mi_row) mi_height = mi_rows - mi_row;

    TemporalMvpSavedCell cell = empty_saved_cell;
    for (int side = 0; side < count; ++side) {
        const int rank = block_refs[side];
        if (rank < 0 || rank >= frame->ref_count || frame->refs[rank].display_order_hint < 0) return 0;
        const TemporalMvpVector mv = vectors[side];
        if (mv.row < -MV_SAVE_LIMIT || mv.row > MV_SAVE_LIMIT ||
            mv.col < -MV_SAVE_LIMIT || mv.col > MV_SAVE_LIMIT) continue;
        cell.rank[side] = (int8_t)rank;
        cell.packed_row[side] = pack_component(mv.row);
        cell.packed_col[side] = pack_component(mv.col);
    }
    normalize_slots(frame, &cell);

    const int row8 = mi_row / 2, col8 = mi_col / 2;
    const int h8 = (mi_height + 1) / 2, w8 = (mi_width + 1) / 2;
    for (int r = row8; r < row8 + h8; ++r) {
        TemporalMvpSavedCell *dst = frame->cells + grid_index(r, col8, frame->cols);
        for (int c = 0; c < w8; ++c) dst[c] = cell;
    }
    return 1;
}

int temporal_mvp_field_init(TemporalMvpField *field, int width, int height) {
    if (!field || field->cells) return 0;
    TemporalMvpField next = {0};
    const size_t count = grid_count(width, height, sizeof(*next.cells), &next.rows, &next.cols);
    if (!count) return 0;
    next.cells = calloc(count, sizeof(*next.cells));
    if (!next.cells) return 0;
    next.width = width;
    next.height = height;
    *field = next;
    return 1;
}

void temporal_mvp_field_clear(TemporalMvpField *field) {
    if (!field || !field->cells) return;
    memset(field->cells, 0, (size_t)field->rows * (size_t)field->cols * sizeof(*field->cells));
    memset(field->process, 0, sizeof(field->process));
    memset(field->ref_distance, 0, sizeof(field->ref_distance));
    field->process_count = field->ref_count = 0;
    field->valid_count = 0;
}

void temporal_mvp_field_destroy(TemporalMvpField *field) {
    if (!field) return;
    free(field->cells);
    memset(field, 0, sizeof(*field));
}

static int eligible_source(const TemporalMvpField *field, const TemporalMvpFrame *frame) {
    return frame->is_inter && frame->width == field->width && frame->height == field->height;
}

static int has_history_side(const TemporalMvpFrame *frame, int side) {
    for (int i = 0; i < frame->ref_count; ++i) {
        const TemporalMvpReference ref = frame->refs[i];
        if (!history_present(ref)) continue;
        if (side ? ref.display_order_hint > frame->picture.display_order_hint
                 : ref.display_order_hint < frame->picture.display_order_hint) return 1;
    }
    return 0;
}

static int closest_interp(const TemporalMvpField *field, const TemporalMvpFrame *frame,
                          int32_t current, int find_past) {
    if (!eligible_source(field, frame)) return INT_MAX;
    int best = INT_MAX;
    for (int i = 0; i < frame->ref_count; ++i) {
        const TemporalMvpReference ref = frame->refs[i];
        if (!history_present(ref)) continue;
        const int from_source = relative_distance(frame->picture.display_order_hint, ref.display_order_hint);
        const int from_current = relative_distance(current, ref.display_order_hint);
        const int straddles = find_past ? from_source > 0 && from_current > 0
                                       : from_source < 0 && from_current < 0;
        if (straddles && abs(from_source) < best) best = abs(from_source);
    }
    return best;
}

static int depends_on(const TemporalMvpFrame *frame, int32_t target_hint) {
    if (!frame->is_inter) return 0;
    for (int i = 0; i < frame->ref_count; ++i) {
        if (history_present(frame->refs[i]) && frame->refs[i].display_order_hint == target_hint)
            return 1;
    }
    return 0;
}

static void add_process(TemporalMvpField *field, const TemporalMvpFrame *const *refs,
                        int rank, int side, int limit) {
    if (rank < 0 || field->process_count >= limit || !eligible_source(field, refs[rank]) ||
        abs(field->ref_distance[rank]) > MAX_FRAME_DISTANCE) return;
    for (int i = 0; i < field->process_count; ++i) {
        const TemporalMvpProcessItem *item = &field->process[i];
        if (item->start_rank == rank && item->side == side) return;
    }
    const TemporalMvpProcessItem item = {rank, TEMPORAL_MVP_NO_REF, side};
    field->process[field->process_count++] = item;
}

static void build_process_list(TemporalMvpField *field, int32_t current,
                               const TemporalMvpFrame *const *refs) {
    const int32_t hint0 = refs[0]->picture.display_order_hint;
    const int32_t hint1 = refs[1]->picture.display_order_hint;
    const int first = hint0 < hint1 ? 0 : 1;
    const int sorted[2] = {first, 1 - first};
    const int nearest_past = field->ref_distance[sorted[1]] > 0 ? 1 : 0;

    /* Closest interpolation pairs, then the two nearest past references' side 0. */
    for (int group = 0; group < 2; ++group) {
        const int pi = nearest_past - group, fi = nearest_past + 1 + group;
        int past = pi >= 0 ? sorted[pi] : TEMPORAL_MVP_NO_REF;
        int future = fi < 2 ? sorted[fi] : TEMPORAL_MVP_NO_REF;
        if (past >= 0 && !has_history_side(refs[past], 1)) past = TEMPORAL_MVP_NO_REF;
        if (future >= 0 && !has_history_side(refs[future], 0)) future = TEMPORAL_MVP_NO_REF;
        const int dp = past >= 0 ? closest_interp(field, refs[past], current, 0) : -1;
        const int df = future >= 0 ? closest_interp(field, refs[future], current, 1) : -1;
        if (df < dp) {
            add_process(field, refs, future, 0, INITIAL_PROCESS_LIMIT);
            add_process(field, refs, past, 1, INITIAL_PROCESS_LIMIT);
        } else {
            add_process(field, refs, past, 1, INITIAL_PROCESS_LIMIT);
            add_process(field, refs, future, 0, INITIAL_PROCESS_LIMIT);
        }
    }
    for (int pi = nearest_past; pi >= 0; --pi)
        add_process(field, refs, sorted[pi], 0, INITIAL_PROCESS_LIMIT);

    /* The AVM DFS starts at logical rank 0. With exactly two ranks, rank 1
     * finishes before rank 0 iff it is a dependency of 0 and not an overlay.
     * Only the last stack entry is visited by the fallback pass. */
    const int last = depends_on(refs[0], hint1) && !depends_on(refs[1], hint1) ? 0 : 1;
    const int side = field->ref_distance[last] > 0;
    add_process(field, refs, last, side, TEMPORAL_MVP_MAX_PROCESS_ITEMS);
    add_process(field, refs, last, !side, TEMPORAL_MVP_MAX_PROCESS_ITEMS);
}

static int scale_factor(int numerator, int denominator) {
    int den = abs(denominator);
    if (den == 0) return 0;
    if (den > MAX_FRAME_DISTANCE) den = MAX_FRAME_DISTANCE;
    if (numerator > MAX_FRAME_DISTANCE) numerator = MAX_FRAME_DISTANCE;
    if (numerator < -MAX_FRAME_DISTANCE) numerator = -MAX_FRAME_DISTANCE;
    /* The decoder's reciprocal table is truncated, not rounded. */
    return (denominator < 0 ? -numerator : numerator) * (Q14_ONE / den);
}

static int32_t scale_component(int32_t mv, int factor) {
    const int64_t product = (int64_t)mv * factor;
    const int64_t magnitude = product < 0 ? -product : product;
    const int rounded = (int)((magnitude + Q14_ONE / 2) / Q14_ONE);
    const int clamped = rounded > MV_PROJECTION_LIMIT ? MV_PROJECTION_LIMIT : rounded;
    return product < 0 ? -clamped : clamped;
}

static int position_allowed(const TemporalMvpField *field, int src_row, int src_col,
                            int dst_row, int dst_col) {
    if (dst_row < 0 || dst_row >= field->rows || dst_col < 0 || dst_col >= field->cols) return 0;
    /* check_block_position() checks the source against the destination SB,
     * not the destination against the source SB. */
    const int sb_row = dst_row / SB64_GRID * SB64_GRID;
    const int sb_col = dst_col / SB64_GRID * SB64_GRID;
    return src_row >= sb_row && src_row < sb_row + SB64_GRID &&
        src_col >= sb_col - SB64_COL_MARGIN && src_col < sb_col + SB64_GRID + SB64_COL_MARGIN;
}

static void project_item(TemporalMvpField *field, const TemporalMvpFrame *const *refs,
                         const TemporalMvpProcessItem *item) {
    const TemporalMvpFrame *src = refs[item->start_rank];
    const int32_t src_hint = src->picture.display_order_hint;
    const int to_current = -field->ref_distance[item->start_rank];
    int offsets[TEMPORAL_MVP_MAX_REFS] = {0};
    int factors[TEMPORAL_MVP_MAX_REFS] = {0};
    int target[TEMPORAL_MVP_MAX_REFS] = {TEMPORAL_MVP_NO_REF, TEMPORAL_MVP_NO_REF};
    for (int i = 0; i < src->ref_count; ++i) {
        const TemporalMvpReference ref = src->refs[i];
        if (!history_present(ref)) continue;
        offsets[i] = relative_distance(src_hint, ref.display_order_hint);
        factors[i] = scale_factor(to_current, offsets[i]);
        if (offsets[i] == 0) continue;
        for (int rank = 0; rank < field->ref_count; ++rank) {
            if (refs[rank]->picture.display_order_hint == ref.display_order_hint) {
                target[i] = rank;
                break;
            }
        }
    }

    for (int row = 0; row < src->rows; ++row) {
        for (int col = 0; col < src->cols; ++col) {
            const TemporalMvpSavedCell *saved = src->cells + grid_index(row, col, src->cols);
            const int side = item->side;
            const int rank = saved->rank[side];
            if (rank < 0 || target[rank] == item->start_rank) continue;
            const int offset = offsets[rank];
            if (abs(offset) > MAX_FRAME_DISTANCE || (side == 0 ? offset < 0 : offset > 0)) continue;
            const int32_t base_row = unpack_component(saved->packed_row[side]);
            const int32_t base_col = unpack_component(saved->packed_col[side]);
            /* Signed C division truncates the Q3 position offsets towards zero. */
            const int r = row + scale_component(base_row, factors[rank]) / (8 * GRID_PIXELS);
            const int c = col + scale_component(base_col, factors[rank]) / (8 * GRID_PIXELS);
            if (!position_allowed(field, row, col, r, c)) continue;
            TemporalMvpCell *dst = field->cells + grid_index(r, c, field->cols);
            /* No TIP target overrides: the first writer wins, both within a
             * source's row-major traversal and across the ordered process list. */
            if (dst->valid) continue;
            dst->mv.row = side ? -base_row : base_row;
            dst->mv.col = side ? -base_col : base_col;
            dst->ref_frame_offset = (uint8_t)abs(offset);
            dst->valid = 1;
            ++field->valid_count;
        }
    }
}

int temporal_mvp_project(TemporalMvpField *field, int32_t current_display_order_hint,
                         const TemporalMvpFrame *const *logical_refs, int ref_count, int reduced) {
    if (!field || !field->cells) return 0;
    temporal_mvp_field_clear(field);
    if (current_display_order_hint < 0 || ref_count < 0 || ref_count > TEMPORAL_MVP_MAX_REFS ||
        (ref_count && !logical_refs) || (reduced != 0 && reduced != 1)) return 0;
    int distances[TEMPORAL_MVP_MAX_REFS] = {0};
    for (int rank = 0; rank < ref_count; ++rank) {
        const TemporalMvpFrame *ref = logical_refs[rank];
        if (!ref || !ref->cells || ref->picture.restricted) return 0;
        distances[rank] = relative_distance(current_display_order_hint, ref->picture.display_order_hint);
        if (distances[rank] == 0) return 0;
    }
    if (ref_count == 2 && ((distances[0] < 0 && distances[1] < 0) ||
        logical_refs[0]->picture.display_order_hint == logical_refs[1]->picture.display_order_hint)) return 0;
    memcpy(field->ref_distance, distances, sizeof(distances));
    field->ref_count = ref_count;
    if (ref_count < 2) return 1;

    build_process_list(field, current_display_order_hint, logical_refs);
    if (reduced && field->process_count > 1) field->process_count = 1;
    for (int i = 0; i < field->process_count; ++i) project_item(field, logical_refs, &field->process[i]);
    return 1;
}

int temporal_mvp_candidate(const TemporalMvpField *field, int row8, int col8,
                           int rank, TemporalMvpVector *mv) {
    if (!field || !field->cells || !mv || row8 < 0 || row8 >= field->rows ||
        col8 < 0 || col8 >= field->cols || rank < 0 || rank >= field->ref_count) return 0;
    const TemporalMvpCell *cell = field->cells + grid_index(row8, col8, field->cols);
    if (!cell->valid) return 0;
    const int factor = scale_factor(field->ref_distance[rank], cell->ref_frame_offset);
    mv->row = scale_component(cell->mv.row, factor);
    mv->col = scale_component(cell->mv.col, factor);
    return 1;
}
