#ifndef SVT_AV2_TEMPORAL_MVP_H
#define SVT_AV2_TEMPORAL_MVP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    TEMPORAL_MVP_MAX_REFS = 2,
    TEMPORAL_MVP_MAX_PROCESS_ITEMS = 4,
    TEMPORAL_MVP_NO_REF = -1
};

typedef struct TemporalMvpVector {
    int32_t row, col; /* Q3 (eighth luma pixels) */
} TemporalMvpVector;

typedef struct TemporalMvpReference {
    int32_t order_hint;
    int32_t display_order_hint; /* resolved by the frame header, not a wrapped hint */
    uint8_t restricted;
} TemporalMvpReference;

typedef struct TemporalMvpSavedCell {
    int8_t rank[2]; /* historical logical reference ranks, -1 if unavailable */
    int8_t packed_row[2], packed_col[2];
} TemporalMvpSavedCell;

typedef struct TemporalMvpFrame {
    TemporalMvpReference picture;
    TemporalMvpReference refs[TEMPORAL_MVP_MAX_REFS];
    int width, height; /* visible luma dimensions, in pixels */
    int rows, cols, ref_count;
    int is_inter;
    TemporalMvpSavedCell *cells; /* owned, row-major 8x8 field */
} TemporalMvpFrame;

typedef struct TemporalMvpCell {
    TemporalMvpVector mv; /* base Q3 vector in the past-going direction */
    uint8_t ref_frame_offset; /* absolute distance represented by the base vector */
    uint8_t valid; /* a valid zero vector (or zero offset) is not a hole */
} TemporalMvpCell;

typedef struct TemporalMvpProcessItem {
    int start_rank;
    int target_rank; /* always -1 without TIP */
    int side; /* 0 = towards the past, 1 = towards the future */
} TemporalMvpProcessItem;

typedef struct TemporalMvpField {
    int width, height;
    int rows, cols;
    TemporalMvpCell *cells; /* owned, row-major 8x8 field */
    int ref_count;
    int ref_distance[TEMPORAL_MVP_MAX_REFS]; /* signed current minus reference display hint */
    TemporalMvpProcessItem process[TEMPORAL_MVP_MAX_PROCESS_ITEMS];
    int process_count; /* actual processing list, after the optional reduced cap */
    size_t valid_count;
} TemporalMvpField;

/* Private linear TMVP for ordinary SB64, step 1 (no TIP, trajectory or BRU).
 * Objects own their allocation and must start zeroed; destroy before re-init.
 * Treat members as read-only after init, except when moving an object's ownership.
 * History is copied in logical-rank order, independent of physical DPB slots.
 * For key/intra-only pictures use is_inter=0 and an empty history.
 * Init returns 1 on success, 0 on invalid input/allocation failure (object unchanged). */
int temporal_mvp_frame_init(TemporalMvpFrame *frame, int width, int height,
                            TemporalMvpReference picture, int is_inter,
                            const TemporalMvpReference *refs, int ref_count);
void temporal_mvp_frame_destroy(TemporalMvpFrame *frame);

/* Call in decoded leaf order with the final translational MV(s) and logical ranks.
 * Positions and extents are in luma 4x4 MIs, clipped to the decoder's 8-pixel-aligned grid.
 * count=0 clears an intra leaf; otherwise count is 1 or 2 (ordinary non-wedge inter).
 * Out-of-range (+/-2047 Q3) components discard that MV slot as in AVM. The lone
 * surviving slot is duplicated; if both survive they are ordered by display hint.
 * Returns 1 on success (including clearing or dropping MVs); on 0, no cells change. */
int temporal_mvp_frame_save_block(TemporalMvpFrame *frame, int mi_row, int mi_col,
                                  int mi_width, int mi_height, const int *block_refs,
                                  const TemporalMvpVector *vectors, int count);

int temporal_mvp_field_init(TemporalMvpField *field, int width, int height);
void temporal_mvp_field_clear(TemporalMvpField *field);
void temporal_mvp_field_destroy(TemporalMvpField *field);

/* Build an allow_ref_frame_mvs field from current logical ranks (not slot indices).
 * Valid configurations: zero/one rank (success with no candidates), or two distinct
 * unrestricted ranks: two past, or one past and one future. Invalid inputs and
 * unsupported reference shapes return 0 and clear any prior projection. Intra and
 * different-sized references can be topology endpoints but not projection sources.
 * A successful call can still yield zero processing items or zero valid cells. */
int temporal_mvp_project(TemporalMvpField *field, int32_t current_display_order_hint,
                         const TemporalMvpFrame *const *logical_refs, int ref_count,
                         int reduced);

/* Read a Q3 candidate for the given rank at a grid position. Returns 0 without
 * changing *mv if unavailable. Block sampling, insertion order, precision and
 * block-specific MV clamping are the caller's responsibility. */
int temporal_mvp_candidate(const TemporalMvpField *field, int row8, int col8,
                           int rank, TemporalMvpVector *mv);

#ifdef __cplusplus
}
#endif

#endif /* SVT_AV2_TEMPORAL_MVP_H */
