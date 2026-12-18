/* Standalone tests for the frozen ordinary SB64 field, with no codec dependency. */
#include "temporal_mvp.h"

#include <stdio.h>

static unsigned checks, failures;

static int check(int ok, int line, const char *expr) {
    ++checks;
    if (!ok) {
        ++failures;
        fprintf(stderr, "line %d: %s\n", line, expr);
    }
    return ok;
}

#define CHECK(expr) ((void)check((expr), __LINE__, #expr))
#define REQUIRE(expr) do { if (!check((expr), __LINE__, #expr)) goto cleanup; } while (0)

static TemporalMvpReference hint(int display) {
    const TemporalMvpReference ref = {display & 255, display, 0};
    return ref;
}

static int save8(TemporalMvpFrame *f, int row, int col, int rank, int q3_row, int q3_col) {
    const TemporalMvpVector mv = {q3_row, q3_col};
    return temporal_mvp_frame_save_block(f, row * 2, col * 2, 2, 2, &rank, &mv, 1);
}

static int matches(const TemporalMvpField *f, int row, int col, int rank, int q3_row, int q3_col) {
    TemporalMvpVector mv = {0, 0};
    return temporal_mvp_candidate(f, row, col, rank, &mv) && mv.row == q3_row && mv.col == q3_col;
}

static int hole(const TemporalMvpField *f, int row, int col) {
    TemporalMvpVector sentinel = {-91, 45};
    return !temporal_mvp_candidate(f, row, col, 0, &sentinel) && sentinel.row == -91 && sentinel.col == 45;
}

static int process_is(const TemporalMvpField *f, int n, int rank, int side) {
    return n < f->process_count && f->process[n].start_rank == rank && f->process[n].side == side &&
        f->process[n].target_rank == TEMPORAL_MVP_NO_REF;
}

static void two_past_and_single_rank(void) {
    TemporalMvpFrame key = {0}, p1 = {0};
    TemporalMvpField field = {0};
    const int r0 = 0;
    const TemporalMvpVector plus_two_px = {0, 16};
    const TemporalMvpFrame *refs[] = {&p1, &key};
    REQUIRE(temporal_mvp_frame_init(&key, 64, 64, hint(0), 0, NULL, 0));
    REQUIRE(temporal_mvp_frame_init(&p1, 64, 64, hint(1), 1, &key.picture, 1));
    REQUIRE(temporal_mvp_field_init(&field, 64, 64));
    CHECK(temporal_mvp_frame_save_block(&p1, 0, 0, 8, 8, &r0, &plus_two_px, 1));
    CHECK(p1.cells[3 * p1.cols + 3].rank[0] == 0 && p1.cells[3 * p1.cols + 3].rank[1] == 0);
    REQUIRE(temporal_mvp_project(&field, 2, refs, 2, 0));
    CHECK(field.process_count == 2 && process_is(&field, 0, 0, 0) && process_is(&field, 1, 0, 1));
    CHECK(field.valid_count == 16 && field.ref_distance[0] == 1 && field.ref_distance[1] == 2);
    CHECK(matches(&field, 3, 3, 0, 0, 16));
    CHECK(matches(&field, 2, 2, 0, 0, 16));
    CHECK(matches(&field, 3, 3, 1, 0, 32));
    CHECK(hole(&field, 0, 4));
    const TemporalMvpFrame *reversed[] = {&key, &p1};
    REQUIRE(temporal_mvp_project(&field, 2, reversed, 2, 1));
    CHECK(field.process_count == 1 && process_is(&field, 0, 1, 0));
    CHECK(matches(&field, 3, 3, 1, 0, 16));
    REQUIRE(temporal_mvp_project(&field, 2, refs, 1, 0));
    CHECK(field.process_count == 0 && field.valid_count == 0 && hole(&field, 3, 3));
cleanup:
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&p1);
    temporal_mvp_frame_destroy(&key);
}

static void reduced_and_reused_physical_slot(void) {
    TemporalMvpFrame slots[2] = {0};
    TemporalMvpField field = {0};
    const int rank0 = 0;
    const TemporalMvpVector plus_two_px = {0, 16};
    const TemporalMvpFrame *refs[] = {&slots[0], &slots[1]};
    REQUIRE(temporal_mvp_frame_init(&slots[0], 64, 64, hint(255), 0, NULL, 0));
    TemporalMvpReference prior_slot0 = slots[0].picture;
    REQUIRE(temporal_mvp_frame_init(&slots[1], 64, 64, hint(256), 1, &prior_slot0, 1));
    CHECK(temporal_mvp_frame_save_block(&slots[1], 0, 0, 8, 8, &rank0, &plus_two_px, 1));
    /* P2 replaces K0's physical slot. P1 still points to the historical K0,
     * not to P2. The original raw order counter also wrapped at P1. */
    temporal_mvp_frame_destroy(&slots[0]);
    REQUIRE(temporal_mvp_frame_init(&slots[0], 64, 64, hint(257), 1, &slots[1].picture, 1));
    prior_slot0 = slots[0].picture;
    CHECK(prior_slot0.display_order_hint == 257 && slots[1].refs[0].display_order_hint == 255 &&
        slots[1].refs[0].order_hint == 255 && slots[1].picture.order_hint == 0);
    CHECK(save8(&slots[0], 0, 0, 0, 0, 24));
    CHECK(temporal_mvp_frame_save_block(&slots[0], 4, 4, 4, 4, NULL, NULL, 0));
    REQUIRE(temporal_mvp_field_init(&field, 64, 64));
    REQUIRE(temporal_mvp_project(&field, 258, refs, 2, 0));
    CHECK(field.process_count == 3 && process_is(&field, 0, 0, 0) && process_is(&field, 1, 1, 0) &&
        process_is(&field, 2, 0, 1));
    CHECK(field.valid_count == 16 && field.cells[3 * field.cols + 3].ref_frame_offset == 1);
    CHECK(matches(&field, 3, 3, 0, 0, 16) && matches(&field, 2, 2, 0, 0, 16));
    CHECK(matches(&field, 0, 0, 0, 0, 24)); /* first writer beats the backfill */
    REQUIRE(temporal_mvp_project(&field, 258, refs, 2, 1));
    CHECK(field.process_count == 1 && process_is(&field, 0, 0, 0) && field.valid_count == 1);
    CHECK(matches(&field, 0, 0, 0, 0, 24) && hole(&field, 2, 2) && hole(&field, 3, 3));
cleanup:
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&slots[0]);
    temporal_mvp_frame_destroy(&slots[1]);
}

static void mixed_past_future(void) {
    TemporalMvpFrame future = {0}, past = {0};
    TemporalMvpField field = {0};
    const TemporalMvpReference key = {0, 0, 0};
    const TemporalMvpFrame *refs[] = {&future, &past};
    REQUIRE(temporal_mvp_frame_init(&future, 64, 64, hint(4), 1, &key, 1));
    REQUIRE(temporal_mvp_frame_init(&past, 64, 64, hint(2), 1, &future.picture, 1));
    REQUIRE(temporal_mvp_field_init(&field, 64, 64));
    CHECK(save8(&future, 3, 3, 0, 0, 32) && save8(&future, 2, 2, 0, 0, 32));
    CHECK(save8(&past, 3, 3, 0, 0, 8));
    REQUIRE(temporal_mvp_project(&field, 3, refs, 2, 0));
    /* A2 -> B4 spans two frames and goes first. Its single MV is also in
     * side 1; AVM negates it for the past-going base. B4 fills A2's hole. */
    CHECK(field.process_count == 3 && process_is(&field, 0, 1, 1) && process_is(&field, 1, 0, 0) &&
        process_is(&field, 2, 1, 0));
    CHECK(field.valid_count == 2 && field.ref_distance[0] == -1 && field.ref_distance[1] == 1);
    CHECK(matches(&field, 3, 3, 1, 0, -4) && matches(&field, 3, 3, 0, 0, 4));
    CHECK(matches(&field, 2, 2, 1, 0, 8) && matches(&field, 2, 2, 0, 0, -8));
    REQUIRE(temporal_mvp_project(&field, 3, refs, 2, 1));
    CHECK(field.process_count == 1 && field.valid_count == 1 && hole(&field, 2, 2));
    CHECK(!temporal_mvp_project(&field, 1, refs, 2, 0)); /* both future: unsupported */
    CHECK(field.process_count == 0 && field.valid_count == 0 && hole(&field, 3, 3));
    const TemporalMvpFrame *aliased[] = {&past, &past};
    CHECK(!temporal_mvp_project(&field, 3, aliased, 2, 0));
cleanup:
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&past);
    temporal_mvp_frame_destroy(&future);
}

static void packing_slots_and_edge(void) {
    TemporalMvpFrame f = {0};
    const TemporalMvpReference refs[] = {{8, 8, 0}, {9, 9, 0}};
    const int ranks[] = {0, 1};
    const TemporalMvpVector compound[] = {{33, -63}, {64, -2047}};
    const TemporalMvpVector out_of_range[] = {{INT32_MIN, 0}, {1, 2}};
    REQUIRE(temporal_mvp_frame_init(&f, 65, 73, hint(10), 1, refs, 2));
    CHECK(f.cols == 9 && f.rows == 10);
    CHECK(temporal_mvp_frame_save_block(&f, 17, 16, 99, 99, ranks, compound, 2));
    const TemporalMvpSavedCell *a = &f.cells[8 * f.cols + 8], *b = &f.cells[9 * f.cols + 8];
    CHECK(a->rank[0] == 1 && a->rank[1] == 0 && b->rank[0] == 1 && b->rank[1] == 0);
    CHECK(a->packed_row[0] == 48 && a->packed_col[0] == -127);
    CHECK(a->packed_row[1] == 32 && a->packed_col[1] == -47);
    CHECK(f.cells[8 * f.cols + 7].rank[0] == TEMPORAL_MVP_NO_REF);
    CHECK(temporal_mvp_frame_save_block(&f, 17, 16, 1, 1, ranks, out_of_range, 2));
    CHECK(a->rank[0] == 1 && a->rank[1] == 1 && a->packed_row[0] == 1 && a->packed_col[0] == 2 &&
        b->packed_col[0] == -127);
    CHECK(temporal_mvp_frame_save_block(&f, 19, 17, 99, 99, NULL, NULL, 0));
    CHECK(b->rank[0] == TEMPORAL_MVP_NO_REF && b->rank[1] == TEMPORAL_MVP_NO_REF && a->rank[0] == 1);
    CHECK(!temporal_mvp_frame_save_block(&f, 20, 16, 1, 1, ranks, compound, 1));
    const int bad_rank[] = {2};
    CHECK(!temporal_mvp_frame_save_block(&f, 17, 16, 1, 1, bad_rank, compound, 1) && a->rank[0] == 1);
cleanup:
    temporal_mvp_frame_destroy(&f);
}

static void exact_scaling_and_distance_limits(void) {
    TemporalMvpFrame src = {0}, key = {0};
    TemporalMvpField field = {0};
    const TemporalMvpReference history[] = {{0, 0, 0}, {4, 4, 0}};
    const TemporalMvpReference over_limit[] = {{31, 31, 0}, {0, 0, 0}};
    const TemporalMvpFrame *refs[] = {&src, &key};
    REQUIRE(temporal_mvp_frame_init(&key, 64, 64, hint(0), 0, NULL, 0));
    REQUIRE(temporal_mvp_frame_init(&src, 64, 64, hint(6), 1, history, 2));
    REQUIRE(temporal_mvp_field_init(&field, 64, 64));
    CHECK(save8(&src, 3, 3, 0, -3, 3) && save8(&src, 3, 4, 1, -1, 1));
    REQUIRE(temporal_mvp_project(&field, 13, refs, 2, 0));
    CHECK(matches(&field, 3, 3, 0, -3, 3)); /* 3*7/6 would round to 4; Q14 gives 3. */
    CHECK(matches(&field, 3, 4, 0, -4, 4)); /* 1*7/2 is a real tie: away from zero. */
    temporal_mvp_frame_destroy(&src);
    REQUIRE(temporal_mvp_frame_init(&src, 64, 64, hint(32), 1, over_limit, 2));
    CHECK(save8(&src, 1, 1, 0, 0, 16) && save8(&src, 1, 2, 1, 0, 0));
    REQUIRE(temporal_mvp_project(&field, 33, refs, 2, 0));
    CHECK(matches(&field, 1, 1, 1, 0, 496)); /* target distance 33 is clipped to 31. */
    CHECK(hole(&field, 1, 2)); /* historical edge of 32 is not projected at all. */
    REQUIRE(temporal_mvp_project(&field, 64, refs, 2, 0));
    CHECK(field.valid_count == 0 && field.process_count == 0); /* source gap 32 */
cleanup:
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&src);
    temporal_mvp_frame_destroy(&key);
}

static void projection_bounds_and_row_major_precedence(void) {
    TemporalMvpFrame src = {0}, key = {0};
    TemporalMvpField field = {0};
    const TemporalMvpFrame *refs[] = {&src, &key};
    REQUIRE(temporal_mvp_frame_init(&key, 144, 128, hint(1), 0, NULL, 0));
    REQUIRE(temporal_mvp_frame_init(&src, 144, 128, hint(2), 1, &key.picture, 1));
    REQUIRE(temporal_mvp_field_init(&field, 144, 128));
    CHECK(save8(&src, 0, 4, 0, 0, -256) && save8(&src, 1, 3, 0, 0, -320));
    CHECK(save8(&src, 2, 8, 0, 0, 64) && save8(&src, 3, 12, 0, 0, 320));
    CHECK(save8(&src, 4, 0, 0, 0, 64) && save8(&src, 7, 5, 0, -64, 0));
    CHECK(save8(&src, 6, 0, 0, 0, 63) && save8(&src, 6, 1, 0, 0, 64));
    CHECK(save8(&src, 15, 17, 0, 0, 0));
    REQUIRE(temporal_mvp_project(&field, 3, refs, 2, 0));
    CHECK(field.valid_count == 4);
    CHECK(matches(&field, 0, 8, 0, 0, -256) && hole(&field, 1, 8));
    CHECK(matches(&field, 2, 7, 0, 0, 64) && hole(&field, 3, 7));
    CHECK(hole(&field, 4, 0) && hole(&field, 8, 5));
    CHECK(matches(&field, 6, 0, 0, 0, 62)); /* -62/64 truncates to 0; later hit loses. */
    CHECK(matches(&field, 15, 17, 0, 0, 0)); /* Zero MV is an actual candidate. */
cleanup:
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&src);
    temporal_mvp_frame_destroy(&key);
}

int main(void) {
    two_past_and_single_rank();
    reduced_and_reused_physical_slot();
    mixed_past_future();
    packing_slots_and_edge();
    exact_scaling_and_distance_limits();
    projection_bounds_and_row_major_precedence();
    printf("%u checks, %u failures\n", checks, failures);
    return failures != 0;
}
