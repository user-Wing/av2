/* Shared block-level TMVP query: speculative prefix and committed writer. */
#include "motion_syntax.h"
#include "temporal_mvp.h"

#include <stdio.h>

static unsigned failures, checks;
static int expect(int ok, int line, const char* label) {
    ++checks;
    if (!ok) { ++failures; fprintf(stderr, "line %d: %s\n", line, label); }
    return ok;
}
#define CHECK(v) ((void)expect((v), __LINE__, #v))
#define REQUIRE(v) do { if (!expect((v), __LINE__, #v)) goto cleanup; } while (0)

static int predictor(const SvtAv2MotionSyntax* state, const SvtAv2BlockView* block,
    unsigned rank, const SvtAv2MotionPrefix* prefix, int x, int y) {
    int32_t vx, vy;
    return !svt_av2_motion_predict(state, block, rank, prefix, &vx, &vy) && vx == x && vy == y;
}

int main(void) {
    SvtAv2MotionSyntax syntax = {0};
    TemporalMvpFrame key = {0}, p1 = {0};
    TemporalMvpField field = {0};
    const TemporalMvpFrame* refs[2] = {&p1, &key};
    const SvtAv2BlockView block = {32u, 32u, 32u, 32u, NULL};
    const SvtAv2BlockView left = {0u, 32u, 32u, 32u, NULL};
    const int rank0 = 0;
    const TemporalMvpVector bottom_right = {0, 5}, centre = {0, 3};
    SvtAv2MotionCell neighbour = {0};
    neighbour.valid = 1;
    neighbour.is_inter = 1;
    neighbour.mv_x = 24;
    const SvtAv2MotionPrefix prefix = {&left, &neighbour, 1u};
    REQUIRE(temporal_mvp_frame_init(&key, 64, 64, (TemporalMvpReference){0, 0, 0}, 0, NULL, 0));
    REQUIRE(temporal_mvp_frame_init(&p1, 64, 64, (TemporalMvpReference){1, 1, 0}, 1, &key.picture, 1));
    REQUIRE(temporal_mvp_field_init(&field, 64, 64));
    REQUIRE(!svt_av2_motion_syntax_init_precision(&syntax, 64, 64, 2));
    syntax.two_refs = 1;
    syntax.ref_distance[0] = 1;
    syntax.ref_distance[1] = 2;
    CHECK(temporal_mvp_frame_save_block(&p1, 14, 14, 2, 2, &rank0, &bottom_right, 1));
    CHECK(temporal_mvp_frame_save_block(&p1, 12, 12, 2, 2, &rank0, &centre, 1));
    REQUIRE(temporal_mvp_project(&field, 2, refs, 2, 0));
    CHECK(predictor(&syntax, &block, 0u, &prefix, 24, 0));
    syntax.temporal_mvp = &field;
    /* Near two-past: bottom-right TMVP wins even over a direct spatial MV. */
    CHECK(predictor(&syntax, &block, 0u, &prefix, 5, 0));
    CHECK(predictor(&syntax, &block, 1u, &prefix, 10, 0));
    CHECK(temporal_mvp_frame_save_block(&p1, 14, 14, 2, 2, NULL, NULL, 0));
    REQUIRE(temporal_mvp_project(&field, 3, refs, 2, 0));
    syntax.ref_distance[0] = 2;
    syntax.ref_distance[1] = 3;
    /* Right-bottom hole: centre fallback. Rank 1 is low-priority: placed
     * after direct nearby matches but before derivation from rank 0. */
    CHECK(predictor(&syntax, &block, 1u, &prefix, 9, 0));
    neighbour.is_inter = 2;
    neighbour.mv_x = 32;
    CHECK(predictor(&syntax, &block, 1u, &prefix, 32, 0));
    CHECK(predictor(&syntax, &block, 0u, &prefix, 6, 0));
    CHECK(predictor(&syntax, &block, 1u, NULL, 9, 0));

    /* Writing a fixed odd Q3 vector should classify as NEAR with the field
     * and NEW only on a compatible odd spatial lattice without the field. */
    SvtAv2EntropyEncoder enc;
    svt_av2_entropy_rate_init(&enc);
    SvtAv2TileBlockMode chosen = {0};
    chosen.is_inter = 1;
    chosen.mv_x = 9;
    chosen.reference_rank = 1;
    REQUIRE(!svt_av2_motion_write_block(&syntax, &enc, &block, &chosen, 1u));
    const size_t pos = 8u * syntax.cols + 8u;
    CHECK(syntax.cells[pos].is_inter == 2u && !syntax.cells[pos].is_new && syntax.cells[pos].mv_x == 9);
    const uint64_t near_rate = enc.rate_q12;
    syntax.temporal_mvp = NULL;
    syntax.cells[pos - 1u] = neighbour;
    syntax.cells[pos - 1u].mv_x = 1;
    CHECK(predictor(&syntax, &block, 1u, NULL, 1, 0));
    svt_av2_entropy_rate_init(&enc);
    REQUIRE(!svt_av2_motion_write_block(&syntax, &enc, &block, &chosen, 1u));
    CHECK(syntax.cells[pos].is_inter == 2u && syntax.cells[pos].is_new && syntax.cells[pos].mv_x == 9);
    CHECK(enc.rate_q12 > near_rate);
cleanup:
    svt_av2_motion_syntax_free(&syntax);
    temporal_mvp_field_destroy(&field);
    temporal_mvp_frame_destroy(&p1);
    temporal_mvp_frame_destroy(&key);
    printf("%u checks, %u failures\n", checks, failures);
    return failures != 0;
}
