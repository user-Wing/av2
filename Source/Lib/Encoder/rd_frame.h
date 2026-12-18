#ifndef SVT_AV2_RD_FRAME_H
#define SVT_AV2_RD_FRAME_H

#include "intra_frame.h"
#include "reference_frame.h"
#include "tile_writer.h"

/* Internal, bounded RD domain. Public configuration validation belongs to Codec.
 * off bypasses this module. Source/reference are read-only; references are never
 * committed here. See docs/m6-rd-contracts.md for units and candidate domains. */
uint64_t svt_av2_contrast_distortion(const SvtAv2FrameBuffer* source, const SvtAv2FrameBuffer* recon,
    const SvtAv2BlockView* block);

typedef struct SvtAv2RdFrameConfig {
    SvtAv2IntraTransformPath transform;
    SvtAv2FrameHeaderConfig frame_header;
    uint32_t rd_mode; /* 1=exhaustive, 2=pruned, 3=fast still intra */
    uint32_t partition_selection; /* 4=small rectangles, 5=also uniform long rectangles, 6=also bounded 32-quadrant rectangles, 7=also bounded small-rectangle mixtures, 8=also uniform thin rectangles, 9=also bounded thin mixtures, 10=also uniform 8x64/64x8 */
    const struct SvtAv2MotionField* temporal_motion;
    uint32_t motion_distance[2];
    uint32_t camera_pyramid; /* Slow-camera tree confirmed by its root model. */
    SvtAv2GlobalMotion projected_motion[2]; /* Block-centre search seeds for the two references. */
    uint32_t motion_optimization; /* 1=legacy-range RD, 2=wide RD, 3=fixed half-pel RD (mv_half P frames only) */
    uint32_t satd_angles; /* Additional SATD shortlist; original candidates retained. */
    uint32_t angle_search; /* 48-angle Y-SAD shortlist plus exact refinement on the winning tree */
    uint32_t transform_selection; /* 1=binary DCT/ADST_ADST, 2=full syntax with four Y primary types */
    uint32_t coeff_optimization; /* 1=legacy tail trim, 2=single-picture level/EOB RD */
    uint32_t cfl_search; /* 1=classic explicit CfL, pixel-SSE top2/plane then exact SB RD */
#if SVT_AV2_EXPERIMENTAL_VIDEO_CFL
    uint32_t video_cfl_search; /* Search applies only when the immutable sequence flag is set. */
#endif
    /* Internal audit seam; production callers leave these zero. The observer
     * receives every completed trial, then the replayed winner (committed=1). */
    void (*candidate_hook)(void* user, size_t sb_index, uint64_t candidate_id,
        uint64_t distortion, uint64_t rate_q12, uint64_t cost, int committed);
    void* candidate_hook_user;
    uint32_t reverse_candidates;
    int screen_trees; /* Compare greedy partition seeds before refining the winner. */
    int balanced_still_search;
    uint32_t shortlist_trees;
    int thin_still_search;
    int subrect_search;
    const uint16_t* sb_lambda_weights;
    uint16_t* sb_qindex; /* Optional output map for still-picture delta Q. */
    int sparse_angle_search;
    uint32_t threads;
    uint32_t tree_finalists; /* 0=original winner, 2=best two basic trees, 4=also preserve two seeds before long rectangles, 8=global four plus two before long and thin rectangles, 10=also retain both 8x64/64x8 seeds */
    uint32_t rd_lambda_scale;
    uint32_t rd_lambda_model; /* 0=original, 1=AVM AI with compile-time scale, 2=AVM AI base x6/4 */
    uint32_t mhccp_search; /* 1=three shared filter0 MHCCP directions, exact whole-SB RD. */
    uint32_t intra_joint; /* 1=bounded Y mode/TX joint RD; complete original route retained. */
    uint32_t inter_skip_search; /* 1=explicit zero-residual RD on complete 64/32 P SBs. */
    uint32_t inter_skip_late; /* Zero-residual RD after the P motion and coding-tree refinements. */
    uint32_t inter_fine; /* 1=bounded quarter P 32->16 search. */
    uint32_t inter_tail; /* 1=optionally prune weak end-of-block DCT coefficients on the P winner. */
    uint32_t inter_near; /* 1=bounded exact-RD DRL0 predictor targets on quarter P. */
    uint32_t inter_idtx; /* 1=all supported sizes, 8/16/32=one luma size; chroma DCT only. */
    uint32_t inter_rect_tx; /* Short-axis ADST/FLIPADST, horizontal/vertical long-axis DCT. */
    uint32_t inter_square_tx; /* Primary TX type mask for square inter luma up to 16x16. */
    uint32_t same_ref_search;
    uint32_t inter_wedge; /* One bit per tested AV2 wedge angle. */
    uint32_t tcq_search; /* 0=scalar levels, 1=greedy adjustment, 2=bounded trellis. */
    uint32_t inter_tx_partitions; /* Bit mask of SVT_AV2_TX_PART_* trial types. */
    uint32_t inter_smooth_search; /* 1=REGULAR/SMOOTH, 2=REGULAR/SHARP/SMOOTH. */
    uint32_t intra_ist_search;
    uint8_t matrix_rounding; /* Round with the effective step at each coefficient. */
    uint8_t avm_fp_round;
    const SvtAv2ReferenceFrame* secondary_reference; /* Distinct past LONG in projected two-reference P. */
    struct SvtAv2EntropyModels* end_models; /* Optional committed tile bank before frame decay. */
} SvtAv2RdFrameConfig;

typedef struct SvtAv2RdFrameOutput {
    SvtAv2TileCoeffBlock* blocks;
    size_t block_capacity, block_count;
    SvtAv2TileBlockMode* modes;
    size_t mode_capacity, mode_count;
    int32_t* qcoeff;
    size_t coeff_capacity, coeff_count;
    uint16_t* decisions;
    size_t decision_capacity, decision_count;
} SvtAv2RdFrameOutput;

typedef struct SvtAv2RdFrameStats {
    uint64_t candidate_count, forward_calls, replay_checks;
    uint64_t distortion, rate_q12, cost, lambda_q8;
    uint64_t full_superblocks, partial_superblocks, motion_candidates;
    uint64_t winner_hash;
    uint64_t coeff_trials, coeff_accepts;
    uint64_t transform_trials, transform_accepts;
    uint64_t angle_trials, angle_accepts;
    uint64_t motion_trials, motion_accepts;
    uint64_t wide_trials, wide_accepts;
    uint64_t mrl_trials, mrl_accepts;
    uint64_t cfl_trials, cfl_accepts;
    uint64_t tree_finalist_trials, tree_finalist_accepts;
    uint64_t mhccp_trials, mhccp_accepts;
    uint64_t inter_skip_trials, inter_skip_accepts;
    uint64_t inter_fine_trials, inter_fine_accepts; /* Completed SB rate trials / committed fine SBs. */
} SvtAv2RdFrameStats;

/* Cost helpers are also used by the independent numeric unit tests. qindex is
 * the actual 8/10-bit index, not the user-facing CQP number. */
SvtAv2Error svt_av2_rd_lambda(uint32_t qindex, uint32_t bit_depth,
    uint64_t* lambda_q8, uint32_t* qstep_qtx);
SvtAv2Error svt_av2_rd_lambda_ai(uint32_t qindex, uint32_t bit_depth,
    uint64_t* lambda_q8, uint32_t* qstep_qtx);
SvtAv2Error svt_av2_rd_lambda_ai150(uint32_t qindex, uint32_t bit_depth,
    uint64_t* lambda_q8, uint32_t* qstep_qtx);
SvtAv2Error svt_av2_rd_cost(uint64_t distortion, uint64_t lambda_q8,
    uint64_t rate_q12, uint64_t* cost);
uint64_t svt_av2_rd_distortion(const uint64_t sse[3], uint32_t bit_depth,
    uint32_t chroma_format);
int32_t svt_av2_rd_temporal_qdelta(uint16_t lambda_weight);

SvtAv2Error svt_av2_rd_frame_encode(const SvtAv2FrameBuffer* source,
    SvtAv2FrameBuffer* recon, const SvtAv2ReferenceFrame* reference,
    const SvtAv2RdFrameConfig* config, SvtAv2ReconScratch* scratch,
    SvtAv2RdFrameOutput* output, SvtAv2RdFrameStats* stats);

#endif
