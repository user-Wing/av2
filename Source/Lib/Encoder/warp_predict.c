/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * SPDX-License-Identifier: BSD-3-Clause-Clear
 *
 * The Clear BSD terms and Alliance for Open Media Patent License 1.0 are
 * retained in ../Restoration/AVM_LICENSE and ../Restoration/AVM_PATENTS.
 *
 * Adapted from frozen AVM commit 1cfda4fa:
 * av2/common/warped_motion.c (filter, projection and shear),
 * av2/common/warped_motion.h (divisor approximation),
 * av2/common/mvref_common.{c,h} (8x8 sub-MVs).
 */

#include "warp_predict.h"

#include <assert.h>
#include <stddef.h>

enum {
    MODEL_BITS = 16,
    MODEL_ONE = 1 << MODEL_BITS,
    REDUCE_BITS = 6,
    REDUCE_STEP = 1 << REDUCE_BITS,
    MODEL_LINEAR_MAX = (MODEL_ONE / 2) - REDUCE_STEP,
    TRANS_LIMIT = 1 << (MODEL_BITS + 12 - 1),
    MV_MAX = (1 << 16) - 1,
    WARP_BLOCK = 32,
    MAX_SAMPLES = 8,
    LS_MV_MAX = 256,
    LS_COORD_MAX = 256 * 8, // max superblock dimension in Q3
    DIV_BITS = 7,
    DIV_SCALE = 1 << DIV_BITS,
    DIV_PREC = 9,
    PHASE_BITS = 6,
    PHASES = 1 << PHASE_BITS,
    TILE = 8,
    TAPS = 8,
    TMP_ROWS = TILE + TAPS - 1,
    FILTER_BITS = 7,
    FILTER_ROUND0 = 3,
    FILTER_ROUND1 = 2 * FILTER_BITS - FILTER_ROUND0,
    COMPOUND_ROUND1 = 7,
    COMPOUND_BITS = FILTER_ROUND1 - COMPOUND_ROUND1,
};

/* AVM 1cfda4fa, av2/common/warped_motion.c, WARPEDPIXEL_PREC_BITS=6.
 * Each coefficient is in [-22, 127], so the table needs only int8_t. */
/* clang-format off */
static const int8_t warp_filter[7 * PHASES + 1][TAPS] = {
    // [-3, -2)
    { 127,   1, 0, 0, 0, 0, 0, 0 }, { 126,   2, 0, 0, 0, 0, 0, 0 },
    { 124,   4, 0, 0, 0, 0, 0, 0 }, { 122,   6, 0, 0, 0, 0, 0, 0 },
    { 120,   8, 0, 0, 0, 0, 0, 0 }, { 118,  10, 0, 0, 0, 0, 0, 0 },
    { 116,  12, 0, 0, 0, 0, 0, 0 }, { 114,  14, 0, 0, 0, 0, 0, 0 },
    { 112,  16, 0, 0, 0, 0, 0, 0 }, { 110,  18, 0, 0, 0, 0, 0, 0 },
    { 108,  20, 0, 0, 0, 0, 0, 0 }, { 106,  22, 0, 0, 0, 0, 0, 0 },
    { 104,  24, 0, 0, 0, 0, 0, 0 }, { 102,  26, 0, 0, 0, 0, 0, 0 },
    { 100,  28, 0, 0, 0, 0, 0, 0 }, {  98,  30, 0, 0, 0, 0, 0, 0 },
    {  96,  32, 0, 0, 0, 0, 0, 0 }, {  94,  34, 0, 0, 0, 0, 0, 0 },
    {  92,  36, 0, 0, 0, 0, 0, 0 }, {  90,  38, 0, 0, 0, 0, 0, 0 },
    {  88,  40, 0, 0, 0, 0, 0, 0 }, {  86,  42, 0, 0, 0, 0, 0, 0 },
    {  84,  44, 0, 0, 0, 0, 0, 0 }, {  82,  46, 0, 0, 0, 0, 0, 0 },
    {  80,  48, 0, 0, 0, 0, 0, 0 }, {  78,  50, 0, 0, 0, 0, 0, 0 },
    {  76,  52, 0, 0, 0, 0, 0, 0 }, {  74,  54, 0, 0, 0, 0, 0, 0 },
    {  72,  56, 0, 0, 0, 0, 0, 0 }, {  70,  58, 0, 0, 0, 0, 0, 0 },
    {  68,  60, 0, 0, 0, 0, 0, 0 }, {  66,  62, 0, 0, 0, 0, 0, 0 },
    {  64,  64, 0, 0, 0, 0, 0, 0 }, {  62,  66, 0, 0, 0, 0, 0, 0 },
    {  60,  68, 0, 0, 0, 0, 0, 0 }, {  58,  70, 0, 0, 0, 0, 0, 0 },
    {  56,  72, 0, 0, 0, 0, 0, 0 }, {  54,  74, 0, 0, 0, 0, 0, 0 },
    {  52,  76, 0, 0, 0, 0, 0, 0 }, {  50,  78, 0, 0, 0, 0, 0, 0 },
    {  48,  80, 0, 0, 0, 0, 0, 0 }, {  46,  82, 0, 0, 0, 0, 0, 0 },
    {  44,  84, 0, 0, 0, 0, 0, 0 }, {  42,  86, 0, 0, 0, 0, 0, 0 },
    {  40,  88, 0, 0, 0, 0, 0, 0 }, {  38,  90, 0, 0, 0, 0, 0, 0 },
    {  36,  92, 0, 0, 0, 0, 0, 0 }, {  34,  94, 0, 0, 0, 0, 0, 0 },
    {  32,  96, 0, 0, 0, 0, 0, 0 }, {  30,  98, 0, 0, 0, 0, 0, 0 },
    {  28, 100, 0, 0, 0, 0, 0, 0 }, {  26, 102, 0, 0, 0, 0, 0, 0 },
    {  24, 104, 0, 0, 0, 0, 0, 0 }, {  22, 106, 0, 0, 0, 0, 0, 0 },
    {  20, 108, 0, 0, 0, 0, 0, 0 }, {  18, 110, 0, 0, 0, 0, 0, 0 },
    {  16, 112, 0, 0, 0, 0, 0, 0 }, {  14, 114, 0, 0, 0, 0, 0, 0 },
    {  12, 116, 0, 0, 0, 0, 0, 0 }, {  10, 118, 0, 0, 0, 0, 0, 0 },
    {   8, 120, 0, 0, 0, 0, 0, 0 }, {   6, 122, 0, 0, 0, 0, 0, 0 },
    {   4, 124, 0, 0, 0, 0, 0, 0 }, {   2, 126, 0, 0, 0, 0, 0, 0 },

    // [-2, -1)
    {   0, 127,   1,   0, 0, 0, 0, 0 }, { - 1, 127,   2,   0, 0, 0, 0, 0 },
    { - 2, 127,   4,  -1, 0, 0, 0, 0 }, { - 3, 126,   6, - 1, 0, 0, 0, 0 },
    { - 3, 125,   8,  -2, 0, 0, 0, 0 }, { - 4, 124,  11, - 3, 0, 0, 0, 0 },
    { - 5, 123,  13,  -3, 0, 0, 0, 0 }, { - 5, 121,  15, - 3, 0, 0, 0, 0 },
    { - 6, 120,  18,  -4, 0, 0, 0, 0 }, { - 7, 119,  20, - 4, 0, 0, 0, 0 },
    { - 7, 118,  22,  -5, 0, 0, 0, 0 }, { - 8, 116,  25, - 5, 0, 0, 0, 0 },
    { - 8, 115,  27,  -6, 0, 0, 0, 0 }, { - 9, 113,  30, - 6, 0, 0, 0, 0 },
    { - 9, 112,  32,  -7, 0, 0, 0, 0 }, { - 9, 110,  34, - 7, 0, 0, 0, 0 },
    { -10, 108,  37,  -7, 0, 0, 0, 0 }, { -10, 107,  39, - 8, 0, 0, 0, 0 },
    { -10, 105,  41,  -8, 0, 0, 0, 0 }, { -11, 103,  44, - 8, 0, 0, 0, 0 },
    { -11, 101,  47,  -9, 0, 0, 0, 0 }, { -11,  99,  49, - 9, 0, 0, 0, 0 },
    { -11,  97,  51,  -9, 0, 0, 0, 0 }, { -11,  95,  54, -10, 0, 0, 0, 0 },
    { -11,  93,  56, -10, 0, 0, 0, 0 }, { -12,  91,  59, -10, 0, 0, 0, 0 },
    { -12,  89,  61, -10, 0, 0, 0, 0 }, { -12,  87,  64, -11, 0, 0, 0, 0 },
    { -12,  85,  66, -11, 0, 0, 0, 0 }, { -12,  82,  69, -11, 0, 0, 0, 0 },
    { -12,  80,  71, -11, 0, 0, 0, 0 }, { -12,  78,  73, -11, 0, 0, 0, 0 },
    { -11,  75,  75, -11, 0, 0, 0, 0 }, { -11,  73,  78, -12, 0, 0, 0, 0 },
    { -11,  71,  80, -12, 0, 0, 0, 0 }, { -11,  69,  82, -12, 0, 0, 0, 0 },
    { -11,  66,  85, -12, 0, 0, 0, 0 }, { -11,  64,  87, -12, 0, 0, 0, 0 },
    { -10,  61,  89, -12, 0, 0, 0, 0 }, { -10,  59,  91, -12, 0, 0, 0, 0 },
    { -10,  56,  93, -11, 0, 0, 0, 0 }, { -10,  54,  95, -11, 0, 0, 0, 0 },
    { - 9,  51,  97, -11, 0, 0, 0, 0 }, { - 9,  49,  99, -11, 0, 0, 0, 0 },
    { - 9,  47, 101, -11, 0, 0, 0, 0 }, { - 8,  44, 103, -11, 0, 0, 0, 0 },
    { - 8,  41, 105, -10, 0, 0, 0, 0 }, { - 8,  39, 107, -10, 0, 0, 0, 0 },
    { - 7,  37, 108, -10, 0, 0, 0, 0 }, { - 7,  34, 110, - 9, 0, 0, 0, 0 },
    { - 7,  32, 112, - 9, 0, 0, 0, 0 }, { - 6,  30, 113, - 9, 0, 0, 0, 0 },
    { - 6,  27, 115, - 8, 0, 0, 0, 0 }, { - 5,  25, 116, - 8, 0, 0, 0, 0 },
    { - 5,  22, 118, - 7, 0, 0, 0, 0 }, { - 4,  20, 119, - 7, 0, 0, 0, 0 },
    { - 4,  18, 120, - 6, 0, 0, 0, 0 }, { - 3,  15, 121, - 5, 0, 0, 0, 0 },
    { - 3,  13, 123, - 5, 0, 0, 0, 0 }, { - 3,  11, 124, - 4, 0, 0, 0, 0 },
    { - 2,   8, 125, - 3, 0, 0, 0, 0 }, { - 1,   6, 126, - 3, 0, 0, 0, 0 },
    { - 1,   4, 127, - 2, 0, 0, 0, 0 }, {   0,   2, 127, - 1, 0, 0, 0, 0 },
    // [-1, 0)
    { 0,   0, 127,   1,   0, 0, 0, 0 }, { 0, - 1, 127,   2,   0, 0, 0, 0 },
    { 1, - 3, 127,   4, - 1, 0, 0, 0 }, { 1, - 4, 126,   6, - 2, 1, 0, 0 },
    { 1, - 5, 126,   8, - 3, 1, 0, 0 }, { 1, - 6, 125,  11, - 4, 1, 0, 0 },
    { 1, - 7, 124,  13, - 4, 1, 0, 0 }, { 2, - 8, 123,  15, - 5, 1, 0, 0 },
    { 2, - 9, 122,  18, - 6, 1, 0, 0 }, { 2, -10, 121,  20, - 6, 1, 0, 0 },
    { 2, -11, 120,  22, - 7, 2, 0, 0 }, { 2, -12, 119,  25, - 8, 2, 0, 0 },
    { 3, -13, 117,  27, - 8, 2, 0, 0 }, { 3, -13, 116,  29, - 9, 2, 0, 0 },
    { 3, -14, 114,  32, -10, 3, 0, 0 }, { 3, -15, 113,  35, -10, 2, 0, 0 },
    { 3, -15, 111,  37, -11, 3, 0, 0 }, { 3, -16, 109,  40, -11, 3, 0, 0 },
    { 3, -16, 108,  42, -12, 3, 0, 0 }, { 4, -17, 106,  45, -13, 3, 0, 0 },
    { 4, -17, 104,  47, -13, 3, 0, 0 }, { 4, -17, 102,  50, -14, 3, 0, 0 },
    { 4, -17, 100,  52, -14, 3, 0, 0 }, { 4, -18,  98,  55, -15, 4, 0, 0 },
    { 4, -18,  96,  58, -15, 3, 0, 0 }, { 4, -18,  94,  60, -16, 4, 0, 0 },
    { 4, -18,  91,  63, -16, 4, 0, 0 }, { 4, -18,  89,  65, -16, 4, 0, 0 },
    { 4, -18,  87,  68, -17, 4, 0, 0 }, { 4, -18,  85,  70, -17, 4, 0, 0 },
    { 4, -18,  82,  73, -17, 4, 0, 0 }, { 4, -18,  80,  75, -17, 4, 0, 0 },
    { 4, -18,  78,  78, -18, 4, 0, 0 }, { 4, -17,  75,  80, -18, 4, 0, 0 },
    { 4, -17,  73,  82, -18, 4, 0, 0 }, { 4, -17,  70,  85, -18, 4, 0, 0 },
    { 4, -17,  68,  87, -18, 4, 0, 0 }, { 4, -16,  65,  89, -18, 4, 0, 0 },
    { 4, -16,  63,  91, -18, 4, 0, 0 }, { 4, -16,  60,  94, -18, 4, 0, 0 },
    { 3, -15,  58,  96, -18, 4, 0, 0 }, { 4, -15,  55,  98, -18, 4, 0, 0 },
    { 3, -14,  52, 100, -17, 4, 0, 0 }, { 3, -14,  50, 102, -17, 4, 0, 0 },
    { 3, -13,  47, 104, -17, 4, 0, 0 }, { 3, -13,  45, 106, -17, 4, 0, 0 },
    { 3, -12,  42, 108, -16, 3, 0, 0 }, { 3, -11,  40, 109, -16, 3, 0, 0 },
    { 3, -11,  37, 111, -15, 3, 0, 0 }, { 2, -10,  35, 113, -15, 3, 0, 0 },
    { 3, -10,  32, 114, -14, 3, 0, 0 }, { 2, - 9,  29, 116, -13, 3, 0, 0 },
    { 2, - 8,  27, 117, -13, 3, 0, 0 }, { 2, - 8,  25, 119, -12, 2, 0, 0 },
    { 2, - 7,  22, 120, -11, 2, 0, 0 }, { 1, - 6,  20, 121, -10, 2, 0, 0 },
    { 1, - 6,  18, 122, - 9, 2, 0, 0 }, { 1, - 5,  15, 123, - 8, 2, 0, 0 },
    { 1, - 4,  13, 124, - 7, 1, 0, 0 }, { 1, - 4,  11, 125, - 6, 1, 0, 0 },
    { 1, - 3,   8, 126, - 5, 1, 0, 0 }, { 1, - 2,   6, 126, - 4, 1, 0, 0 },
    { 0, - 1,   4, 127, - 3, 1, 0, 0 }, { 0,   0,   2, 127, - 1, 0, 0, 0 },

    // [0, 1)
    { 0,  0,   0, 127,   1,   0,  0,  0}, { 0,  0,  -1, 127,   2,   0,  0,  0},
    { 0,  1,  -3, 127,   4,  -2,  1,  0}, { 0,  1,  -5, 127,   6,  -2,  1,  0},
    { 0,  2,  -6, 126,   8,  -3,  1,  0}, {-1,  2,  -7, 126,  11,  -4,  2, -1},
    {-1,  3,  -8, 125,  13,  -5,  2, -1}, {-1,  3, -10, 124,  16,  -6,  3, -1},
    {-1,  4, -11, 123,  18,  -7,  3, -1}, {-1,  4, -12, 122,  20,  -7,  3, -1},
    {-1,  4, -13, 121,  23,  -8,  3, -1}, {-2,  5, -14, 120,  25,  -9,  4, -1},
    {-1,  5, -15, 119,  27, -10,  4, -1}, {-1,  5, -16, 118,  30, -11,  4, -1},
    {-2,  6, -17, 116,  33, -12,  5, -1}, {-2,  6, -17, 114,  35, -12,  5, -1},
    {-2,  6, -18, 113,  38, -13,  5, -1}, {-2,  7, -19, 111,  41, -14,  6, -2},
    {-2,  7, -19, 110,  43, -15,  6, -2}, {-2,  7, -20, 108,  46, -15,  6, -2},
    {-2,  7, -20, 106,  49, -16,  6, -2}, {-2,  7, -21, 104,  51, -16,  7, -2},
    {-2,  7, -21, 102,  54, -17,  7, -2}, {-2,  8, -21, 100,  56, -18,  7, -2},
    {-2,  8, -22,  98,  59, -18,  7, -2}, {-2,  8, -22,  96,  62, -19,  7, -2},
    {-2,  8, -22,  94,  64, -19,  7, -2}, {-2,  8, -22,  91,  67, -20,  8, -2},
    {-2,  8, -22,  89,  69, -20,  8, -2}, {-2,  8, -22,  87,  72, -21,  8, -2},
    {-2,  8, -21,  84,  74, -21,  8, -2}, {-2,  8, -22,  82,  77, -21,  8, -2},
    {-2,  8, -21,  79,  79, -21,  8, -2}, {-2,  8, -21,  77,  82, -22,  8, -2},
    {-2,  8, -21,  74,  84, -21,  8, -2}, {-2,  8, -21,  72,  87, -22,  8, -2},
    {-2,  8, -20,  69,  89, -22,  8, -2}, {-2,  8, -20,  67,  91, -22,  8, -2},
    {-2,  7, -19,  64,  94, -22,  8, -2}, {-2,  7, -19,  62,  96, -22,  8, -2},
    {-2,  7, -18,  59,  98, -22,  8, -2}, {-2,  7, -18,  56, 100, -21,  8, -2},
    {-2,  7, -17,  54, 102, -21,  7, -2}, {-2,  7, -16,  51, 104, -21,  7, -2},
    {-2,  6, -16,  49, 106, -20,  7, -2}, {-2,  6, -15,  46, 108, -20,  7, -2},
    {-2,  6, -15,  43, 110, -19,  7, -2}, {-2,  6, -14,  41, 111, -19,  7, -2},
    {-1,  5, -13,  38, 113, -18,  6, -2}, {-1,  5, -12,  35, 114, -17,  6, -2},
    {-1,  5, -12,  33, 116, -17,  6, -2}, {-1,  4, -11,  30, 118, -16,  5, -1},
    {-1,  4, -10,  27, 119, -15,  5, -1}, {-1,  4,  -9,  25, 120, -14,  5, -2},
    {-1,  3,  -8,  23, 121, -13,  4, -1}, {-1,  3,  -7,  20, 122, -12,  4, -1},
    {-1,  3,  -7,  18, 123, -11,  4, -1}, {-1,  3,  -6,  16, 124, -10,  3, -1},
    {-1,  2,  -5,  13, 125,  -8,  3, -1}, {-1,  2,  -4,  11, 126,  -7,  2, -1},
    { 0,  1,  -3,   8, 126,  -6,  2,  0}, { 0,  1,  -2,   6, 127,  -5,  1,  0},
    { 0,  1,  -2,   4, 127,  -3,  1,  0}, { 0,  0,   0,   2, 127,  -1,  0,  0},

    // [1, 2)
    { 0, 0, 0,   1, 127,   0,   0, 0 }, { 0, 0, 0, - 1, 127,   2,   0, 0 },
    { 0, 0, 1, - 3, 127,   4, - 1, 0 }, { 0, 0, 1, - 4, 126,   6, - 2, 1 },
    { 0, 0, 1, - 5, 126,   8, - 3, 1 }, { 0, 0, 1, - 6, 125,  11, - 4, 1 },
    { 0, 0, 1, - 7, 124,  13, - 4, 1 }, { 0, 0, 2, - 8, 123,  15, - 5, 1 },
    { 0, 0, 2, - 9, 122,  18, - 6, 1 }, { 0, 0, 2, -10, 121,  20, - 6, 1 },
    { 0, 0, 2, -11, 120,  22, - 7, 2 }, { 0, 0, 2, -12, 119,  25, - 8, 2 },
    { 0, 0, 3, -13, 117,  27, - 8, 2 }, { 0, 0, 3, -13, 116,  29, - 9, 2 },
    { 0, 0, 3, -14, 114,  32, -10, 3 }, { 0, 0, 3, -15, 113,  35, -10, 2 },
    { 0, 0, 3, -15, 111,  37, -11, 3 }, { 0, 0, 3, -16, 109,  40, -11, 3 },
    { 0, 0, 3, -16, 108,  42, -12, 3 }, { 0, 0, 4, -17, 106,  45, -13, 3 },
    { 0, 0, 4, -17, 104,  47, -13, 3 }, { 0, 0, 4, -17, 102,  50, -14, 3 },
    { 0, 0, 4, -17, 100,  52, -14, 3 }, { 0, 0, 4, -18,  98,  55, -15, 4 },
    { 0, 0, 4, -18,  96,  58, -15, 3 }, { 0, 0, 4, -18,  94,  60, -16, 4 },
    { 0, 0, 4, -18,  91,  63, -16, 4 }, { 0, 0, 4, -18,  89,  65, -16, 4 },
    { 0, 0, 4, -18,  87,  68, -17, 4 }, { 0, 0, 4, -18,  85,  70, -17, 4 },
    { 0, 0, 4, -18,  82,  73, -17, 4 }, { 0, 0, 4, -18,  80,  75, -17, 4 },
    { 0, 0, 4, -18,  78,  78, -18, 4 }, { 0, 0, 4, -17,  75,  80, -18, 4 },
    { 0, 0, 4, -17,  73,  82, -18, 4 }, { 0, 0, 4, -17,  70,  85, -18, 4 },
    { 0, 0, 4, -17,  68,  87, -18, 4 }, { 0, 0, 4, -16,  65,  89, -18, 4 },
    { 0, 0, 4, -16,  63,  91, -18, 4 }, { 0, 0, 4, -16,  60,  94, -18, 4 },
    { 0, 0, 3, -15,  58,  96, -18, 4 }, { 0, 0, 4, -15,  55,  98, -18, 4 },
    { 0, 0, 3, -14,  52, 100, -17, 4 }, { 0, 0, 3, -14,  50, 102, -17, 4 },
    { 0, 0, 3, -13,  47, 104, -17, 4 }, { 0, 0, 3, -13,  45, 106, -17, 4 },
    { 0, 0, 3, -12,  42, 108, -16, 3 }, { 0, 0, 3, -11,  40, 109, -16, 3 },
    { 0, 0, 3, -11,  37, 111, -15, 3 }, { 0, 0, 2, -10,  35, 113, -15, 3 },
    { 0, 0, 3, -10,  32, 114, -14, 3 }, { 0, 0, 2, - 9,  29, 116, -13, 3 },
    { 0, 0, 2, - 8,  27, 117, -13, 3 }, { 0, 0, 2, - 8,  25, 119, -12, 2 },
    { 0, 0, 2, - 7,  22, 120, -11, 2 }, { 0, 0, 1, - 6,  20, 121, -10, 2 },
    { 0, 0, 1, - 6,  18, 122, - 9, 2 }, { 0, 0, 1, - 5,  15, 123, - 8, 2 },
    { 0, 0, 1, - 4,  13, 124, - 7, 1 }, { 0, 0, 1, - 4,  11, 125, - 6, 1 },
    { 0, 0, 1, - 3,   8, 126, - 5, 1 }, { 0, 0, 1, - 2,   6, 126, - 4, 1 },
    { 0, 0, 0, - 1,   4, 127, - 3, 1 }, { 0, 0, 0,   0,   2, 127, - 1, 0 },

    // [2, 3)
    { 0, 0, 0, 0,   0, 127,   1,   0 }, { 0, 0, 0, 0, - 1, 127,   2,   0 },
    { 0, 0, 0, 0, - 2, 127,   4, - 1 }, { 0, 0, 0, 0, - 3, 126,   6, - 1 },
    { 0, 0, 0, 0, - 3, 125,   8, - 2 }, { 0, 0, 0, 0, - 4, 124,  11, - 3 },
    { 0, 0, 0, 0, - 5, 123,  13, - 3 }, { 0, 0, 0, 0, - 5, 121,  15, - 3 },
    { 0, 0, 0, 0, - 6, 120,  18, - 4 }, { 0, 0, 0, 0, - 7, 119,  20, - 4 },
    { 0, 0, 0, 0, - 7, 118,  22, - 5 }, { 0, 0, 0, 0, - 8, 116,  25, - 5 },
    { 0, 0, 0, 0, - 8, 115,  27, - 6 }, { 0, 0, 0, 0, - 9, 113,  30, - 6 },
    { 0, 0, 0, 0, - 9, 112,  32, - 7 }, { 0, 0, 0, 0, - 9, 110,  34, - 7 },
    { 0, 0, 0, 0, -10, 108,  37, - 7 }, { 0, 0, 0, 0, -10, 107,  39, - 8 },
    { 0, 0, 0, 0, -10, 105,  41, - 8 }, { 0, 0, 0, 0, -11, 103,  44, - 8 },
    { 0, 0, 0, 0, -11, 101,  47, - 9 }, { 0, 0, 0, 0, -11,  99,  49, - 9 },
    { 0, 0, 0, 0, -11,  97,  51, - 9 }, { 0, 0, 0, 0, -11,  95,  54, -10 },
    { 0, 0, 0, 0, -11,  93,  56, -10 }, { 0, 0, 0, 0, -12,  91,  59, -10 },
    { 0, 0, 0, 0, -12,  89,  61, -10 }, { 0, 0, 0, 0, -12,  87,  64, -11 },
    { 0, 0, 0, 0, -12,  85,  66, -11 }, { 0, 0, 0, 0, -12,  82,  69, -11 },
    { 0, 0, 0, 0, -12,  80,  71, -11 }, { 0, 0, 0, 0, -12,  78,  73, -11 },
    { 0, 0, 0, 0, -11,  75,  75, -11 }, { 0, 0, 0, 0, -11,  73,  78, -12 },
    { 0, 0, 0, 0, -11,  71,  80, -12 }, { 0, 0, 0, 0, -11,  69,  82, -12 },
    { 0, 0, 0, 0, -11,  66,  85, -12 }, { 0, 0, 0, 0, -11,  64,  87, -12 },
    { 0, 0, 0, 0, -10,  61,  89, -12 }, { 0, 0, 0, 0, -10,  59,  91, -12 },
    { 0, 0, 0, 0, -10,  56,  93, -11 }, { 0, 0, 0, 0, -10,  54,  95, -11 },
    { 0, 0, 0, 0, - 9,  51,  97, -11 }, { 0, 0, 0, 0, - 9,  49,  99, -11 },
    { 0, 0, 0, 0, - 9,  47, 101, -11 }, { 0, 0, 0, 0, - 8,  44, 103, -11 },
    { 0, 0, 0, 0, - 8,  41, 105, -10 }, { 0, 0, 0, 0, - 8,  39, 107, -10 },
    { 0, 0, 0, 0, - 7,  37, 108, -10 }, { 0, 0, 0, 0, - 7,  34, 110, - 9 },
    { 0, 0, 0, 0, - 7,  32, 112, - 9 }, { 0, 0, 0, 0, - 6,  30, 113, - 9 },
    { 0, 0, 0, 0, - 6,  27, 115, - 8 }, { 0, 0, 0, 0, - 5,  25, 116, - 8 },
    { 0, 0, 0, 0, - 5,  22, 118, - 7 }, { 0, 0, 0, 0, - 4,  20, 119, - 7 },
    { 0, 0, 0, 0, - 4,  18, 120, - 6 }, { 0, 0, 0, 0, - 3,  15, 121, - 5 },
    { 0, 0, 0, 0, - 3,  13, 123, - 5 }, { 0, 0, 0, 0, - 3,  11, 124, - 4 },
    { 0, 0, 0, 0, - 2,   8, 125, - 3 }, { 0, 0, 0, 0, - 1,   6, 126, - 3 },
    { 0, 0, 0, 0, - 1,   4, 127, - 2 }, { 0, 0, 0, 0,   0,   2, 127, - 1 },

    // [3, 4)
    {0, 0, 0, 0, 0, 0, 127,   1 }, {0, 0, 0, 0, 0, 0, 126,   2 },
    {0, 0, 0, 0, 0, 0, 124,   4 }, {0, 0, 0, 0, 0, 0, 122,   6 },
    {0, 0, 0, 0, 0, 0, 120,   8 }, {0, 0, 0, 0, 0, 0, 118,  10 },
    {0, 0, 0, 0, 0, 0, 116,  12 }, {0, 0, 0, 0, 0, 0, 114,  14 },
    {0, 0, 0, 0, 0, 0, 112,  16 }, {0, 0, 0, 0, 0, 0, 110,  18 },
    {0, 0, 0, 0, 0, 0, 108,  20 }, {0, 0, 0, 0, 0, 0, 106,  22 },
    {0, 0, 0, 0, 0, 0, 104,  24 }, {0, 0, 0, 0, 0, 0, 102,  26 },
    {0, 0, 0, 0, 0, 0, 100,  28 }, {0, 0, 0, 0, 0, 0,  98,  30 },
    {0, 0, 0, 0, 0, 0,  96,  32 }, {0, 0, 0, 0, 0, 0,  94,  34 },
    {0, 0, 0, 0, 0, 0,  92,  36 }, {0, 0, 0, 0, 0, 0,  90,  38 },
    {0, 0, 0, 0, 0, 0,  88,  40 }, {0, 0, 0, 0, 0, 0,  86,  42 },
    {0, 0, 0, 0, 0, 0,  84,  44 }, {0, 0, 0, 0, 0, 0,  82,  46 },
    {0, 0, 0, 0, 0, 0,  80,  48 }, {0, 0, 0, 0, 0, 0,  78,  50 },
    {0, 0, 0, 0, 0, 0,  76,  52 }, {0, 0, 0, 0, 0, 0,  74,  54 },
    {0, 0, 0, 0, 0, 0,  72,  56 }, {0, 0, 0, 0, 0, 0,  70,  58 },
    {0, 0, 0, 0, 0, 0,  68,  60 }, {0, 0, 0, 0, 0, 0,  66,  62 },
    {0, 0, 0, 0, 0, 0,  64,  64 }, {0, 0, 0, 0, 0, 0,  62,  66 },
    {0, 0, 0, 0, 0, 0,  60,  68 }, {0, 0, 0, 0, 0, 0,  58,  70 },
    {0, 0, 0, 0, 0, 0,  56,  72 }, {0, 0, 0, 0, 0, 0,  54,  74 },
    {0, 0, 0, 0, 0, 0,  52,  76 }, {0, 0, 0, 0, 0, 0,  50,  78 },
    {0, 0, 0, 0, 0, 0,  48,  80 }, {0, 0, 0, 0, 0, 0,  46,  82 },
    {0, 0, 0, 0, 0, 0,  44,  84 }, {0, 0, 0, 0, 0, 0,  42,  86 },
    {0, 0, 0, 0, 0, 0,  40,  88 }, {0, 0, 0, 0, 0, 0,  38,  90 },
    {0, 0, 0, 0, 0, 0,  36,  92 }, {0, 0, 0, 0, 0, 0,  34,  94 },
    {0, 0, 0, 0, 0, 0,  32,  96 }, {0, 0, 0, 0, 0, 0,  30,  98 },
    {0, 0, 0, 0, 0, 0,  28, 100 }, {0, 0, 0, 0, 0, 0,  26, 102 },
    {0, 0, 0, 0, 0, 0,  24, 104 }, {0, 0, 0, 0, 0, 0,  22, 106 },
    {0, 0, 0, 0, 0, 0,  20, 108 }, {0, 0, 0, 0, 0, 0,  18, 110 },
    {0, 0, 0, 0, 0, 0,  16, 112 }, {0, 0, 0, 0, 0, 0,  14, 114 },
    {0, 0, 0, 0, 0, 0,  12, 116 }, {0, 0, 0, 0, 0, 0,  10, 118 },
    {0, 0, 0, 0, 0, 0,   8, 120 }, {0, 0, 0, 0, 0, 0,   6, 122 },
    {0, 0, 0, 0, 0, 0,   4, 124 }, {0, 0, 0, 0, 0, 0,   2, 126 },

    // dummy (replicate row index 447)
    { 0, 0, 0, 0, 0, 0,  2, 126 },
};
/* clang-format on */

static int32_t clamp_i64(int64_t value, int32_t lo, int32_t hi) {
    return value < lo ? lo : value > hi ? hi : (int32_t)value;
}

/* Define the arithmetic shifts AVM uses, including for negative phases. */
static int64_t floor_shift(int64_t value, unsigned int bits) {
    return value >= 0 ? value >> bits : -1 - ((-1 - value) >> bits);
}

/* Filter rounding (ties toward positive infinity) differs from MV/model
 * rounding (ties away from zero). */
static int64_t round_shift(int64_t value, unsigned int bits) {
    return bits ? floor_shift(value + (INT64_C(1) << (bits - 1)), bits) : value;
}

static int64_t round_signed(int64_t value, unsigned int bits) {
    return value < 0 ? -round_shift(-value, bits) : round_shift(value, bits);
}

/* Exact entries of AVM's 129-element div_lut: round(2**16 / (128 + f)).
 * The normalized residual f itself must be rounded before this division. */
static int32_t resolve_divisor(uint64_t d, int *shift) {
    int msb = 0;
    for (uint64_t n = d; n > 1; n >>= 1)
        ++msb;
    const uint64_t e = d - (UINT64_C(1) << msb);
    const uint32_t f = (uint32_t)(msb > DIV_BITS ? (uint64_t)round_shift((int64_t)e, (unsigned)(msb - DIV_BITS))
                                               : e << (DIV_BITS - msb));
    const uint32_t divisor = DIV_SCALE + f;
    *shift = msb + DIV_PREC;
    return (int32_t)(((UINT32_C(1) << (DIV_BITS + DIV_PREC)) + divisor / 2) / divisor);
}

typedef struct WarpShear {
    int32_t alpha, beta, gamma, delta;
} WarpShear;

static int32_t reduce_shear(int64_t value) {
    const int32_t clamped = clamp_i64(value, INT16_MIN, INT16_MAX - REDUCE_STEP / 2);
    return (int32_t)round_signed(clamped, REDUCE_BITS) * REDUCE_STEP;
}

static int32_t abs_small(int32_t v) {
    return v < 0 ? -v : v;
}

static int derive_shear(const int32_t m[6], WarpShear *s) {
    const int64_t alpha = (int64_t)m[2] - MODEL_ONE;
    const int64_t delta = (int64_t)m[5] - MODEL_ONE;
    if (alpha < -MODEL_LINEAR_MAX || alpha > MODEL_LINEAR_MAX || delta < -MODEL_LINEAR_MAX ||
        delta > MODEL_LINEAR_MAX || m[3] < -MODEL_LINEAR_MAX || m[3] > MODEL_LINEAR_MAX ||
        m[4] < -MODEL_LINEAR_MAX || m[4] > MODEL_LINEAR_MAX)
        return 0;

    int shift;
    const int32_t inv_x = resolve_divisor((uint32_t)m[2], &shift);
    s->alpha = reduce_shear(alpha);
    s->beta = reduce_shear(m[3]);
    s->gamma = reduce_shear(round_signed((int64_t)m[4] * MODEL_ONE * inv_x, (unsigned)shift));
    s->delta = reduce_shear(delta - round_signed((int64_t)m[3] * m[4] * inv_x, (unsigned)shift));
    return 4 * abs_small(s->alpha) + 7 * abs_small(s->beta) < 3 * MODEL_ONE &&
        4 * abs_small(s->gamma) + 4 * abs_small(s->delta) < 3 * MODEL_ONE;
}

/* The LS_STEP=8 adjustments and arithmetic /16 are part of the integer
 * least-squares estimator, not equivalent to a plain covariance fit. */
static int64_t ls_product(int64_t a, int64_t b, int same_axis) {
    return floor_shift(4 * a * b + 16 * (a + b) + (same_axis ? 128 : 64), 4);
}

int svt_av2_warp_fit(SvtAv2WarpModel *out, uint32_t x, uint32_t y, int32_t mv_x, int32_t mv_y,
                     const SvtAv2WarpSample *sample, uint32_t count) {
    if (!out || !sample || !count)
        return 0;
    if (count > MAX_SAMPLES)
        count = MAX_SAMPLES;

    const int center = WARP_BLOCK / 2 - 1;
    int64_t a00 = 0, a01 = 0, a11 = 0, bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const int64_t mx = (int64_t)sample[i].mv_x - mv_x;
        const int64_t my = (int64_t)sample[i].mv_y - mv_y;
        // This revision has no separate pre-fit selectSamples call. The
        // per-axis MV check here uses a strict inequality in Q3.
        if (mx <= -LS_MV_MAX || mx >= LS_MV_MAX || my <= -LS_MV_MAX || my >= LS_MV_MAX)
            continue;
        const int64_t sx = (int64_t)sample[i].x - center * 8;
        const int64_t sy = (int64_t)sample[i].y - center * 8;
        // Normative neighbor centers are within one largest superblock.
        // This also bounds all normal-equation products for arbitrary input.
        if (sx < -LS_COORD_MAX || sx > LS_COORD_MAX || sy < -LS_COORD_MAX || sy > LS_COORD_MAX)
            return 0;
        const int64_t dx = sx + mx, dy = sy + my;
        a00 += ls_product(sx, sx, 1);
        a01 += ls_product(sx, sy, 0);
        a11 += ls_product(sy, sy, 1);
        bx0 += ls_product(sx, dx, 1);
        bx1 += ls_product(sy, dx, 0);
        by0 += ls_product(sx, dy, 0);
        by1 += ls_product(sy, dy, 1);
    }

    SvtAv2WarpModel model = {{0, 0, MODEL_ONE, 0, 0, MODEL_ONE}};
    const int64_t det = a00 * a11 - a01 * a01;
    if (det != 0) {
        int shift;
        int32_t inv = resolve_divisor((uint64_t)(det < 0 ? -det : det), &shift);
        if (det < 0)
            inv = -inv;
        shift -= MODEL_BITS;
        if (shift < 0) {
            // Match AVM's signed 16-bit reciprocal for the small-det path.
            const uint16_t low = (uint16_t)(inv * (1 << -shift));
            inv = low > INT16_MAX ? (int32_t)low - (1 << 16) : (int32_t)low;
            shift = 0;
        }
        const int64_t p[4] = {a11 * bx0 - a01 * bx1, a00 * bx1 - a01 * bx0,
                              a11 * by0 - a01 * by1, a00 * by1 - a01 * by0};
        for (int i = 0; i < 4; ++i) {
            const int id = i == 0 || i == 3 ? MODEL_ONE : 0;
            const int32_t linear = clamp_i64(round_signed(p[i] * inv, (unsigned)shift) - id,
                                             -MODEL_LINEAR_MAX, MODEL_LINEAR_MAX);
            model.m[i + 2] = id + (int32_t)round_signed(linear, REDUCE_BITS) * REDUCE_STEP;
        }
    }
    // A singular fit falls back to the identity linear part, while the
    // translation still follows the signaled block MV at its center.
    const int64_t cx = (int64_t)x + center, cy = (int64_t)y + center;
    model.m[0] = clamp_i64((int64_t)mv_x * (MODEL_ONE / 8) - (model.m[2] - MODEL_ONE) * cx - model.m[3] * cy,
                           -TRANS_LIMIT, TRANS_LIMIT - REDUCE_STEP);
    model.m[1] = clamp_i64((int64_t)mv_y * (MODEL_ONE / 8) - model.m[4] * cx - (model.m[5] - MODEL_ONE) * cy,
                           -TRANS_LIMIT, TRANS_LIMIT - REDUCE_STEP);

    WarpShear shear;
    if (!derive_shear(model.m, &shear))
        return 0;
    *out = model;
    return 1;
}

void svt_av2_warp_submv(const SvtAv2WarpModel *model, uint32_t x, uint32_t y, int32_t *mv_x, int32_t *mv_y) {
    const int32_t *m = model->m;
    const int64_t cx = (int64_t)x + 4, cy = (int64_t)y + 4;
    const int32_t hp_x = clamp_i64(((int64_t)m[2] - MODEL_ONE) * cx + m[3] * cy + m[0], INT32_MIN, INT32_MAX);
    const int32_t hp_y = clamp_i64(m[4] * cx + ((int64_t)m[5] - MODEL_ONE) * cy + m[1], INT32_MIN, INT32_MAX);
    *mv_x = clamp_i64(round_signed(hp_x, MODEL_BITS - 3), -MV_MAX, MV_MAX);
    *mv_y = clamp_i64(round_signed(hp_y, MODEL_BITS - 3), -MV_MAX, MV_MAX);
}

static uint32_t edge_coord(int64_t pos, uint32_t extent) {
    return pos < 0 ? 0 : pos >= extent ? extent - 1 : (uint32_t)pos;
}

static int32_t read_pixel(const uint8_t *p, unsigned int bytes_per_pixel) {
    return bytes_per_pixel == 1 ? p[0] : p[0] | (p[1] << 8);
}

static const int8_t *phase_coefficients(int32_t offset) {
    const int64_t phase = round_shift(offset, MODEL_BITS - PHASE_BITS) + 3 * PHASES;
    assert(phase >= 0 && phase <= 7 * PHASES);
    return warp_filter[phase];
}

static int warp_predict(const SvtAv2WarpModel *model, const uint8_t *ref, uint32_t stride_bytes,
    uint32_t width, uint32_t height, uint32_t bd, uint32_t x, uint32_t y, uint32_t subsampling,
    uint32_t block_width, uint32_t block_height, uint16_t *dst, uint32_t dst_stride,
    int compound, const uint16_t *first) {
    const unsigned int bytes_per_pixel = bd == 8 ? 1 : 2;
    const uint64_t row_bytes = (uint64_t)width * bytes_per_pixel;
    if (stride_bytes < row_bytes || dst_stride < block_width ||
        (uint64_t)(height - 1) * stride_bytes + row_bytes > SIZE_MAX ||
        (uint64_t)(block_height - 1) * dst_stride + block_width > SIZE_MAX / sizeof(*dst))
        return 0;

    const int32_t *m = model->m;
    WarpShear s;
    if (!derive_shear(m, &s))
        return 0; // Strong warps require the extended 4x4 filter.

    const int32_t h_offset = 1 << (bd + FILTER_BITS - 1);
    const int32_t v_offset = 1 << (bd + FILTER_ROUND1);
    const int32_t restore = (1 << (bd - 1)) + (1 << bd);
    const int32_t max_pixel = (1 << bd) - 1;
    for (uint32_t by = 0; by < block_height; by += TILE) {
        for (uint32_t bx = 0; bx < block_width; bx += TILE) {
            // Back-project each 8x8 plane tile's (4,4) center through luma.
            const int64_t cx = ((int64_t)x + bx + 4) << subsampling;
            const int64_t cy = ((int64_t)y + by + 4) << subsampling;
            const int64_t px = floor_shift(m[2] * cx + m[3] * cy + m[0], subsampling);
            const int64_t py = floor_shift(m[4] * cx + m[5] * cy + m[1], subsampling);
            const int64_t ix = floor_shift(px, MODEL_BITS), iy = floor_shift(py, MODEL_BITS);
            const int32_t frac_x = (int32_t)(px - ix * MODEL_ONE) & ~(REDUCE_STEP - 1);
            const int32_t frac_y = (int32_t)(py - iy * MODEL_ONE) & ~(REDUCE_STEP - 1);

            size_t ref_x[TMP_ROWS];
            for (int i = 0; i < TMP_ROWS; ++i)
                ref_x[i] = (size_t)edge_coord(ix + i - 7, width) * bytes_per_pixel;
            int32_t tmp[TMP_ROWS][TILE];
            for (int row = 0; row < TMP_ROWS; ++row) {
                const uint8_t *src_row = ref + (size_t)edge_coord(iy + row - 7, height) * stride_bytes;
                int32_t sx = frac_x + s.beta * (row - 7) - 4 * s.alpha;
                for (int col = 0; col < TILE; ++col, sx += s.alpha) {
                    const int8_t *coeffs = phase_coefficients(sx);
                    int32_t sum = h_offset;
                    for (int tap = 0; tap < TAPS; ++tap)
                        sum += coeffs[tap] * read_pixel(src_row + ref_x[col + tap], bytes_per_pixel);
                    tmp[row][col] = (int32_t)round_shift(sum, FILTER_ROUND0);
                }
            }

            for (int row = 0; row < TILE; ++row) {
                uint16_t *dst_row = dst + (size_t)(by + (uint32_t)row) * dst_stride + bx;
                int32_t sy = frac_y + s.delta * (row - 4) - 4 * s.gamma;
                for (int col = 0; col < TILE; ++col, sy += s.gamma) {
                    const int8_t *coeffs = phase_coefficients(sy);
                    int32_t sum = v_offset;
                    for (int tap = 0; tap < TAPS; ++tap)
                        sum += coeffs[tap] * tmp[row + tap][col];
                    if (compound) {
                        sum = (int32_t)round_shift(sum, COMPOUND_ROUND1);
                        if (!first) {
                            dst_row[col] = (uint16_t)sum;
                            continue;
                        }
                        const int32_t a = first[(size_t)(by + (uint32_t)row) * dst_stride + bx + col];
                        sum = (a + sum) / 2 - (restore << COMPOUND_BITS);
                        dst_row[col] = (uint16_t)clamp_i64(round_shift(sum, COMPOUND_BITS), 0, max_pixel);
                    } else {
                        dst_row[col] = (uint16_t)clamp_i64(round_shift(sum, FILTER_ROUND1) - restore, 0, max_pixel);
                    }
                }
            }
        }
    }
    return 1;
}

int svt_av2_warp_predict(const SvtAv2WarpModel *model, const uint8_t *ref, uint32_t stride_bytes, uint32_t width,
                         uint32_t height, uint32_t bd, uint32_t x, uint32_t y, uint32_t subsampling,
                         uint16_t *dst, uint32_t dst_stride) {
    if (!model || !ref || !dst || !width || !height || (bd != 8 && bd != 10) || subsampling > 1)
        return 0;
    const uint32_t size = WARP_BLOCK >> subsampling;
    return warp_predict(model, ref, stride_bytes, width, height, bd, x, y, subsampling,
        size, size, dst, dst_stride, 0, NULL);
}

int svt_av2_warp_predict_plane(const SvtAv2WarpModel* model, const SvtAv2FrameBuffer* ref,
    uint32_t plane, const SvtAv2BlockView* block, uint16_t* dst) {
    return warp_predict(model, ref->planes[plane], ref->strides[plane],
        svt_av2_picture_plane_width(ref, plane), svt_av2_picture_plane_height(ref, plane),
        ref->bit_depth, block->x, block->y, plane != 0u, block->w, block->h, dst, block->w, 0, NULL);
}

int svt_av2_warp_predict_compound(const SvtAv2WarpModel models[2], const SvtAv2FrameBuffer* first,
    const SvtAv2FrameBuffer* second, uint32_t plane, const SvtAv2BlockView* block, uint16_t* dst) {
    assert(block->w >= TILE && block->h >= TILE && block->w <= 64u && block->h <= 64u &&
        block->w % TILE == 0u && block->h % TILE == 0u);
    uint16_t intermediate[64u * 64u];
    const SvtAv2FrameBuffer* refs[] = {first, second};
    for (unsigned rank = 0; rank < 2; ++rank) {
        const SvtAv2FrameBuffer* ref = refs[rank];
        if (!warp_predict(&models[rank], ref->planes[plane], ref->strides[plane],
            svt_av2_picture_plane_width(ref, plane), svt_av2_picture_plane_height(ref, plane),
            ref->bit_depth, block->x, block->y, plane != 0u, block->w, block->h,
            rank ? dst : intermediate, block->w, 1, rank ? intermediate : NULL))
            return 0;
    }
    return 1;
}
