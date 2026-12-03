/*
 * pcl_api.h - Public C-compatible API of the Parallel Computing Laboratory
 *             native engine (pcl_core shared library).
 *
 * Design rules
 *   - Only C types cross this boundary (fixed-width integers, double, float,
 *     plain structs, char arrays). No C++ classes, exceptions or STL types.
 *   - Every entry point returns a PclStatus code. Detailed, human-readable
 *     error text is written into the result struct's `message` field.
 *   - All matrices are dense, row-major, contiguous float32 arrays.
 *   - Reduction inputs are contiguous float64 (double) arrays.
 *   - Histogram inputs are contiguous int32 arrays; counts are uint64.
 *   - Sorting inputs/outputs are contiguous int32 arrays (ascending order).
 *   - Monte Carlo pi takes no input array: samples are generated from
 *     (seed, index) by every implementation.
 *   - All times are reported in MILLISECONDS.
 *
 * Scope: environment probing, matrix multiplication (Phase 1),
 *        sum reduction (Phase 2), histogram (Phase 3), sorting (Phase 4),
 *        Monte Carlo pi estimation (Phase 5), population fitness
 *        evaluation (Workload 6, API v6).
 *
 * Versioning: PCL_API_VERSION is bumped whenever functions or structs are
 * added or changed. Existing functions and struct layouts are never changed
 * in place; new functionality gets new functions and new structs.
 */
#ifndef PCL_API_H
#define PCL_API_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(PCL_BUILDING_DLL)
#    define PCL_API __declspec(dllexport)
#  else
#    define PCL_API __declspec(dllimport)
#  endif
#else
#  define PCL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bump whenever a struct layout or function signature changes. */
#define PCL_API_VERSION 6   /* 2: reduction API, mode aliases, pcl_struct_size
                                3: histogram API, distributions
                                4: sorting API
                                5: Monte Carlo pi API
                                6: population fitness evaluation (Workload 6),
                                   pcl_struct_field_offset, pcl_build_info  */

#define PCL_MESSAGE_LEN 256

/* ------------------------------------------------------------------------ */
/* Status codes                                                              */
/* ------------------------------------------------------------------------ */
typedef enum PclStatus {
    PCL_OK                     = 0,
    PCL_ERR_INVALID_ARGUMENT   = 1, /* bad dimensions, null pointers, bad mode  */
    PCL_ERR_OUT_OF_MEMORY      = 2, /* host or device allocation failed/too big  */
    PCL_ERR_OPENMP_UNAVAILABLE = 3, /* library was built without OpenMP          */
    PCL_ERR_CUDA_UNAVAILABLE   = 4, /* no CUDA device / driver / runtime         */
    PCL_ERR_CUDA_RUNTIME       = 5, /* a CUDA call or kernel launch failed       */
    PCL_ERR_VALIDATION_FAILED  = 6, /* result did not match the reference        */
    PCL_ERR_INTERNAL           = 7  /* unexpected C++ exception                  */
} PclStatus;

/* ------------------------------------------------------------------------ */
/* Execution modes                                                           */
/* ------------------------------------------------------------------------ */
/* Every problem has the same four modes. Mode 2 is the problem's basic CUDA
 * implementation and mode 3 its optimized one; the matrix-specific names are
 * kept as aliases:
 *   matrix multiplication: 2 = global-memory kernel, 3 = shared-memory tiled
 *   reduction:             2 = interleaved tree, 3 = grid-stride + shuffles
 *   histogram:             2 = global atomics,   3 = shared-memory sub-histograms
 *   sorting:               2 = 1-bit radix sort, 3 = 4-bit tiled radix sort
 *   Monte Carlo pi:        2 = CUDA kernel; mode 3 is not defined (rejected) */
typedef enum PclMode {
    PCL_MODE_SEQUENTIAL     = 0, /* single-threaded C++                       */
    PCL_MODE_OPENMP         = 1, /* multi-threaded C++ (OpenMP)               */
    PCL_MODE_CUDA_BASIC     = 2, /* basic CUDA implementation                 */
    PCL_MODE_CUDA_OPTIMIZED = 3, /* optimized CUDA implementation             */
    PCL_MODE_CUDA_GLOBAL    = 2, /* matmul alias of PCL_MODE_CUDA_BASIC       */
    PCL_MODE_CUDA_TILED     = 3  /* matmul alias of PCL_MODE_CUDA_OPTIMIZED   */
} PclMode;

/* Identifiers for pcl_struct_size(). */
typedef enum PclStructId {
    PCL_STRUCT_BENCH_CONFIG  = 0,
    PCL_STRUCT_MATMUL_RESULT = 1,
    PCL_STRUCT_DEVICE_INFO   = 2,
    PCL_STRUCT_REDUCE_RESULT = 3,
    PCL_STRUCT_TIMING_STATS  = 4,
    PCL_STRUCT_HIST_SPEC     = 5,
    PCL_STRUCT_HIST_RESULT   = 6,
    PCL_STRUCT_SORT_RESULT   = 7,
    PCL_STRUCT_MC_SPEC       = 8,
    PCL_STRUCT_MC_RESULT     = 9,
    /* API v6 */
    PCL_STRUCT_POPEVAL_TABLES    = 10,
    PCL_STRUCT_POPEVAL_CONSTANTS = 11,
    PCL_STRUCT_POPEVAL_GENSPEC   = 12,
    PCL_STRUCT_POPEVAL_SPEC      = 13,
    PCL_STRUCT_POPEVAL_RESULT    = 14,
    PCL_STRUCT_TIMING_QUARTILES  = 15,
    PCL_STRUCT_FIELD_LAYOUT      = 16,
    PCL_STRUCT_BUILD_INFO        = 17,
    PCL_STRUCT_POPEVAL_MEMORY    = 18
} PclStructId;

/* Field kinds reported by pcl_struct_field_offset(). */
typedef enum PclFieldKind {
    PCL_FIELD_SCALAR  = 0,
    PCL_FIELD_POINTER = 1,
    PCL_FIELD_ARRAY   = 2,   /* fixed-size array (e.g. char message[256])  */
    PCL_FIELD_STRUCT  = 3    /* nested struct (e.g. PclTimingStats)         */
} PclFieldKind;

/* Input distributions for pcl_hist_generate(). All draw integers in
 * [min_value, max_value] (W = max - min + 1 values):
 *   UNIFORM      : every value equally likely.
 *   NORMAL       : Irwin-Hall (sum of 12 uniforms) bell curve centred in the
 *                  range, sd = W/12, support strictly inside the range.
 *   SKEWED       : min + floor(W * u^3): piled up at the low end.
 *   CONCENTRATED : 95% exactly one value (min + floor(W/3)), 5% uniform. */
typedef enum PclDistribution {
    PCL_DIST_UNIFORM      = 0,
    PCL_DIST_NORMAL       = 1,
    PCL_DIST_SKEWED       = 2,
    PCL_DIST_CONCENTRATED = 3
} PclDistribution;

/* Input datasets for pcl_sort_generate(). Deterministic for (n, seed):
 *   UNIFORM       : uniform over the full int32 range [INT32_MIN, INT32_MAX]
 *   SORTED        : UNIFORM values in ascending order
 *   REVERSE       : UNIFORM values in descending order
 *   NEARLY_SORTED : SORTED with max(1, n/100) random position swaps
 *   DUPLICATES    : only 16 distinct values, including INT32_MIN, 0, INT32_MAX
 *   MIXED_SIGN    : uniform in [-1000000, 1000000] (negative, zero, positive) */
typedef enum PclSortDistribution {
    PCL_SORT_UNIFORM       = 0,
    PCL_SORT_SORTED        = 1,
    PCL_SORT_REVERSE       = 2,
    PCL_SORT_NEARLY_SORTED = 3,
    PCL_SORT_DUPLICATES    = 4,
    PCL_SORT_MIXED_SIGN    = 5
} PclSortDistribution;

/* n is limited to 2^31 - 1 (32-bit GPU offsets). n == 0 is valid: an empty
 * array is already sorted (no work, no timings). */
#define PCL_SORT_MAX_N    2147483647LL

/* Monte Carlo pi: 1 <= samples <= 2^62 (the sample counter 2*i+stream must
 * not overflow 64 bits). */
#define PCL_MC_MAX_SAMPLES 4611686018427387904LL

#define PCL_HIST_MAX_BINS 65536
/* n is limited to 2^31 - 1 so that 32-bit GPU counters cannot overflow. */
#define PCL_HIST_MAX_N    2147483647LL

/* ------------------------------------------------------------------------ */
/* Structures                                                                */
/* ------------------------------------------------------------------------ */

/* Summary statistics over the measured repetitions (milliseconds). */
typedef struct PclTimingStats {
    double  median_ms;
    double  min_ms;
    double  max_ms;
    double  mean_ms;
    double  stddev_ms;  /* sample standard deviation (n-1); 0 when n == 1 */
    int32_t samples;
    int32_t reserved;
} PclTimingStats;

/* Benchmark configuration. Zero-initialise and set what you need; zero values
 * for tolerances select the documented defaults. */
typedef struct PclBenchConfig {
    int32_t repetitions;   /* measured runs, >= 1                               */
    int32_t warmup_runs;   /* untimed runs before measuring, >= 0               */
    int32_t num_threads;   /* OpenMP threads; <= 0 means "OpenMP default"       */
    int32_t validate;      /* 1 = compare output with a reference               */
    double  rel_tol;       /* 0 -> default 1e-4                                 */
    double  abs_tol;       /* 0 -> default 1e-4 * sqrt(K)                       */
} PclBenchConfig;

/* Result of one matrix-multiplication benchmark.
 *
 * Measurement boundaries:
 *   CPU modes : `compute` = time of the multiplication only (inputs already in
 *               memory, output buffer already allocated). `end_to_end` equals
 *               `compute`; `h2d`/`d2h` have samples == 0.
 *   CUDA modes: `compute`    = kernel-only time (CUDA events around the launch)
 *               `h2d`        = host->device copy of A and B
 *               `d2h`        = device->host copy of C
 *               `end_to_end` = H2D + kernel + D2H, one event pair around all.
 *               Device allocation and CUDA context creation are NOT included;
 *               allocation time is reported separately in `setup_ms`.
 */
typedef struct PclMatmulResult {
    int32_t status;              /* PclStatus                                    */
    int32_t mode;                /* PclMode that was executed                    */
    int32_t m, n, k;             /* C(m x n) = A(m x k) * B(k x n)               */
    int32_t threads_used;        /* OpenMP threads actually used (1 for seq,
                                    0 for CUDA)                                   */
    int32_t block_x, block_y;    /* CUDA thread-block shape (0 for CPU)          */
    int32_t grid_x, grid_y;      /* CUDA grid shape (0 for CPU)                  */
    int32_t warmup_runs;
    int32_t validated;           /* 1 if a reference comparison was performed    */
    int32_t valid;               /* 1 if within tolerance (only if validated)    */
    int32_t mismatches;          /* elements outside tolerance                   */
    double  max_abs_error;
    double  max_rel_error;
    double  rel_tol_used;
    double  abs_tol_used;
    double  setup_ms;            /* CUDA device allocation time (one-off)        */
    double  gflops;              /* 2*m*n*k / median(compute)                    */
    PclTimingStats compute;
    PclTimingStats h2d;
    PclTimingStats d2h;
    PclTimingStats end_to_end;
    char    message[PCL_MESSAGE_LEN];
} PclMatmulResult;

/* Result of one reduction benchmark (sum of n doubles).
 *
 * Measurement boundaries are the same as for PclMatmulResult:
 *   CPU modes : `compute` = summation only; `end_to_end` == `compute`.
 *   CUDA modes: `compute`    = all reduction kernel launches (CUDA events)
 *               `h2d`        = copy of the input array to the device
 *               `d2h`        = copy of the 8-byte result back to the host
 *               `end_to_end` = H2D + kernels + D2H.
 *               Allocation (setup_ms) and context creation are excluded.
 * Validation: |sum - reference_sum| <= tolerance. The default tolerance is
 * the worst-case bound for ANY summation order (see validation.cpp). */
typedef struct PclReduceResult {
    int32_t status;              /* PclStatus                                    */
    int32_t mode;                /* PclMode that was executed                    */
    int64_t n;                   /* number of elements                           */
    int32_t threads_used;        /* OpenMP threads (1 for seq, 0 for CUDA)       */
    int32_t block_size;          /* CUDA threads per block (0 for CPU)           */
    int32_t grid_size;           /* CUDA blocks of the first launch (0 for CPU)  */
    int32_t kernel_launches;     /* CUDA launches per execution (0 for CPU)      */
    int32_t warmup_runs;
    int32_t validated;           /* 1 if compared with a reference               */
    int32_t valid;               /* 1 if within tolerance (only if validated)    */
    int32_t reserved;
    double  sum;                 /* result of the last measured run              */
    double  reference_sum;       /* reference used for validation                */
    double  abs_error;           /* |sum - reference_sum|                        */
    double  tolerance;           /* allowed |sum - reference_sum|                */
    double  setup_ms;            /* CUDA device allocation time (one-off)        */
    double  throughput_gbs;      /* n * 8 bytes / median(compute), GB/s          */
    PclTimingStats compute;
    PclTimingStats h2d;
    PclTimingStats d2h;
    PclTimingStats end_to_end;
    char    message[PCL_MESSAGE_LEN];
} PclReduceResult;

/* Histogram specification.
 * Bin rule (exact integer arithmetic, identical in every mode):
 *   W = max_value - min_value + 1
 *   bin(x) = floor((x - min_value) * bins / W)  for min_value <= x <= max_value
 * so min_value falls in bin 0 and max_value in bin bins-1 (inclusive upper
 * boundary). Values outside the range are counted in `out_of_range` and in no
 * bin; sum(bins) + out_of_range == n always.
 * Constraints: 1 <= bins <= min(W, PCL_HIST_MAX_BINS), min_value <= max_value. */
typedef struct PclHistSpec {
    int32_t bins;
    int32_t min_value;
    int32_t max_value;
    int32_t reserved;    /* must be 0 */
} PclHistSpec;

/* Result of one histogram benchmark. Measurement boundaries:
 *   CPU modes : `compute` = histogram computation only (including the private
 *               histograms and merge for OpenMP); `end_to_end` == `compute`.
 *   CUDA modes: `compute`    = counter reset (cudaMemsetAsync) + histogram
 *                              kernel launch(es), CUDA events
 *               `h2d`        = copy of the int32 input to the device
 *               `d2h`        = copy of the (bins + 1) 32-bit counters back
 *               `end_to_end` = H2D + compute + D2H.
 *               Allocation (setup_ms) and context creation are excluded.
 * Validation compares EVERY bin and the out-of-range count exactly (integer
 * counts: no tolerance). */
typedef struct PclHistResult {
    int32_t status;              /* PclStatus                                    */
    int32_t mode;                /* PclMode                                      */
    int64_t n;                   /* input elements                               */
    int32_t bins;
    int32_t min_value;
    int32_t max_value;
    int32_t threads_used;        /* OpenMP threads (1 seq, 0 CUDA)               */
    int32_t block_size;          /* CUDA threads per block (0 for CPU)           */
    int32_t grid_size;           /* CUDA blocks per launch (0 for CPU)           */
    int32_t kernel_launches;     /* histogram kernel launches per execution      */
    int32_t shared_mem_bytes;    /* dynamic shared memory per block (shared mode)*/
    int32_t replicas;            /* sub-histograms per block (shared mode)       */
    int32_t bin_windows;         /* passes over the input (shared mode)          */
    int32_t warmup_runs;
    int32_t validated;           /* 1 if compared with a reference               */
    int32_t valid;               /* 1 if every bin + out_of_range matched        */
    int32_t mismatched_bins;     /* bins that differ from the reference          */
    int64_t total_count;         /* sum of all bins                              */
    int64_t out_of_range;        /* values outside [min_value, max_value]        */
    int64_t max_bin_count;       /* largest bin (contention indicator)           */
    int64_t reserved64;
    double  setup_ms;            /* CUDA device allocation time (one-off)        */
    double  throughput_melems;   /* n / median(compute), million elements / s    */
    PclTimingStats compute;
    PclTimingStats h2d;
    PclTimingStats d2h;
    PclTimingStats end_to_end;
    char    message[PCL_MESSAGE_LEN];
} PclHistResult;

/* Result of one sorting benchmark. Measurement boundaries:
 *   CPU modes : `compute` = the sort only. Before every run the unsorted
 *               input is copied into the work buffer (UNTIMED), and the
 *               OpenMP merge workspace is allocated once before timing.
 *               `end_to_end` == `compute`.
 *   CUDA modes: `compute`    = all sort kernels (sign flips, every pass with
 *                              its histogram/flags, scan and scatter kernels)
 *               `h2d`        = upload of the n input keys
 *               `d2h`        = download of the n sorted keys
 *               `end_to_end` = H2D + compute + D2H.
 *               Device allocation (setup_ms) and context creation excluded.
 * Validation (exact): output == reference element by element, output is
 * non-decreasing, and the output is a permutation of the input (multiset
 * fingerprint, independent of the reference). */
typedef struct PclSortResult {
    int32_t status;              /* PclStatus                                    */
    int32_t mode;                /* PclMode                                      */
    int64_t n;
    int32_t threads_used;        /* OpenMP threads (1 seq, 0 CUDA)               */
    int32_t chunks;              /* OpenMP sorted chunks (0 otherwise)           */
    int32_t merge_rounds;        /* OpenMP merge rounds (0 otherwise)            */
    int32_t block_size;          /* CUDA threads per block (0 for CPU)           */
    int32_t grid_size;           /* CUDA blocks per pass (0 for CPU)             */
    int32_t passes;              /* CUDA radix passes (0 for CPU)                */
    int32_t bits_per_pass;       /* CUDA radix digit width (0 for CPU)           */
    int32_t kernel_launches;     /* CUDA launches per sort (0 for CPU)           */
    int32_t warmup_runs;
    int32_t validated;           /* 1 if checked                                 */
    int32_t valid;               /* 1 if all three checks passed                 */
    int32_t matches_reference;   /* output == reference                          */
    int32_t is_sorted;           /* output non-decreasing                        */
    int32_t is_permutation;      /* same multiset as the input                   */
    int64_t mismatches;          /* elements differing from the reference        */
    int64_t first_mismatch;      /* index of the first difference, -1 if none    */
    double  setup_ms;            /* CUDA device allocation time (one-off)        */
    double  throughput_melems;   /* n / median(compute), million keys / s        */
    PclTimingStats compute;
    PclTimingStats h2d;
    PclTimingStats d2h;
    PclTimingStats end_to_end;
    char    message[PCL_MESSAGE_LEN];
} PclSortResult;

/* Monte Carlo pi specification.
 * Sample i is the integer point (x, y), x, y in [0, 2^31):
 *     s0 = splitmix64(seed)
 *     x  = splitmix64(s0 ^ (2i))     >> 33
 *     y  = splitmix64(s0 ^ (2i + 1)) >> 33
 *     inside  <=>  x^2 + y^2 <= 2^62   (exact 64-bit integer arithmetic)
 * pi ~ 4 * inside / samples. Every mode evaluates exactly these samples.
 * cuda_block_size / cuda_grid_size only affect CUDA mode (0 = defaults:
 * 256 threads, SMs x 8 blocks); the count does not depend on them. */
typedef struct PclMcSpec {
    int64_t  samples;
    uint64_t seed;
    int32_t  cuda_block_size;   /* 0 or a multiple of 32 in [32, 1024]        */
    int32_t  cuda_grid_size;    /* 0 or >= 1                                   */
} PclMcSpec;

/* Result of one Monte Carlo benchmark. Measurement boundaries:
 *   CPU modes : `compute` = sample generation + test + count (all of it).
 *               `end_to_end` == `compute`.
 *   CUDA mode : `compute`    = counter reset + kernel (CUDA events)
 *               `h2d`        = none: samples are generated on the device
 *                              (reported with samples == 0)
 *               `d2h`        = copy of the 8-byte count
 *               `end_to_end` = compute + D2H (one event pair).
 * Statistics (identical for every mode, since all modes count the same
 * samples): pi_estimate, abs_error = |pi_estimate - pi|, and the theoretical
 * standard error 4*sqrt(p(1-p)/N), p = pi/4. These describe the estimator,
 * not the implementation. */
typedef struct PclMcResult {
    int32_t  status;            /* PclStatus                                    */
    int32_t  mode;              /* PclMode                                      */
    int64_t  samples;
    uint64_t seed;
    int64_t  inside;            /* points inside the quarter disc               */
    int64_t  reference_inside;  /* sequential (or caller) count                 */
    int32_t  threads_used;      /* OpenMP threads (1 seq, 0 CUDA)               */
    int32_t  block_size;        /* CUDA threads per block (0 for CPU)           */
    int32_t  grid_size;         /* CUDA blocks (0 for CPU)                      */
    int32_t  warmup_runs;
    int32_t  validated;
    int32_t  valid;             /* inside == reference, 0 <= inside <= samples  */
    double   pi_estimate;
    double   abs_error;         /* |pi_estimate - pi|                           */
    double   std_error;         /* theoretical standard error of the estimate   */
    double   setup_ms;          /* CUDA device allocation time (one-off)        */
    double   throughput_msamples; /* samples / median(compute), million / s    */
    PclTimingStats compute;
    PclTimingStats h2d;
    PclTimingStats d2h;
    PclTimingStats end_to_end;
    char     message[PCL_MESSAGE_LEN];
} PclMcResult;

/* CUDA device information. `available` is 1 only if a test kernel was
 * actually launched on the device and produced the correct result. */
typedef struct PclDeviceInfo {
    int32_t available;
    int32_t device_count;
    int32_t device_index;
    int32_t cc_major, cc_minor;
    int32_t multiprocessors;
    int32_t max_threads_per_block;
    int32_t shared_mem_per_block;   /* bytes */
    int32_t runtime_version;        /* e.g. 12060 */
    int32_t driver_version;         /* e.g. 12070 */
    int32_t reserved;
    double  total_mem_mb;
    double  free_mem_mb;
    char    name[PCL_MESSAGE_LEN];
    char    message[PCL_MESSAGE_LEN];
} PclDeviceInfo;

/* ------------------------------------------------------------------------ */
/* Population fitness evaluation (Workload 6, API v6)                        */
/* ------------------------------------------------------------------------ */
/* Model (adapted from TierMind-GPU, github.com/Chandan17kota/PAGP_EL):
 * N items, K = 3 tiers, a population of P candidate placements
 * genes[p*N + i] = x in {0, 1, 2}; any gene x >= 3 is INVALID.
 * Per candidate the 11 raw aggregates are, over items with a valid gene:
 *   [0]  STORAGE  = sum cost[i*3 + x]
 *   [1]  WLAT     = sum wlat[i*3 + x]
 *   [2]  MOVED    = sum size[i] * (x != current[i])
 *   [3+k] GB_k    = sum size[i] * (x == k)            k = 0, 1, 2
 *   [6+k] IOPS_k  = sum lam[i]  * (x == k)
 *   [9]  CRIT     = sum bad[i*3 + x]                  (integer count)
 *   [10] INVALID  = #{i : x >= 3}                     (integer count, all items)
 * Objectives F (3) and constraints G (10) are derived on the host from the
 * aggregates by pcl_popeval_derive() (see its comment). */
#define PCL_POPEVAL_TIERS           3
#define PCL_POPEVAL_NUM_AGG         11
#define PCL_POPEVAL_NUM_OBJ         3
#define PCL_POPEVAL_NUM_CON         10
#define PCL_POPEVAL_MAX_POPULATION  65535          /* CUDA grid.y limit        */
#define PCL_POPEVAL_MAX_ITEMS       2147483647LL   /* N <= 2^31 - 1            */
#define PCL_POPEVAL_MAX_CELLS       2147483647LL   /* P * N <= 2^31 - 1        */
/* Exact-integer tables: cost/wlat in [1, 786432], size/lam in [1, 65536]. */
#define PCL_POPEVAL_EXACT_MAX_TABLE 786432
#define PCL_POPEVAL_EXACT_MAX_SIZE  65536

typedef enum PclPopEvalAggregate {
    PCL_AGG_STORAGE = 0, PCL_AGG_WLAT = 1, PCL_AGG_MOVED = 2,
    PCL_AGG_GB0 = 3, PCL_AGG_GB1 = 4, PCL_AGG_GB2 = 5,
    PCL_AGG_IOPS0 = 6, PCL_AGG_IOPS1 = 7, PCL_AGG_IOPS2 = 8,
    PCL_AGG_CRIT = 9, PCL_AGG_INVALID = 10
} PclPopEvalAggregate;

typedef enum PclPopEvalProfile {
    PCL_POPEVAL_PROFILE_ONPREM = 0,
    PCL_POPEVAL_PROFILE_CLOUD  = 1
} PclPopEvalProfile;

typedef enum PclPopEvalValueKind {
    PCL_POPEVAL_VALUES_REALISTIC = 0,
    PCL_POPEVAL_VALUES_EXACT     = 1   /* integer-valued, see docs/workload6_spec.md */
} PclPopEvalValueKind;

typedef enum PclPopEvalPopulationKind {
    PCL_POPEVAL_POP_UNIFORM      = 0,  /* x uniform in {0,1,2}                        */
    PCL_POPEVAL_POP_NEAR_CURRENT = 1,  /* x = current, flipped with probability param
                                          to one of the two other tiers (uniformly)  */
    PCL_POPEVAL_POP_SINGLE_TIER  = 2   /* candidate p: every gene = p mod 3          */
} PclPopEvalPopulationKind;

/* Caller-owned input tables, row-major [i*3 + k]. All values finite, >= 0. */
typedef struct PclPopEvalTables {
    int64_t        n_items;    /* N, 1 .. 2^31-1                              */
    const double*  cost;       /* N*3                                         */
    const double*  wlat;       /* N*3                                         */
    const uint8_t* bad;        /* N*3, 0 or 1                                 */
    const double*  size;       /* N                                           */
    const double*  lam;        /* N                                           */
    const uint8_t* current;    /* N, 0..2                                     */
} PclPopEvalTables;

/* Constants of the derived objectives / constraints.
 *   budget     > 0, or +inf (unconstrained)
 *   mig_budget >= 0, or +inf (unconstrained)
 *   mu >= 0, sum_w > 0, capacity[k] > 0, iops_limit[k] > 0: all finite.
 * iops_limit already includes the 0.8 headroom. NaN is always rejected. */
typedef struct PclPopEvalConstants {
    double budget;
    double mig_budget;
    double mu;
    double sum_w;
    double capacity[3];
    double iops_limit[3];
} PclPopEvalConstants;

/* Table generator specification. reserved[] must be zero. */
typedef struct PclPopEvalGenSpec {
    int64_t  n_items;          /* 1 .. 2^31-1                                 */
    uint64_t seed;
    int32_t  profile;          /* PclPopEvalProfile                           */
    int32_t  value_kind;       /* PclPopEvalValueKind                         */
    double   budget_phi;       /* >= 0: budget = (1+phi) * sum cost[i,current] */
    double   mig_frac;         /* >= 0: mig_budget = mig_frac * sum size      */
    int32_t  reserved[4];
} PclPopEvalGenSpec;

/* Execution specification. EVERY field uses 0 = "default of the mode"; the
 * values actually used are reported in PclPopEvalResult.resolved.
 *   omp_strategy : 1 population-parallel, 2 item-parallel     (mode 1 only)
 *   omp_schedule : 1 static, 2 dynamic                        (mode 1 only)
 *   cuda_block_size : multiple of 32 in [32, 1024]            (modes 2, 3)
 *   grid_items   : >= 1 blocks along the items                (modes 2, 3)
 *   gene_bytes   : 1 (uint8) or 4 (int32, widened on the host, untimed)
 *   tables       : 1 resident on the device, 2 re-uploaded every run
 *   cand_tile    : candidates per thread T in {1, 2, 4, 8}
 *   layout       : 1 AoS, 2 SoA
 *   block_reduce : 1 shared-memory tree, 2 warp shuffle
 *   final_reduce : 1 deterministic two-stage, 2 FP64 atomics
 *   exact_validation : 0 error-bound comparison, 1 bit-exact comparison
 *                      (tables must be integer-valued, see docs)
 * Mode 2 (CUDA basic, the S0 baseline) accepts only 0 or the S0 value for
 * gene_bytes (4), tables (2), cand_tile (1), layout (1), block_reduce (1) and
 * final_reduce (1). CPU modes require every CUDA field to be 0; CUDA modes
 * require the OpenMP fields to be 0. reserved[] must be zero. */
typedef struct PclPopEvalSpec {
    int32_t population;        /* P, 0 .. 65535                               */
    int32_t omp_strategy;
    int32_t omp_schedule;
    int32_t cuda_block_size;
    int32_t grid_items;
    int32_t gene_bytes;
    int32_t tables;
    int32_t cand_tile;
    int32_t layout;
    int32_t block_reduce;
    int32_t final_reduce;
    int32_t exact_validation;
    int32_t reserved[4];
} PclPopEvalSpec;

/* Quartiles of the measured samples (linear interpolation between order
 * statistics, NumPy's default). valid = 1 only when samples >= 8. */
typedef struct PclTimingQuartiles {
    double  q1_ms;
    double  q3_ms;
    double  iqr_ms;
    int32_t samples;
    int32_t valid;
} PclTimingQuartiles;

/* Result of one population-evaluation benchmark. Measurement boundaries:
 *   CPU modes : `compute` = the whole evaluation; `end_to_end` == `compute`.
 *   CUDA modes: `h2d` = genes (+ tables when re-uploaded), `compute` = all
 *               kernels incl. the final reduction, `d2h` = P*11 doubles,
 *               `end_to_end` = one event pair around all of it. Resident
 *               tables are uploaded once (`table_upload_ms`). */
typedef struct PclPopEvalResult {
    int32_t  status;
    int32_t  mode;
    int64_t  n_items;
    int32_t  population;
    int32_t  threads_used;
    int32_t  block_size;
    int32_t  grid_size;
    int32_t  warmup_runs;
    int32_t  validated;
    int32_t  valid;
    int32_t  validated_runs;
    int32_t  first_failed_run;   /* -1 if none                                 */
    int32_t  exact;              /* 1 = bit-exact comparison was used          */
    int32_t  regs_per_thread;    /* -1 for CPU modes                           */
    int32_t  local_bytes;        /* per-thread local memory (spills), -1 CPU   */
    double   max_error_ratio;    /* max |got - ref| / bound                    */
    double   setup_ms;
    double   table_upload_ms;
    int64_t  h2d_bytes_per_run;
    int64_t  host_bytes;
    int64_t  device_bytes;
    double   throughput_mitems;  /* P*N / median(compute) / 1e6               */
    PclPopEvalSpec     resolved; /* spec after defaults were applied          */
    PclTimingStats     compute;
    PclTimingStats     h2d;
    PclTimingStats     d2h;
    PclTimingStats     end_to_end;
    PclTimingQuartiles compute_q;
    PclTimingQuartiles end_to_end_q;
    char     message[PCL_MESSAGE_LEN];
} PclPopEvalResult;

/* Layout of one field of a public struct (see pcl_struct_field_offset). */
typedef struct PclFieldLayout {
    int64_t struct_size;
    int64_t struct_align;
    int64_t field_offset;
    int64_t field_size;
    int32_t field_count;
    int32_t field_kind;          /* PclFieldKind                               */
} PclFieldLayout;

/* Compile-time description of the library build. */
typedef struct PclBuildInfo {
    int32_t api_version;
    int32_t openmp_version;      /* _OPENMP, 0 without OpenMP                  */
    int32_t cuda_enabled;        /* 1: CUDA code compiled in                   */
    int32_t cuda_arch;           /* e.g. 86                                    */
    int32_t msvc_full_ver;       /* _MSC_FULL_VER, 0 for other compilers       */
    int32_t nvcc_major;
    int32_t nvcc_minor;
    int32_t debug;               /* 1 for a Debug build                        */
    char    build_type[64];
    char    cxx_flags[PCL_MESSAGE_LEN];
    char    cuda_flags[PCL_MESSAGE_LEN];
} PclBuildInfo;

/* Memory needed by one population-evaluation call, in bytes.
 * Host:   tables 68N and genes P*N (caller-owned, counted only when
 *         include_caller_buffers = 1); reference 2*88P (sum + compensation);
 *         output 88P; temp = OpenMP item-parallel partials 88*T*P, or, for
 *         CUDA modes, the widened int32 genes 4*P*N (gene_bytes = 4) plus the
 *         packed AoS table records 72N (layout 1).
 * Device: tables 72N (AoS) or 68N (SoA); genes P*N*gene_bytes; partials
 *         88*grid_items*ceil(P/T)*T (two-stage) or 0 (atomics); output 88P.
 * host_ok  : host_total   <= 0.8 * host_available (available physical RAM)
 * device_ok: device_total <= 0.9 * device_available (cudaMemGetInfo free)
 * *_available is -1 when it cannot be queried (device: CPU modes). */
typedef struct PclPopEvalMemory {
    int64_t host_tables;
    int64_t host_genes;
    int64_t host_reference;
    int64_t host_output;
    int64_t host_temp;
    int64_t host_total;
    int64_t dev_tables;
    int64_t dev_genes;
    int64_t dev_partials;
    int64_t dev_output;
    int64_t dev_total;
    int64_t host_available;
    int64_t dev_available;
    int32_t host_ok;
    int32_t device_ok;
} PclPopEvalMemory;

/* ------------------------------------------------------------------------ */
/* Library / environment                                                     */
/* ------------------------------------------------------------------------ */
PCL_API int32_t     pcl_api_version(void);
/* sizeof() of the public structs, so foreign bindings (ctypes) can verify
 * that their struct definitions match this build. Any pointer may be NULL. */
PCL_API void        pcl_abi_sizes(int32_t* bench_config, int32_t* matmul_result,
                                  int32_t* device_info);
/* sizeof() of the struct identified by a PclStructId, or -1 if unknown. */
PCL_API int32_t     pcl_struct_size(int32_t struct_id);
/* Layout of field `field_index` (declaration order; arrays and nested structs
 * count as one field) of the struct `struct_id`, from offsetof / sizeof /
 * alignof. struct_size, struct_align and field_count are filled whenever the
 * struct id is known, also when field_index is out of range (which returns
 * PCL_ERR_INVALID_ARGUMENT). */
PCL_API int32_t     pcl_struct_field_offset(int32_t struct_id, int32_t field_index,
                                            PclFieldLayout* out);
/* Compile-time build description (compiler, flags, CUDA architecture). */
PCL_API int32_t     pcl_build_info(PclBuildInfo* out);
PCL_API const char* pcl_status_string(int32_t status);
PCL_API const char* pcl_mode_string(int32_t mode);

/* Returns the _OPENMP date macro the library was built with (e.g. 200203),
 * or 0 if the library was built without OpenMP. */
PCL_API int32_t pcl_openmp_version(void);
/* omp_get_max_threads(), or 1 without OpenMP. */
PCL_API int32_t pcl_openmp_max_threads(void);

/* Probes device 0 and runs a tiny verification kernel. */
PCL_API int32_t pcl_cuda_probe(PclDeviceInfo* out);

/* ------------------------------------------------------------------------ */
/* Deterministic input generation                                            */
/* ------------------------------------------------------------------------ */
/* Fills out[0..count) with values uniformly distributed in [-1, 1).
 * value[i] depends only on (seed, i): identical on every run and platform. */
PCL_API int32_t pcl_fill_uniform(float* out, int64_t count, uint64_t seed);
/* Same values as pcl_fill_uniform (exactly), stored as double. */
PCL_API int32_t pcl_fill_uniform_f64(double* out, int64_t count, uint64_t seed);

/* ------------------------------------------------------------------------ */
/* Matrix multiplication                                                     */
/* ------------------------------------------------------------------------ */

/* Single, untimed execution: C = A * B. Useful to compute a reference.
 * num_threads only applies to PCL_MODE_OPENMP. */
PCL_API int32_t pcl_matmul_compute(int32_t mode,
                                   const float* a, const float* b, float* c,
                                   int32_t m, int32_t n, int32_t k,
                                   int32_t num_threads,
                                   char* message, int32_t message_len);

/* Benchmarks one mode.
 *   c_out     : optional (may be NULL) m*n buffer receiving the last output.
 *   reference : optional (may be NULL) m*n reference output. If NULL and
 *               cfg->validate == 1, a sequential reference is computed
 *               internally (untimed).
 * The function returns result->status. A validation failure is reported as
 * PCL_ERR_VALIDATION_FAILED, timings are still filled in. */
PCL_API int32_t pcl_matmul_benchmark(int32_t mode,
                                     const float* a, const float* b,
                                     float* c_out,
                                     int32_t m, int32_t n, int32_t k,
                                     const PclBenchConfig* cfg,
                                     const float* reference,
                                     PclMatmulResult* result);

/* ------------------------------------------------------------------------ */
/* Sum reduction                                                             */
/* ------------------------------------------------------------------------ */

/* Trusted reference: compensated (Neumaier) summation. Also returns
 * sum(|x_i|), which scales the error bound. Either output may be NULL. */
PCL_API int32_t pcl_reduce_reference(const double* x, int64_t n,
                                     double* sum, double* sum_abs);

/* Single, untimed execution of the given mode; result written to *sum.
 * num_threads only applies to PCL_MODE_OPENMP. */
PCL_API int32_t pcl_reduce_compute(int32_t mode, const double* x, int64_t n,
                                   int32_t num_threads, double* sum,
                                   char* message, int32_t message_len);

/* Benchmarks one mode.
 *   reference : optional pointer to a reference sum. If NULL and
 *               cfg->validate == 1, the compensated reference is computed
 *               internally (untimed).
 *   cfg->abs_tol > 0 overrides the default tolerance; cfg->rel_tol is unused.
 * Returns result->status (PCL_ERR_VALIDATION_FAILED keeps the timings). */
PCL_API int32_t pcl_reduce_benchmark(int32_t mode, const double* x, int64_t n,
                                     const PclBenchConfig* cfg,
                                     const double* reference,
                                     PclReduceResult* result);

/* ------------------------------------------------------------------------ */
/* Histogram                                                                 */
/* ------------------------------------------------------------------------ */

/* Deterministic int32 input in [min_value, max_value] drawn from a
 * PclDistribution. Value i depends only on (seed, i). */
PCL_API int32_t pcl_hist_generate(int32_t* out, int64_t n, int32_t distribution,
                                  int32_t min_value, int32_t max_value, uint64_t seed);

/* Single, untimed histogram in the given mode.
 *   hist         : output array of spec->bins counts (required)
 *   out_of_range : optional output (may be NULL)
 * num_threads only applies to PCL_MODE_OPENMP. */
PCL_API int32_t pcl_hist_compute(int32_t mode, const int32_t* x, int64_t n,
                                 const PclHistSpec* spec, int32_t num_threads,
                                 uint64_t* hist, int64_t* out_of_range,
                                 char* message, int32_t message_len);

/* Benchmarks one mode.
 *   hist_out  : optional (may be NULL) spec->bins counts of the last run.
 *   reference : optional (may be NULL) spec->bins reference counts. If NULL
 *               and cfg->validate == 1, the sequential histogram is computed
 *               internally (untimed). The out-of-range count is always checked
 *               against the sequential count.
 *   cfg->rel_tol / abs_tol are unused (counts must match exactly).
 * Returns result->status (PCL_ERR_VALIDATION_FAILED keeps the timings). */
PCL_API int32_t pcl_hist_benchmark(int32_t mode, const int32_t* x, int64_t n,
                                   const PclHistSpec* spec, const PclBenchConfig* cfg,
                                   const uint64_t* reference, uint64_t* hist_out,
                                   PclHistResult* result);

/* ------------------------------------------------------------------------ */
/* Sorting                                                                   */
/* ------------------------------------------------------------------------ */

/* Deterministic int32 dataset following a PclSortDistribution. */
PCL_API int32_t pcl_sort_generate(int32_t* out, int64_t n, int32_t distribution, uint64_t seed);

/* Single, untimed sort: out = sorted(in). `in` and `out` may be the same
 * array. n == 0 is a valid no-op (pointers may then be NULL).
 * num_threads only applies to PCL_MODE_OPENMP. */
PCL_API int32_t pcl_sort_compute(int32_t mode, const int32_t* in, int32_t* out, int64_t n,
                                 int32_t num_threads, char* message, int32_t message_len);

/* Benchmarks one mode. `in` is never modified.
 *   reference : optional (may be NULL) sorted array of n keys. If NULL and
 *               cfg->validate == 1, std::sort of a copy is used (untimed).
 *   out       : optional (may be NULL) receives the sorted keys of the last run.
 *   cfg->rel_tol / abs_tol are unused (results must match exactly).
 * Returns result->status (PCL_ERR_VALIDATION_FAILED keeps the timings). */
PCL_API int32_t pcl_sort_benchmark(int32_t mode, const int32_t* in, int64_t n,
                                   const PclBenchConfig* cfg, const int32_t* reference,
                                   int32_t* out, PclSortResult* result);

/* ------------------------------------------------------------------------ */
/* Monte Carlo pi                                                            */
/* ------------------------------------------------------------------------ */

/* The generator itself, for independent checks: coordinates of sample
 * `index` for `seed`, and whether it is inside. Any output may be NULL. */
PCL_API int32_t pcl_mc_sample(uint64_t seed, int64_t index, uint32_t* x, uint32_t* y,
                              int32_t* inside);

/* Single, untimed count. num_threads only applies to PCL_MODE_OPENMP. */
PCL_API int32_t pcl_mc_compute(int32_t mode, const PclMcSpec* spec, int32_t num_threads,
                               int64_t* inside, char* message, int32_t message_len);

/* Benchmarks one mode.
 *   reference_inside : optional (may be NULL) expected count. If NULL and
 *                      cfg->validate == 1, the sequential count is computed
 *                      internally (untimed).
 * Returns result->status (PCL_ERR_VALIDATION_FAILED keeps the timings). */
PCL_API int32_t pcl_mc_benchmark(int32_t mode, const PclMcSpec* spec, const PclBenchConfig* cfg,
                                 const int64_t* reference_inside, PclMcResult* result);

/* ------------------------------------------------------------------------ */
/* Population fitness evaluation (Workload 6)                                */
/* ------------------------------------------------------------------------ */
/* Deterministic tables for (n_items, seed, profile, value_kind): every output
 * array must hold N*3 (cost, wlat, bad) or N (size, lam, current) elements.
 * `constants` receives the matching derive constants. */
PCL_API int32_t pcl_popeval_generate_tables(const PclPopEvalGenSpec* spec,
                                            double* cost, double* wlat, uint8_t* bad,
                                            double* size, double* lam, uint8_t* current,
                                            PclPopEvalConstants* constants,
                                            char* message, int32_t message_len);

/* Deterministic population of `population` candidates (genes: P*N bytes).
 *   kind  : PclPopEvalPopulationKind
 *   param : NEAR_CURRENT flip probability in [0, 1]; must be 0 otherwise
 *   invalid_per_candidate : 0..N distinct positions per candidate are set to
 *                           an invalid gene from {3, 7, 255}
 * Only tables->n_items and tables->current are read (current only for
 * NEAR_CURRENT). */
PCL_API int32_t pcl_popeval_generate_population(const PclPopEvalTables* tables,
                                                int32_t population, int32_t kind,
                                                double param, int32_t invalid_per_candidate,
                                                uint64_t seed, uint8_t* genes,
                                                char* message, int32_t message_len);

/* Trusted reference: sequential, Neumaier-compensated per-aggregate sums,
 * integer counts for CRIT and INVALID. out_agg: P*11 doubles. */
PCL_API int32_t pcl_popeval_reference(const PclPopEvalTables* tables, const uint8_t* genes,
                                      int32_t population, double* out_agg,
                                      char* message, int32_t message_len);

/* Single, untimed evaluation in `mode` (out_agg: P*11 doubles).
 * Arguments, limits, the spec, backend availability and memory are fully
 * validated first. A mode that is not implemented in this build returns
 * PCL_ERR_INVALID_ARGUMENT with "mode ... is not implemented yet". */
PCL_API int32_t pcl_popeval_compute(int32_t mode, const PclPopEvalTables* tables,
                                    const uint8_t* genes, const PclPopEvalSpec* spec,
                                    int32_t num_threads, double* out_agg,
                                    char* message, int32_t message_len);

/* Benchmarks one mode (reference_agg / out_agg may be NULL).
 *   cfg->validate = 1: every measured run is compared with reference_agg (or,
 *   if NULL, the internal compensated reference), bit-exactly when
 *   spec->exact_validation = 1, else within the reduction error bound;
 *   cfg->rel_tol / abs_tol are unused. out_agg receives the last measured
 *   run's aggregates. Returns result->status (VALIDATION_FAILED keeps the
 *   timings). */
PCL_API int32_t pcl_popeval_benchmark(int32_t mode, const PclPopEvalTables* tables,
                                      const uint8_t* genes, const PclPopEvalSpec* spec,
                                      const PclBenchConfig* cfg, const double* reference_agg,
                                      double* out_agg, PclPopEvalResult* result);

/* Objectives F (P*3) and constraints G (P*10) from aggregates (P*11):
 *   F0 = STORAGE + mu*MOVED      F1 = WLAT / sum_w      F2 = MOVED
 *   G0     = (STORAGE - budget) / budget          (-1 if budget = +inf)
 *   G1+k   = (GB_k - capacity[k]) / max(capacity[k], 1e-12)
 *   G4+k   = (IOPS_k - iops_limit[k]) / max(iops_limit[k], 1e-12)
 *   G7     = CRIT
 *   G8     = (MOVED - mig_budget) / max(mig_budget, 1e-9)   (-1 if +inf)
 *   G9     = INVALID
 * A candidate is feasible when every G <= 1e-9. */
PCL_API int32_t pcl_popeval_derive(const PclPopEvalConstants* constants, const double* agg,
                                   int32_t population, double* F, double* G,
                                   char* message, int32_t message_len);

/* Memory estimate for a benchmark call of `mode` (see PclPopEvalMemory).
 * Uses the spec's population and resolved defaults; num_threads <= 0 means
 * the OpenMP default. CUDA modes query the device (CUDA_UNAVAILABLE if there
 * is none). Sizes are computed with overflow-checked 64-bit arithmetic;
 * an overflow returns PCL_ERR_INVALID_ARGUMENT. */
PCL_API int32_t pcl_popeval_memory_estimate(int32_t mode, int64_t n_items,
                                            const PclPopEvalSpec* spec, int32_t num_threads,
                                            int32_t include_caller_buffers,
                                            PclPopEvalMemory* out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* PCL_API_H */
