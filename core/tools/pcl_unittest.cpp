// pcl_unittest.cpp - unit tests of internal helpers that the public C API
// cannot reach directly: overflow-checked arithmetic, quartiles, the
// Box-Muller input range, Workload 6 spec resolution and memory formulas.
//
// Exit code: 0 = all passed, 1 = at least one failure.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "checked_math.h"
#include "common.h"
#include "popeval/popeval.h"

namespace {

int g_failures = 0;
int g_checks = 0;

void expect(bool cond, const std::string& what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void test_checked_math() {
    using pcl::checked_add;
    using pcl::checked_mul;
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    uint64_t r = 0;
    expect(checked_mul(0, max, r) && r == 0, "0 * max");
    expect(checked_mul(1ull << 32, (1ull << 32) - 1, r) && r == (1ull << 32) * ((1ull << 32) - 1),
           "2^32 * (2^32-1) fits");
    expect(!checked_mul(1ull << 32, 1ull << 32, r), "2^32 * 2^32 overflows");
    expect(!checked_mul(max / 3 + 1, 3, r), "(max/3+1) * 3 overflows");
    expect(checked_add(max - 1, 1, r) && r == max, "max-1 + 1 fits");
    expect(!checked_add(max, 1, r), "max + 1 overflows");
    expect(pcl::checked_mul_all({88, 65535, 1ull << 31}, r), "88 * 65535 * 2^31 fits");
    expect(!pcl::checked_mul_all({1ull << 40, 1ull << 30}, r), "2^40 * 2^30 overflows");
    expect(!pcl::checked_add_all({max, 0, 1}, r), "sum overflow detected");
    expect(pcl::fits_allocation(1ull << 40), "2^40 bytes is allocatable");
    expect(!pcl::fits_allocation(1ull << 63), "2^63 bytes does not fit int64");
}

void test_quartiles() {
    // NumPy: np.percentile(range(1, 9), [25, 75]) == [2.75, 6.25]
    std::vector<double> v = {8, 3, 1, 6, 2, 7, 5, 4};
    PclTimingQuartiles q = pcl::compute_quartiles(v);
    expect(q.samples == 8 && q.valid == 1, "8 samples are valid");
    expect(q.q1_ms == 2.75 && q.q3_ms == 6.25 && q.iqr_ms == 3.5, "quartiles of 1..8");
    // np.percentile([1, 2, 3, 4, 5], [25, 75]) == [2, 4]
    q = pcl::compute_quartiles({5, 4, 3, 2, 1});
    expect(q.q1_ms == 2.0 && q.q3_ms == 4.0 && q.valid == 0, "5 samples: computed, flagged invalid");
    q = pcl::compute_quartiles({});
    expect(q.samples == 0 && q.valid == 0, "no samples");
    q = pcl::compute_quartiles({7.0});
    expect(q.q1_ms == 7.0 && q.q3_ms == 7.0 && q.iqr_ms == 0.0, "single sample");
}

void test_box_muller() {
    namespace pe = pcl::popeval;
    // A hash of 0 maps to the [0, 1) uniform 0; the (0, 1] uniform must be 1.
    expect(pe::unit_closed_open(0) == 0.0, "unit_closed_open(0) == 0");
    expect(pe::unit_open_closed(0) == 1.0, "unit_open_closed(0) == 1");
    expect(pe::unit_open_closed(~0ull) > 0.0, "unit_open_closed(max) > 0");
    expect(std::isfinite(pe::box_muller(0, 0)) && pe::box_muller(0, 0) == 0.0,
           "Box-Muller with u1 hash 0 is finite (log(1) = 0)");
    expect(std::isfinite(pe::box_muller(~0ull, ~0ull)), "Box-Muller with the smallest u1 is finite");
    bool finite = true;
    for (uint64_t i = 0; i < 100000; ++i)
        finite &= std::isfinite(pe::box_muller(pe::hash3(1, 2, i), pe::hash3(1, 3, i)));
    expect(finite, "Box-Muller finite over 100000 draws");
}

void test_resolve_and_memory() {
    namespace pe = pcl::popeval;
    std::string err;
    PclPopEvalSpec in{}, out{};
    in.population = 10;
    expect(pe::resolve_spec(0, in, 1000, 0, out, err) == PCL_OK, "mode 0 defaults");
    expect(pe::resolve_spec(1, in, 1000, 0, out, err) == PCL_OK && out.omp_strategy == 1 &&
               out.omp_schedule == 1, "mode 1 defaults: population-parallel, static");
    expect(pe::resolve_spec(2, in, 1000, 16, out, err) == PCL_OK && out.cuda_block_size == 256 &&
               out.gene_bytes == 4 && out.tables == 2 && out.cand_tile == 1 && out.layout == 1 &&
               out.block_reduce == 1 && out.final_reduce == 1 && out.grid_items == 4,
           "mode 2 defaults = S0 (grid = ceil(1000/256) = 4)");
    expect(pe::resolve_spec(3, in, 1000000, 16, out, err) == PCL_OK && out.gene_bytes == 1 &&
               out.tables == 1 && out.cand_tile == 2 && out.layout == 2 && out.block_reduce == 2 &&
               out.final_reduce == 1 && out.grid_items == 64,
           "mode 3 provisional defaults (grid capped at 4 * SMs)");
    expect(pe::resolve_spec(3, in, 1000, 0, out, err) == PCL_ERR_INVALID_ARGUMENT,
           "automatic grid needs the SM count");
    in.grid_items = 7;
    expect(pe::resolve_spec(3, in, 1000, 0, out, err) == PCL_OK && out.grid_items == 7,
           "explicit grid needs no SM count");
    in = PclPopEvalSpec{};
    in.population = 10;
    for (int32_t b : {32, 64, 96, 1024}) {
        in.cuda_block_size = b;
        expect(pe::resolve_spec(3, in, 1000, 8, out, err) == PCL_OK && out.cuda_block_size == b,
               "block " + std::to_string(b) + " accepted");
    }
    for (int32_t b : {-32, 16, 33, 48, 1056}) {
        in.cuda_block_size = b;
        expect(pe::resolve_spec(3, in, 1000, 8, out, err) == PCL_ERR_INVALID_ARGUMENT,
               "block " + std::to_string(b) + " rejected");
    }

    // Formulas, and overflow detection beyond the public caps.
    PclPopEvalSpec r{};
    r.population = 3;
    r.cuda_block_size = 256; r.grid_items = 5; r.gene_bytes = 4; r.tables = 2;
    r.cand_tile = 2; r.layout = 1; r.block_reduce = 1; r.final_reduce = 1;
    PclPopEvalMemory m{};
    expect(pe::estimate_memory(3, 1000, r, 1, true, m, err) == PCL_OK, "estimate");
    expect(m.host_tables == 68000 && m.host_genes == 3000 && m.host_reference == 528 &&
               m.host_output == 264 && m.host_temp == 12000 + 72000 &&
               m.host_total == 68000 + 3000 + 528 + 264 + 12000 + 72000,
           "host bytes (temp = int32 genes + AoS staging)");
    expect(m.dev_tables == 72000 && m.dev_genes == 12000 && m.dev_partials == 88 * 5 * 2 * 2 &&
               m.dev_output == 264 && m.dev_total == 72000 + 12000 + 1760 + 264,
           "device bytes (partials use ceil(P/T)*T)");
    r.population = 65535;
    expect(pe::estimate_memory(3, int64_t{1} << 60, r, 1, true, m, err) == PCL_ERR_INVALID_ARGUMENT,
           "byte-count overflow is reported, not wrapped");

    expect(pe::host_limit(100) == 80 && pe::device_limit(100) == 90, "80% / 90% limits");
    const int64_t big = std::numeric_limits<int64_t>::max();
    expect(pe::host_limit(big) > 0 && pe::host_limit(big) < big && pe::device_limit(big) < big,
           "limits do not overflow");
}

}  // namespace

int main() {
    std::printf("pcl_unittest - internal helpers\n");
    test_checked_math();
    test_quartiles();
    test_box_muller();
    test_resolve_and_memory();
    std::printf("%d checks, %d failure(s)\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
