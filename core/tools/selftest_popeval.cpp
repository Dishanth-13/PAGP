// selftest_popeval.cpp - Workload 6 (population fitness evaluation), Phase 1.
//
// Uses only the public C API: generators (determinism, value ranges,
// rejections), the reference against an independent int64 computation on
// exact-integer tables, derive on a hand-computed case, input / spec
// validation, the memory estimate, the ABI layout probe and build info.
#include "pcl_api.h"
#include "selftest_common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace selftest;

namespace {

struct Tables {
    int64_t n = 0;
    std::vector<double> cost, wlat, size, lam;
    std::vector<uint8_t> bad, current;
    PclPopEvalConstants c{};

    explicit Tables(int64_t n_items) : n(n_items), cost(3 * n), wlat(3 * n), size(n), lam(n),
                                       bad(3 * n), current(n) {}
    PclPopEvalTables view() const {
        return PclPopEvalTables{n, cost.data(), wlat.data(), bad.data(), size.data(), lam.data(),
                                current.data()};
    }
};

PclPopEvalGenSpec gen_spec(int64_t n, uint64_t seed, int32_t kind, int32_t profile = 0) {
    PclPopEvalGenSpec g{};
    g.n_items = n;
    g.seed = seed;
    g.profile = profile;
    g.value_kind = kind;
    g.budget_phi = 0.05;
    g.mig_frac = 0.02;
    return g;
}

int32_t generate(const PclPopEvalGenSpec& g, Tables& t) {
    return pcl_popeval_generate_tables(&g, t.cost.data(), t.wlat.data(), t.bad.data(), t.size.data(),
                                       t.lam.data(), t.current.data(), &t.c, nullptr, 0);
}

// Execution modes implemented so far.
bool implemented(int mode) { return mode >= PCL_MODE_SEQUENTIAL && mode <= PCL_MODE_CUDA_OPTIMIZED; }

// A call that passed every check runs (OK), or the mode is not implemented yet.
bool accepted(int mode, int32_t st, const char* msg) {
    if (implemented(mode)) return st == PCL_OK;
    return st == PCL_ERR_INVALID_ARGUMENT && std::strstr(msg, "not implemented") != nullptr;
}

bool same(const Tables& a, const Tables& b) {
    return a.cost == b.cost && a.wlat == b.wlat && a.bad == b.bad && a.size == b.size &&
           a.lam == b.lam && a.current == b.current &&
           std::memcmp(&a.c, &b.c, sizeof(a.c)) == 0;
}

void check_generators(const Options& o) {
    std::printf("  generators\n");
    for (int kind = 0; kind <= 1; ++kind) {
        for (int profile = 0; profile <= 1; ++profile) {
            Tables a(4099), b(4099), c(4099);
            expect(generate(gen_spec(4099, o.seed, kind, profile), a) == PCL_OK, "generate tables");
            expect(generate(gen_spec(4099, o.seed, kind, profile), b) == PCL_OK, "generate tables again");
            expect(generate(gen_spec(4099, o.seed + 1, kind, profile), c) == PCL_OK, "generate other seed");
            expect(same(a, b), "same seed -> identical tables (kind " + std::to_string(kind) + ")");
            expect(!same(a, c), "different seed -> different tables");
            const PclPopEvalTables v = a.view();
            char msg[256] = {};
            std::vector<double> agg(11);
            std::vector<uint8_t> g(4099, 0);
            expect(pcl_popeval_reference(&v, g.data(), 1, agg.data(), msg, 256) == PCL_OK,
                   std::string("generated tables pass validation: ") + msg);
        }
    }
    // Exact-integer ranges and distinct tier values.
    Tables e(100003);
    expect(generate(gen_spec(100003, o.seed, PCL_POPEVAL_VALUES_EXACT), e) == PCL_OK, "exact tables");
    bool ranges = true, distinct = true;
    for (int64_t i = 0; i < e.n; ++i) {
        for (int k = 0; k < 3; ++k) {
            const double cv = e.cost[3 * i + k], wv = e.wlat[3 * i + k];
            ranges &= cv >= 1 && cv <= PCL_POPEVAL_EXACT_MAX_TABLE && std::floor(cv) == cv;
            ranges &= wv >= 1 && wv <= PCL_POPEVAL_EXACT_MAX_TABLE && std::floor(wv) == wv;
        }
        distinct &= e.cost[3 * i] != e.cost[3 * i + 1] && e.cost[3 * i] != e.cost[3 * i + 2] &&
                    e.cost[3 * i + 1] != e.cost[3 * i + 2];
        distinct &= e.wlat[3 * i] != e.wlat[3 * i + 1] && e.wlat[3 * i] != e.wlat[3 * i + 2] &&
                    e.wlat[3 * i + 1] != e.wlat[3 * i + 2];
        ranges &= e.size[i] >= 1 && e.size[i] <= PCL_POPEVAL_EXACT_MAX_SIZE && std::floor(e.size[i]) == e.size[i];
        ranges &= e.lam[i] >= 1 && e.lam[i] <= PCL_POPEVAL_EXACT_MAX_SIZE && std::floor(e.lam[i]) == e.lam[i];
    }
    expect(ranges, "exact tables: integer values in range");
    expect(distinct, "exact tables: three distinct values per item");

    // Generator rejections.
    Tables t(8);
    auto rejects = [&](PclPopEvalGenSpec g, const char* what) {
        expect(generate(g, t) == PCL_ERR_INVALID_ARGUMENT, std::string("generator rejects ") + what);
    };
    PclPopEvalGenSpec g = gen_spec(8, 1, 0);
    g.n_items = 0;                     rejects(g, "n_items = 0");
    g = gen_spec(8, 1, 0); g.n_items = PCL_POPEVAL_MAX_ITEMS + 1; rejects(g, "n_items > 2^31-1");
    g = gen_spec(8, 1, 0); g.profile = 2;                       rejects(g, "profile 2");
    g = gen_spec(8, 1, 0); g.value_kind = 2;                    rejects(g, "value_kind 2");
    g = gen_spec(8, 1, 0); g.budget_phi = -0.1;                 rejects(g, "budget_phi < 0");
    g = gen_spec(8, 1, 0); g.budget_phi = std::nan("");         rejects(g, "budget_phi NaN");
    g = gen_spec(8, 1, 0); g.mig_frac = std::numeric_limits<double>::infinity(); rejects(g, "mig_frac inf");
    g = gen_spec(8, 1, 0); g.reserved[2] = 1;                   rejects(g, "reserved != 0");
    g = gen_spec(8, 1, 0);
    expect(pcl_popeval_generate_tables(&g, nullptr, t.wlat.data(), t.bad.data(), t.size.data(),
                                       t.lam.data(), t.current.data(), &t.c, nullptr, 0) ==
               PCL_ERR_INVALID_ARGUMENT, "generator rejects a null output");
}

void check_population(const Options& o) {
    std::printf("  populations\n");
    Tables t(1000);
    generate(gen_spec(1000, o.seed, PCL_POPEVAL_VALUES_EXACT), t);
    const PclPopEvalTables v = t.view();
    const int32_t P = 9;
    std::vector<uint8_t> a(P * 1000), b(P * 1000);
    for (int kind = 0; kind <= 2; ++kind) {
        const double param = kind == PCL_POPEVAL_POP_NEAR_CURRENT ? 0.25 : 0.0;
        expect(pcl_popeval_generate_population(&v, P, kind, param, 3, o.seed, a.data(), nullptr, 0) == PCL_OK,
               "generate population kind " + std::to_string(kind));
        pcl_popeval_generate_population(&v, P, kind, param, 3, o.seed, b.data(), nullptr, 0);
        expect(a == b, "same seed -> identical population (kind " + std::to_string(kind) + ")");
        bool three_invalid = true;
        for (int32_t p = 0; p < P; ++p) {
            int bad = 0;
            for (int i = 0; i < 1000; ++i) bad += a[p * 1000 + i] >= 3;
            three_invalid &= bad == 3;
        }
        expect(three_invalid, "exactly invalid_per_candidate invalid genes per candidate");
    }
    // NEAR_CURRENT with p = 0 copies current, with p = 1 never does.
    pcl_popeval_generate_population(&v, 2, PCL_POPEVAL_POP_NEAR_CURRENT, 0.0, 0, 7, a.data(), nullptr, 0);
    bool copy = true;
    for (int i = 0; i < 1000; ++i) copy &= a[i] == t.current[i] && a[1000 + i] == t.current[i];
    expect(copy, "NEAR_CURRENT with p = 0 equals current");
    pcl_popeval_generate_population(&v, 2, PCL_POPEVAL_POP_NEAR_CURRENT, 1.0, 0, 7, a.data(), nullptr, 0);
    bool flipped = true;
    for (int i = 0; i < 2000; ++i) flipped &= a[i] != t.current[i % 1000] && a[i] < 3;
    expect(flipped, "NEAR_CURRENT with p = 1 always moves to another valid tier");

    auto rejects = [&](int32_t pop, int32_t kind, double param, int32_t inv, const char* what) {
        expect(pcl_popeval_generate_population(&v, pop, kind, param, inv, 1, a.data(), nullptr, 0) ==
                   PCL_ERR_INVALID_ARGUMENT, std::string("population rejects ") + what);
    };
    rejects(-1, 0, 0.0, 0, "P < 0");
    rejects(65536, 0, 0.0, 0, "P > 65535");
    rejects(1, 3, 0.0, 0, "unknown kind");
    rejects(1, PCL_POPEVAL_POP_NEAR_CURRENT, 1.5, 0, "flip probability > 1");
    rejects(1, PCL_POPEVAL_POP_UNIFORM, 0.5, 0, "param != 0 for UNIFORM");
    rejects(1, 0, 0.0, 1001, "invalid_per_candidate > N");
    // P * N cap: 3 * (2^30) > 2^31 - 1 (only n_items is read for UNIFORM).
    PclPopEvalTables big = v;
    big.n_items = 1ll << 30;
    expect(pcl_popeval_generate_population(&big, 3, 0, 0.0, 0, 1, a.data(), nullptr, 0) ==
               PCL_ERR_INVALID_ARGUMENT, "population rejects P * N > 2^31-1");
    expect(pcl_popeval_generate_population(&v, 0, 0, 0.0, 0, 1, nullptr, nullptr, 0) == PCL_OK,
           "P = 0 is valid");
}

// Independent int64 evaluation on exact-integer tables.
void int_reference(const Tables& t, const std::vector<uint8_t>& g, int32_t P, std::vector<long long>& out) {
    out.assign(static_cast<size_t>(P) * 11, 0);
    for (int32_t p = 0; p < P; ++p) {
        long long* o = &out[static_cast<size_t>(p) * 11];
        for (int64_t i = 0; i < t.n; ++i) {
            const int x = g[p * t.n + i];
            if (x >= 3) { ++o[10]; continue; }
            o[0] += static_cast<long long>(t.cost[3 * i + x]);
            o[1] += static_cast<long long>(t.wlat[3 * i + x]);
            if (x != t.current[i]) o[2] += static_cast<long long>(t.size[i]);
            o[3 + x] += static_cast<long long>(t.size[i]);
            o[6 + x] += static_cast<long long>(t.lam[i]);
            o[9] += t.bad[3 * i + x];
        }
    }
}

void check_reference(const Options& o) {
    std::printf("  reference vs independent int64 evaluation (exact tables)\n");
    for (int64_t n : {1ll, 31ll, 33ll, 257ll, 4099ll}) {
        Tables t(n);
        generate(gen_spec(n, o.seed, PCL_POPEVAL_VALUES_EXACT), t);
        const PclPopEvalTables v = t.view();
        const int32_t P = 7;
        std::vector<uint8_t> g(static_cast<size_t>(P) * n);
        pcl_popeval_generate_population(&v, P, 0, 0.0, n > 3 ? 2 : 0, o.seed + 5, g.data(), nullptr, 0);
        std::vector<double> agg(static_cast<size_t>(P) * 11);
        expect(pcl_popeval_reference(&v, g.data(), P, agg.data(), nullptr, 0) == PCL_OK, "reference");
        std::vector<long long> ref;
        int_reference(t, g, P, ref);
        bool equal = true;
        for (size_t j = 0; j < agg.size(); ++j) equal &= agg[j] == static_cast<double>(ref[j]);
        expect(equal, "reference == int64 evaluation, bit-exact (N = " + std::to_string(n) + ")");
    }
}

// One execution configuration of a mode (spec fields; 0 = mode default).
struct ModeConfig {
    int32_t mode;
    PclPopEvalSpec spec;   // population is filled in per call
    int32_t threads;
    std::string label;
};

std::vector<ModeConfig> mode_configs() {
    std::vector<ModeConfig> v;
    v.push_back({PCL_MODE_SEQUENTIAL, PclPopEvalSpec{}, 0, "sequential"});
    for (int strategy : {1, 2})
        for (int schedule : {1, 2})
            for (int threads : {1, 3, 16}) {
                PclPopEvalSpec s{};
                s.omp_strategy = strategy;
                s.omp_schedule = schedule;
                v.push_back({PCL_MODE_OPENMP, s, threads,
                             std::string("openmp ") + (strategy == 1 ? "population" : "item") + "-parallel " +
                                 (schedule == 1 ? "static" : "dynamic") + " x" + std::to_string(threads)});
            }
    for (int block : {32, 96, 160, 256, 1024})
        for (int grid : {0, 1, 7}) {
            PclPopEvalSpec s{};
            s.cuda_block_size = block;
            s.grid_items = grid;
            v.push_back({PCL_MODE_CUDA_BASIC, s, 0,
                         "cuda basic block " + std::to_string(block) + " grid " + std::to_string(grid)});
        }
    // Mode 3: every switch value, each tile with both layouts / gene widths /
    // block reductions / final reductions / table modes.
    for (int tile : {1, 2, 4, 8})
        for (int layout : {1, 2})
            for (int gene : {1, 4})
                for (int br : {1, 2})
                    for (int fr : {1, 2})
                        for (int tables : {1, 2}) {
                            PclPopEvalSpec s{};
                            s.cand_tile = tile; s.layout = layout; s.gene_bytes = gene;
                            s.block_reduce = br; s.final_reduce = fr; s.tables = tables;
                            s.cuda_block_size = (tile + layout + gene + br) % 2 ? 96 : 256;
                            v.push_back({PCL_MODE_CUDA_OPTIMIZED, s, 0,
                                         "cuda opt T" + std::to_string(tile) + (layout == 1 ? " AoS" : " SoA") +
                                             " g" + std::to_string(gene) + (br == 1 ? " tree" : " shuffle") +
                                             (fr == 1 ? " two-stage" : " atomics") +
                                             (tables == 1 ? " resident" : " re-upload") + " block " +
                                             std::to_string(s.cuda_block_size)});
                        }
    return v;
}

void check_modes(const Options& o, bool cuda_ok) {
    std::printf("  execution modes vs independent int64 evaluation (exact tables, bit-exact)\n");
    const std::vector<ModeConfig> cfgs = mode_configs();
    for (int64_t n : {1ll, 31ll, 33ll, 257ll, 4099ll, 100003ll}) {
        Tables t(n);
        generate(gen_spec(n, o.seed, PCL_POPEVAL_VALUES_EXACT), t);
        const PclPopEvalTables v = t.view();
        const int32_t P = 7;
        std::vector<uint8_t> g(static_cast<size_t>(P) * n);
        pcl_popeval_generate_population(&v, P, 0, 0.0, n > 3 ? 2 : 0, o.seed + 9, g.data(), nullptr, 0);
        for (int64_t i = 0; i < n; ++i) g[static_cast<size_t>(6 * n + i)] = 7;   // all-invalid candidate
        std::vector<long long> ref;
        int_reference(t, g, P, ref);
        for (const ModeConfig& c : cfgs) {
            if (!implemented(c.mode) || (c.mode >= 2 && !cuda_ok)) continue;
            PclPopEvalSpec s = c.spec;
            s.population = P;
            s.exact_validation = 1;
            std::vector<double> out(static_cast<size_t>(P) * 11, -1.0);
            char msg[256] = {0};
            const int32_t st = pcl_popeval_compute(c.mode, &v, g.data(), &s, c.threads, out.data(), msg, 256);
            bool equal = st == PCL_OK;
            for (size_t j = 0; equal && j < out.size(); ++j) equal = out[j] == static_cast<double>(ref[j]);
            expect(equal, c.label + ", N = " + std::to_string(n) + (st == PCL_OK ? "" : std::string(": ") + msg));
        }
    }
    std::printf("  execution modes: benchmark on realistic tables (error bound, every run validated)\n");
    Tables r(100003);
    generate(gen_spec(100003, o.seed, PCL_POPEVAL_VALUES_REALISTIC, 1), r);
    const PclPopEvalTables rv = r.view();
    const int32_t P = 9;
    std::vector<uint8_t> g(static_cast<size_t>(P) * 100003);
    pcl_popeval_generate_population(&rv, P, 0, 0.0, 3, o.seed + 1, g.data(), nullptr, 0);
    for (const ModeConfig& c : cfgs) {
        if (!implemented(c.mode) || (c.mode >= 2 && !cuda_ok)) continue;
        PclPopEvalSpec s = c.spec;
        s.population = P;
        PclBenchConfig cfg{};
        cfg.repetitions = 3;
        cfg.warmup_runs = 0;   // correctness only (GPU warm-up alone takes >= 500 ms)
        cfg.num_threads = c.threads;
        cfg.validate = 1;
        PclPopEvalResult res{};
        pcl_popeval_benchmark(c.mode, &rv, g.data(), &s, &cfg, nullptr, nullptr, &res);
        expect(res.status == PCL_OK && res.valid == 1 && res.validated_runs == 3 &&
                   res.max_error_ratio <= 1.0,
               c.label + " realistic benchmark: " + res.message);
    }
}

void check_derive() {
    std::printf("  derive (hand-computed case)\n");
    PclPopEvalConstants c{};
    c.budget = 100.0; c.mig_budget = 10.0; c.mu = 0.5; c.sum_w = 4.0;
    c.capacity[0] = 5; c.capacity[1] = 10; c.capacity[2] = 20;
    c.iops_limit[0] = 8; c.iops_limit[1] = 16; c.iops_limit[2] = 32;
    const double agg[11] = {120, 8, 4, 6, 10, 10, 4, 16, 64, 2, 1};
    double F[3], G[10];
    expect(pcl_popeval_derive(&c, agg, 1, F, G, nullptr, 0) == PCL_OK, "derive");
    const double eF[3] = {122, 2, 4};
    const double eG[10] = {0.2, 0.2, 0.0, -0.5, -0.5, 0.0, 1.0, 2, -0.6, 1};
    bool ok = true;
    for (int j = 0; j < 3; ++j) ok &= std::fabs(F[j] - eF[j]) <= 1e-15 * std::fabs(eF[j]);
    for (int j = 0; j < 10; ++j) ok &= std::fabs(G[j] - eG[j]) <= 1e-15 * (std::fabs(eG[j]) + 1);
    expect(ok, "derive matches the hand-computed F and G");
    c.budget = std::numeric_limits<double>::infinity();
    c.mig_budget = std::numeric_limits<double>::infinity();
    pcl_popeval_derive(&c, agg, 1, F, G, nullptr, 0);
    expect(G[0] == -1.0 && G[8] == -1.0, "unconstrained budgets give G = -1");

    auto rejects = [&](PclPopEvalConstants k, const char* what) {
        expect(pcl_popeval_derive(&k, agg, 1, F, G, nullptr, 0) == PCL_ERR_INVALID_ARGUMENT,
               std::string("derive rejects ") + what);
    };
    PclPopEvalConstants k = c; k.budget = 0;                 rejects(k, "budget = 0");
    k = c; k.budget = std::nan("");                          rejects(k, "budget NaN");
    k = c; k.mig_budget = -1;                                rejects(k, "mig_budget < 0");
    k = c; k.sum_w = 0;                                      rejects(k, "sum_w = 0");
    k = c; k.mu = std::numeric_limits<double>::infinity();   rejects(k, "mu inf");
    k = c; k.capacity[1] = 0;                                rejects(k, "capacity = 0");
    k = c; k.iops_limit[2] = std::nan("");                   rejects(k, "iops_limit NaN");
}

void check_validation(const Options& o, bool cuda_ok) {
    std::printf("  input / spec validation and backend checks\n");
    Tables t(64);
    generate(gen_spec(64, o.seed, PCL_POPEVAL_VALUES_EXACT), t);
    std::vector<uint8_t> g(64 * 4, 0);
    std::vector<double> out(4 * 11);
    auto ref_status = [&](Tables& x) {
        const PclPopEvalTables v = x.view();
        return pcl_popeval_reference(&v, g.data(), 1, out.data(), nullptr, 0);
    };
    Tables x = t; x.cost[5] = std::nan("");     expect(ref_status(x) == PCL_ERR_INVALID_ARGUMENT, "rejects NaN cost");
    x = t; x.wlat[0] = -1;                      expect(ref_status(x) == PCL_ERR_INVALID_ARGUMENT, "rejects negative wlat");
    x = t; x.size[3] = std::numeric_limits<double>::infinity(); expect(ref_status(x) == PCL_ERR_INVALID_ARGUMENT, "rejects inf size");
    x = t; x.bad[7] = 2;                        expect(ref_status(x) == PCL_ERR_INVALID_ARGUMENT, "rejects bad = 2");
    x = t; x.current[9] = 3;                    expect(ref_status(x) == PCL_ERR_INVALID_ARGUMENT, "rejects current = 3");

    const PclPopEvalTables v = t.view();
    char msg[256];
    auto compute = [&](int32_t mode, PclPopEvalSpec s, const PclPopEvalTables* tv = nullptr) {
        msg[0] = '\0';
        return pcl_popeval_compute(mode, tv ? tv : &v, g.data(), &s, 0, out.data(), msg, 256);
    };
    PclPopEvalSpec s{};
    s.population = 4;
    for (int mode = 0; mode <= 3; ++mode) {
        const int32_t st = compute(mode, s);
        if (mode >= 2 && !cuda_ok)
            expect(st == PCL_ERR_CUDA_UNAVAILABLE, "CUDA mode without a device -> CUDA_UNAVAILABLE");
        else
            expect(accepted(mode, st, msg),
                   "mode " + std::to_string(mode) + " validates, then runs (or reports not implemented)");
    }
    PclPopEvalSpec e{};   // P = 0: OK after validation / availability checks
    for (int mode = 0; mode <= 3; ++mode) {
        const int32_t st = compute(mode, e);
        expect(st == ((mode >= 2 && !cuda_ok) ? PCL_ERR_CUDA_UNAVAILABLE : PCL_OK),
               "P = 0 in mode " + std::to_string(mode));
    }
    PclPopEvalSpec bad = s; bad.cuda_block_size = 256;
    expect(compute(0, bad) == PCL_ERR_INVALID_ARGUMENT, "mode 0 rejects CUDA fields");
    bad = s; bad.omp_strategy = 3;
    expect(compute(1, bad) == PCL_ERR_INVALID_ARGUMENT, "mode 1 rejects omp_strategy 3");
    bad = s; bad.reserved[0] = 1;
    expect(compute(0, bad) == PCL_ERR_INVALID_ARGUMENT, "rejects reserved != 0");
    bad = s; bad.population = 65536;
    expect(compute(0, bad) == PCL_ERR_INVALID_ARGUMENT, "rejects P > 65535");
    if (cuda_ok) {
        bad = s; bad.gene_bytes = 1;
        expect(compute(2, bad) == PCL_ERR_INVALID_ARGUMENT, "mode 2 rejects non-S0 gene_bytes");
        bad = s; bad.cuda_block_size = 96;
        expect(accepted(3, compute(3, bad), msg),
               "block size 96 (multiple of 32, not a power of two) is accepted");
        bad = s; bad.cuda_block_size = 48;
        expect(compute(3, bad) == PCL_ERR_INVALID_ARGUMENT && !std::strstr(msg, "not implemented"),
               "block size 48 is rejected");
        bad = s; bad.cand_tile = 3;
        expect(compute(3, bad) == PCL_ERR_INVALID_ARGUMENT && !std::strstr(msg, "not implemented"),
               "cand_tile 3 is rejected");
    }
    // Exact validation needs qualifying tables.
    PclPopEvalSpec ex = s; ex.exact_validation = 1;
    expect(accepted(0, compute(0, ex), msg), "exact tables qualify for exact validation");
    Tables r(64);
    generate(gen_spec(64, o.seed, PCL_POPEVAL_VALUES_REALISTIC), r);
    const PclPopEvalTables rv = r.view();
    expect(compute(0, ex, &rv) == PCL_ERR_INVALID_ARGUMENT && std::strstr(msg, "integer") != nullptr,
           "realistic tables are rejected for exact validation");

    // Benchmark: config checks and the resolved spec of an empty population.
    PclBenchConfig cfg{};
    cfg.repetitions = 3;
    PclPopEvalResult res{};
    expect(pcl_popeval_benchmark(1, &v, g.data(), &e, &cfg, nullptr, nullptr, &res) == PCL_OK &&
               res.resolved.omp_strategy == 1 && res.resolved.omp_schedule == 1 &&
               res.compute.samples == 0, "benchmark P = 0: OK, resolved defaults, no samples");
    cfg.repetitions = 0;
    expect(pcl_popeval_benchmark(0, &v, g.data(), &e, &cfg, nullptr, nullptr, &res) ==
               PCL_ERR_INVALID_ARGUMENT, "benchmark rejects repetitions = 0");
}

void check_memory(bool cuda_ok) {
    std::printf("  memory estimate\n");
    PclPopEvalSpec s{};
    s.population = 7;
    PclPopEvalMemory m{};
    expect(pcl_popeval_memory_estimate(0, 100, &s, 0, 1, &m) == PCL_OK, "estimate mode 0");
    expect(m.host_tables == 6800 && m.host_genes == 700 && m.host_reference == 2 * 88 * 7 &&
               m.host_output == 88 * 7 && m.host_temp == 0 &&
               m.host_total == 6800 + 700 + 2 * 88 * 7 + 88 * 7 && m.dev_total == 0 &&
               m.dev_available == -1 && m.device_ok == 1 && m.host_available > 0,
           "mode 0 byte counts");
    expect(pcl_popeval_memory_estimate(0, 100, &s, 0, 0, &m) == PCL_OK && m.host_tables == 0 &&
               m.host_genes == 0, "caller buffers excluded on request");
    PclPopEvalSpec item = s; item.omp_strategy = 2;
    expect(pcl_popeval_memory_estimate(1, 100, &item, 4, 0, &m) == PCL_OK && m.host_temp == 88 * 4 * 7,
           "item-parallel partials 88*T*P");
    PclPopEvalSpec big = s; big.population = 65535;
    expect(pcl_popeval_memory_estimate(0, 1ll << 20, &big, 0, 0, &m) == PCL_ERR_INVALID_ARGUMENT,
           "estimate rejects P * N > 2^31-1");
    if (cuda_ok) {
        PclPopEvalSpec c = s;
        c.grid_items = 10;
        expect(pcl_popeval_memory_estimate(2, 100, &c, 0, 0, &m) == PCL_OK, "estimate mode 2");
        expect(m.host_temp == 4 * 7 * 100 + 72 * 100 && m.dev_tables == 7200 && m.dev_genes == 4 * 700 &&
                   m.dev_partials == 88 * 10 * 7 && m.dev_output == 88 * 7 && m.dev_available > 0,
               "mode 2 (S0) byte counts");
        c.cand_tile = 4; c.layout = 2; c.gene_bytes = 1; c.final_reduce = 2;
        expect(pcl_popeval_memory_estimate(3, 100, &c, 0, 0, &m) == PCL_OK && m.dev_tables == 6800 &&
                   m.dev_genes == 700 && m.dev_partials == 0 && m.host_temp == 0,
               "mode 3 SoA / 1-byte genes / atomics byte counts");
    } else {
        expect(pcl_popeval_memory_estimate(2, 100, &s, 0, 0, &m) == PCL_ERR_CUDA_UNAVAILABLE,
               "CUDA estimate without a device -> CUDA_UNAVAILABLE");
    }
}

void check_layout_and_build() {
    std::printf("  ABI layout probe and build info\n");
    PclFieldLayout f{};
    for (int32_t id = 0; id <= 18; ++id) {
        expect(pcl_struct_field_offset(id, 0, &f) == PCL_OK && f.struct_size == pcl_struct_size(id) &&
                   f.field_count > 0, "layout of struct " + std::to_string(id));
        expect(pcl_struct_field_offset(id, f.field_count, &f) == PCL_ERR_INVALID_ARGUMENT &&
                   f.struct_size == pcl_struct_size(id), "out-of-range field of struct " + std::to_string(id));
    }
    expect(pcl_struct_field_offset(19, 0, &f) == PCL_ERR_INVALID_ARGUMENT, "unknown struct id");
    PclBuildInfo b{};
    expect(pcl_build_info(&b) == PCL_OK && b.api_version == PCL_API_VERSION && b.cuda_arch == 86 &&
               b.cuda_enabled == 1 && b.build_type[0] != '\0', "build info");
    std::printf("    build: %s, MSVC %d, nvcc %d.%d, sm_%d, OpenMP %d\n", b.build_type, b.msvc_full_ver,
                b.nvcc_major, b.nvcc_minor, b.cuda_arch, b.openmp_version);
}

}  // namespace

namespace selftest {

void run_popeval_correctness(const Options& o, bool cuda_ok) {
    std::printf("\n=== Workload 6: population fitness evaluation ===\n");
    const int before = failures();
    check_generators(o);
    check_population(o);
    check_reference(o);
    check_modes(o, cuda_ok);
    check_derive();
    check_validation(o, cuda_ok);
    check_memory(cuda_ok);
    check_layout_and_build();
    std::printf("  %s\n", failures() == before ? "PASS" : "FAIL");
}

}  // namespace selftest
