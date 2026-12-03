// popeval_cuda_timing.cuh - event-timed runs of the Workload 6 CUDA modes.
//
// Same protocol and warm-up policy as pcl::cuda_timed_runs (cuda_utils.cuh):
//   [e_start] H2D [e_h2d] kernels [e_kernel] D2H [e_stop]
// plus a hook that is called after every MEASURED run, once e_stop has
// completed and the run's output is on the host. The hook (validation of the
// run) runs outside all timed intervals.
#pragma once

#include <chrono>
#include <vector>

#include "cuda_utils.cuh"
#include "popeval_cuda.h"

namespace pcl::popeval {

template <class H2D, class Kernels, class D2H>
PclStatus popeval_timed_runs(int warmup, int reps, std::vector<GpuRunTimes>& runs,
                             std::string& error, const RunHook& hook, H2D&& h2d,
                             Kernels&& kernels, D2H&& d2h) {
    PclStatus status = PCL_OK;
    CudaEvent e_start, e_h2d, e_kernel, e_stop;
    PCL_CUDA_TRY(cudaEventCreate(&e_start.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_h2d.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_kernel.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_stop.ev));

    auto run_once = [&](bool record) -> PclStatus {
        PCL_CUDA_TRY(cudaEventRecord(e_start.ev));
        if (!cuda_check(h2d(), "host-to-device copy", error, status)) return status;
        PCL_CUDA_TRY(cudaEventRecord(e_h2d.ev));
        if (!cuda_check(kernels(), "kernel launch", error, status)) return status;
        PCL_CUDA_TRY(cudaEventRecord(e_kernel.ev));
        if (!cuda_check(d2h(), "device-to-host copy", error, status)) return status;
        PCL_CUDA_TRY(cudaEventRecord(e_stop.ev));
        PCL_CUDA_TRY(cudaEventSynchronize(e_stop.ev));   // also surfaces kernel faults
        PCL_CUDA_TRY(cudaGetLastError());
        if (!record) return PCL_OK;
        GpuRunTimes t;
        PCL_CUDA_TRY(cudaEventElapsedTime(&t.h2d_ms, e_start.ev, e_h2d.ev));
        PCL_CUDA_TRY(cudaEventElapsedTime(&t.kernel_ms, e_h2d.ev, e_kernel.ev));
        PCL_CUDA_TRY(cudaEventElapsedTime(&t.d2h_ms, e_kernel.ev, e_stop.ev));
        PCL_CUDA_TRY(cudaEventElapsedTime(&t.end_to_end_ms, e_start.ev, e_stop.ev));
        runs.push_back(t);
        return PCL_OK;
    };

    // Warm-up policy of cuda_timed_runs: at least `warmup` runs and, when
    // warmup >= 1, at least kGpuMinWarmupMs of wall time (clock ramp-up).
    const auto warm_start = std::chrono::steady_clock::now();
    for (int done = 0;; ++done) {
        const double elapsed = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - warm_start).count();
        const bool need_more = done < warmup ||
                               (warmup > 0 && elapsed < kGpuMinWarmupMs && done < kGpuMaxWarmupRuns);
        if (!need_more) break;
        if ((status = run_once(false)) != PCL_OK) return status;
    }

    runs.clear();
    runs.reserve(static_cast<std::size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        if ((status = run_once(true)) != PCL_OK) return status;
        if (hook) hook(r);
    }
    return PCL_OK;
}

// One-off timed upload (resident tables), measured with CUDA events.
template <class Upload>
PclStatus popeval_timed_upload(double& ms, std::string& error, Upload&& upload) {
    PclStatus status = PCL_OK;
    CudaEvent a, b;
    PCL_CUDA_TRY(cudaEventCreate(&a.ev));
    PCL_CUDA_TRY(cudaEventCreate(&b.ev));
    PCL_CUDA_TRY(cudaEventRecord(a.ev));
    if (!cuda_check(upload(), "table upload", error, status)) return status;
    PCL_CUDA_TRY(cudaEventRecord(b.ev));
    PCL_CUDA_TRY(cudaEventSynchronize(b.ev));
    float f = 0.0f;
    PCL_CUDA_TRY(cudaEventElapsedTime(&f, a.ev, b.ev));
    ms = f;
    return PCL_OK;
}

// Shared-memory tree sum of s[0..n) for ANY n >= 1 (block sizes are
// multiples of 32, not necessarily powers of two): first the n - p2 values
// above the largest power of two p2 <= n are folded down, then a power-of-two
// tree. s[0..n) must be written and synchronised by the caller; the result is
// in s[0] after the final barrier. Every thread of the block must call it.
__device__ __forceinline__ void block_tree_sum(double* s, unsigned tid, unsigned n) {
    unsigned p2 = 1;
    while (p2 * 2u <= n) p2 *= 2u;
    if (tid < n - p2) s[tid] += s[tid + p2];
    __syncthreads();
    for (unsigned stride = p2 / 2u; stride > 0u; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
}

}  // namespace pcl::popeval
