// cuda_utils.cuh - shared CUDA helpers (include only from .cu files).
//
//   * classify_cuda_error / cuda_check : map cudaError_t -> PclStatus + message
//   * PCL_CUDA_TRY                     : early-return on any failing CUDA call
//   * DeviceBuffer / CudaEvent         : RAII owners, released on every path
//   * cuda_prepare_device              : select device 0 and force context
//                                        creation (so it is never timed)
//   * cuda_check_free_memory           : refuse workloads that cannot fit
//   * cuda_timed_runs                  : warm-up + event-timed H2D/kernel/D2H
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "pcl_api.h"

namespace pcl {

inline PclStatus classify_cuda_error(cudaError_t e) {
    switch (e) {
        case cudaErrorNoDevice:
        case cudaErrorInsufficientDriver:
        case cudaErrorInitializationError:
        case cudaErrorDevicesUnavailable:
        case cudaErrorInvalidDevice:
            return PCL_ERR_CUDA_UNAVAILABLE;
        case cudaErrorMemoryAllocation:
            return PCL_ERR_OUT_OF_MEMORY;
        default:
            return PCL_ERR_CUDA_RUNTIME;
    }
}

// Returns true on success; on failure fills `error` / `status`.
inline bool cuda_check(cudaError_t e, const char* what, std::string& error, PclStatus& status) {
    if (e == cudaSuccess) return true;
    std::ostringstream os;
    os << what << " failed: " << cudaGetErrorName(e) << " (" << cudaGetErrorString(e) << ")";
    error  = os.str();
    status = classify_cuda_error(e);
    cudaGetLastError();   // reset the non-sticky error state
    return false;
}

// Requires `std::string error` and `PclStatus status` in the calling scope.
#define PCL_CUDA_TRY(call)                                                   \
    do {                                                                     \
        if (!::pcl::cuda_check((call), #call, error, status)) return status; \
    } while (0)

struct DeviceBuffer {
    void* ptr = nullptr;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    template <class T> T* as() const { return static_cast<T*>(ptr); }
    float* f() const { return static_cast<float*>(ptr); }
};

struct CudaEvent {
    cudaEvent_t ev = nullptr;
    CudaEvent() = default;
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() { if (ev) cudaEventDestroy(ev); }
};

// Minimum wall time of GPU warm-up when warm-up is requested (see below).
constexpr double kGpuMinWarmupMs   = 500.0;
constexpr int    kGpuMaxWarmupRuns = 20000;

// Times full GPU executions with CUDA events on the default stream:
//   [e_start] H2D [e_h2d] kernel(s) [e_kernel] D2H [e_stop]
// after an untimed warm-up of at least `warmup` runs (and, if warmup >= 1, at
// least kGpuMinWarmupMs of wall time).
// Each callable returns the first cudaError_t it hit (kernel callables should
// return cudaGetLastError() after their launches). Only the last `reps` runs
// are recorded in `runs`. The device result is fully copied back (e_stop is
// synchronised) before a run's timings are read.
template <class H2D, class Kernels, class D2H>
PclStatus cuda_timed_runs(int warmup, int reps, std::vector<GpuRunTimes>& runs,
                          std::string& error, H2D&& h2d, Kernels&& kernels, D2H&& d2h) {
    PclStatus status = PCL_OK;
    CudaEvent e_start, e_h2d, e_kernel, e_stop;
    PCL_CUDA_TRY(cudaEventCreate(&e_start.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_h2d.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_kernel.ev));
    PCL_CUDA_TRY(cudaEventCreate(&e_stop.ev));

    // One full execution; records its timings when `record` is true.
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

    // Warm-up (untimed). The laptop GPU idles in a low-clock P-state and needs
    // roughly 300-500 ms of continuous load to reach its boost clock; a fixed
    // number of short runs is not enough (measured: 10^8 Monte Carlo samples
    // took 9.0 ms after 2 warm-up runs but 1.7 ms once clocks had ramped up).
    // So when warm-up is requested (warmup >= 1), runs continue until BOTH
    // `warmup` runs are done AND kGpuMinWarmupMs of wall time has passed
    // (capped at kGpuMaxWarmupRuns). warmup == 0 deliberately measures cold.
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
    }
    return PCL_OK;
}

// Selects device 0 and creates the CUDA context (excluded from timings).
inline PclStatus cuda_prepare_device(std::string& error) {
    PclStatus status = PCL_OK;
    PCL_CUDA_TRY(cudaSetDevice(0));
    PCL_CUDA_TRY(cudaFree(nullptr));
    return PCL_OK;
}

// Refuses workloads that would not fit in (90% of) the free device memory.
inline PclStatus cuda_check_free_memory(std::size_t needed, std::string& error) {
    PclStatus status = PCL_OK;
    std::size_t free_b = 0, total_b = 0;
    PCL_CUDA_TRY(cudaMemGetInfo(&free_b, &total_b));
    if (needed > static_cast<std::size_t>(0.9 * static_cast<double>(free_b))) {
        std::ostringstream os;
        os << "workload needs " << needed / (1024.0 * 1024.0) << " MiB of device memory but only "
           << free_b / (1024.0 * 1024.0) << " MiB are free";
        error = os.str();
        return PCL_ERR_OUT_OF_MEMORY;
    }
    return PCL_OK;
}

}  // namespace pcl
