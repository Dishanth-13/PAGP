// api_helpers.h - small helpers shared by the extern "C" binding files.
#pragma once

#include <cstring>
#include <string>

#include "common.h"
#include "pcl_api.h"

namespace pcl::api {

inline bool is_cuda_mode(int32_t mode) {
    return mode == PCL_MODE_CUDA_BASIC || mode == PCL_MODE_CUDA_OPTIMIZED;
}

inline bool is_valid_mode(int32_t mode) {
    return mode >= PCL_MODE_SEQUENTIAL && mode <= PCL_MODE_CUDA_OPTIMIZED;
}

// Zero a result struct and mark it as "not finished" until finish() runs.
template <class Result>
void init_result(Result* r, int32_t mode) {
    std::memset(r, 0, sizeof(*r));
    r->status = PCL_ERR_INTERNAL;
    r->mode = mode;
}

template <class Result>
int32_t finish(Result* r, PclStatus s, const std::string& msg) {
    r->status = s;
    copy_message(r->message, sizeof(r->message), msg);
    return s;
}

}  // namespace pcl::api
