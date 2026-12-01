// matrix_sequential.cpp - single-threaded reference implementation.
//
// Loop order i-p-j ("ikj"): the innermost loop walks contiguous rows of both
// B and C, giving unit-stride memory access (cache friendly and
// auto-vectorisable). The naive i-j-p order instead strides through B by n
// floats per step and is several times slower for large n.
//
// Every C[i][j] is still accumulated in increasing p order, exactly like the
// textbook definition, so this serves as the trusted reference.
#include "matrix.h"

#include <cstddef>

namespace pcl::matmul {

void multiply_sequential(const float* a, const float* b, float* c,
                         int m, int n, int k) {
    const std::size_t N = static_cast<std::size_t>(n);
    const std::size_t K = static_cast<std::size_t>(k);

    for (int i = 0; i < m; ++i) {
        float*       c_row = c + static_cast<std::size_t>(i) * N;
        const float* a_row = a + static_cast<std::size_t>(i) * K;

        for (std::size_t j = 0; j < N; ++j) c_row[j] = 0.0f;

        for (std::size_t p = 0; p < K; ++p) {
            const float  a_ip  = a_row[p];
            const float* b_row = b + p * N;
            for (std::size_t j = 0; j < N; ++j) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
}

}  // namespace pcl::matmul
