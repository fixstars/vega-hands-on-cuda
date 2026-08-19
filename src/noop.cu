// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file noop.cu
 * @brief Minimal CUDA no-op kernel used to validate the CUDA build/runtime.
 */

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

/**
 * @brief Empty CUDA kernel used to verify that the runtime can launch a kernel.
 */
__global__ void noop_kernel() {}

/**
 * @brief Launch the no-op kernel on the default stream and synchronize.
 *
 * Intended to be called once during initialization to confirm that the CUDA
 * runtime is functional. Throws std::runtime_error on any CUDA error.
 */
void launch_noop_and_sync() {
    noop_kernel<<<1, 1>>>();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA noop kernel failed: ") +
                                  cudaGetErrorString(err));
    }
}
