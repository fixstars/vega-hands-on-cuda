// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file noop.h
 * @brief Declaration of the CUDA no-op validation helper.
 */

#pragma once

/**
 * @brief Launch a no-op CUDA kernel on the default stream and synchronize.
 *
 * Throws std::runtime_error on any CUDA error.
 */
void launch_noop_and_sync();
