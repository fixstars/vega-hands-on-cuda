// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file timer.h
 * @brief Simple high-resolution timer for measuring elapsed time.
 */

#pragma once

#include <chrono>
#include <string>

/**
 * @brief A simple timer class using high-resolution clock.
 */
class Timer {
public:
    /**
     * @brief Constructs a Timer and starts it immediately.
     */
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    /**
     * @brief Resets the timer to the current time.
     */
    void reset() {
        start_ = std::chrono::high_resolution_clock::now();
    }

    /**
     * @brief Returns the elapsed time in milliseconds since construction or last reset.
     * @return Elapsed time in milliseconds.
     */
    double elapsed_ms() const {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

    /**
     * @brief Returns the elapsed time in seconds since construction or last reset.
     * @return Elapsed time in seconds.
     */
    double elapsed_sec() const {
        return elapsed_ms() / 1000.0;
    }

private:
    std::chrono::high_resolution_clock::time_point start_; ///< @brief The time point when the timer was last started or reset.
};
