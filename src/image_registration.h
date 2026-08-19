// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file image_registration.h
 * @brief ImageRegistration class performing feature-based image alignment.
 */

#pragma once

#include "transform.h"
#include <opencv2/opencv.hpp>

/**
 * @brief Registers a pair of images via Harris corners, descriptor matching,
 *        RANSAC homography estimation, warping and compositing.
 *
 * Intermediate image buffers are pre-allocated in the constructor and reused
 * across process() calls to avoid per-frame reallocation. The instance is
 * not thread-safe; call process() from a single thread.
 */
class ImageRegistration {
public:
    /**
     * @brief Construct with the fixed processing resolution.
     *
     * All input frames passed to process() must match this resolution.
     * Image buffers are pre-allocated here and reused for every frame.
     */
    ImageRegistration(int width, int height);

    /**
     * @brief Run the full registration pipeline on one frame pair.
     *
     * Pipeline: Gray -> Harris -> Descriptor -> Match -> Homography -> Warp -> Composite
     *
     * @param img1 Base image (CV_8UC3), size must match the constructor size.
     * @param img2 Source image to register onto img1 (CV_8UC3), same size.
     * @param out Output composite image (CV_8UC3), same size as img1.
     * @param H   Estimated 3x3 homography from img2 to img1 coordinates.
     */
    void process(const cv::Mat& img1, const cv::Mat& img2, cv::Mat& out, Mat3& H);

private:
    int width_;
    int height_;

    // Grayscale buffers
    cv::Mat gray1_;
    cv::Mat gray2_;

    // Harris pipeline buffers
    cv::Mat blurred_;
    cv::Mat Ix_;
    cv::Mat Iy_;
    cv::Mat Ixx_;
    cv::Mat Iyy_;
    cv::Mat Ixy_;
    cv::Mat integral_Ixx_;
    cv::Mat integral_Iyy_;
    cv::Mat integral_Ixy_;
    cv::Mat R_;

    // Warp/composite output buffer
    cv::Mat warped_;
    cv::Mat out_;
};
