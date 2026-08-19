// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file feature.h
 * @brief Feature detection, description, and matching for image registration.
 */

#pragma once

#include <opencv2/opencv.hpp>
#include <array>
#include <vector>

/** @brief Side length of the square patch extracted around each keypoint. */
constexpr int PATCH_SIZE = 16;

/** @brief Dimensionality of the descriptor vector (PATCH_SIZE^2). */
constexpr int DESCRIPTOR_DIM = PATCH_SIZE * PATCH_SIZE;

/**
 * @brief Represents a detected corner keypoint.
 */
struct KeyPoint {
    int x;            ///< X-coordinate of the keypoint.
    int y;            ///< Y-coordinate of the keypoint.
    float response;   ///< Harris corner response value.
};

/**
 * @brief Feature descriptor consisting of a patch intensity vector.
 */
struct Descriptor {
    KeyPoint kp;                              ///< Associated keypoint.
    std::array<float, DESCRIPTOR_DIM> data;   ///< Normalized patch intensity values.

    /**
     * @brief Compute the L2 (Euclidean) distance to another descriptor.
     * @param other The descriptor to compare against.
     * @return L2 distance between this and @p other.
     */
    float l2_distance(const Descriptor& other) const;
};

/**
 * @brief Represents a matched pair of descriptors from two images.
 */
struct Match {
    int idx1;        ///< Index into the first descriptor vector.
    int idx2;        ///< Index into the second descriptor vector.
    float distance;  ///< L2 distance between matched descriptors.
};

/**
 * @brief Compute the squared horizontal gradient product (Ix * Ix).
 * @param Ix Horizontal Sobel response (CV_16SC1).
 * @param Iy Vertical Sobel response (CV_16SC1), unused here but kept for API symmetry.
 * @return CV_32SC1 image of Ix^2 values.
 */
cv::Mat compute_gradient_product_xx(const cv::Mat& Ix, const cv::Mat& Iy);

/**
 * @brief Compute the squared vertical gradient product (Iy * Iy).
 * @param Ix Horizontal Sobel response (CV_16SC1), unused here but kept for API symmetry.
 * @param Iy Vertical Sobel response (CV_16SC1).
 * @return CV_32SC1 image of Iy^2 values.
 */
cv::Mat compute_gradient_product_yy(const cv::Mat& Ix, const cv::Mat& Iy);

/**
 * @brief Compute the cross gradient product (Ix * Iy).
 * @param Ix Horizontal Sobel response (CV_16SC1).
 * @param Iy Vertical Sobel response (CV_16SC1).
 * @return CV_32SC1 image of Ix*Iy values.
 */
cv::Mat compute_gradient_product_xy(const cv::Mat& Ix, const cv::Mat& Iy);

/**
 * @brief Compute the Harris response map from integral images of gradient products.
 *
 * Each pixel holds the Harris corner response R = det(M) - k * trace(M)^2 where
 * M is the structure tensor summed over a (2*window_half+1) window obtained via
 * integral-image queries.
 *
 * @param integral_Ixx Integral image of Ix^2, size (w+1) x (h+1), CV_64FC1.
 * @param integral_Iyy Integral image of Iy^2, size (w+1) x (h+1), CV_64FC1.
 * @param integral_Ixy Integral image of Ix*Iy, size (w+1) x (h+1), CV_64FC1.
 * @param window_half  Half window size of the structure tensor summation.
 * @param k            Harris sensitivity parameter.
 * @return CV_32FC1 Harris response map, same size as the source image.
 */
cv::Mat compute_harris_response_map(const cv::Mat& integral_Ixx,
                                     const cv::Mat& integral_Iyy,
                                     const cv::Mat& integral_Ixy,
                                     int window_half, float k);

/**
 * @brief Extract corner keypoints from a Harris response map.
 *
 * Applies non-maximum suppression, keeps local maxima above
 * @p threshold_ratio * max(R), sorts them by descending response, and truncates
 * to @p max_points.
 *
 * @param R               Harris response map (CV_32FC1).
 * @param threshold_ratio Fraction of the max response used as detection threshold.
 * @param nms_size        Window size (side) for non-maximum suppression (must be odd).
 * @param max_points      Maximum number of keypoints to return.
 * @return Vector of detected keypoints sorted by descending response.
 */
std::vector<KeyPoint> non_max_suppression(const cv::Mat& R, float threshold_ratio,
                                           int nms_size, int max_points);

/**
 * @brief Compute patch-based descriptors for the given keypoints.
 * @param img       Input grayscale image.
 * @param keypoints Keypoints at which to extract descriptors.
 * @return Vector of descriptors, one per keypoint.
 */
std::vector<Descriptor> compute_descriptors(const cv::Mat& img, const std::vector<KeyPoint>& keypoints);

/**
 * @brief Match descriptors from two images using Lowe's ratio test.
 * @param desc1           Descriptors from the first image.
 * @param desc2           Descriptors from the second image.
 * @param ratio_threshold Ratio test threshold (e.g. 0.7) to reject ambiguous matches.
 * @return Vector of accepted matches.
 */
std::vector<Match> match_descriptors(const std::vector<Descriptor>& desc1, const std::vector<Descriptor>& desc2, float ratio_threshold);
