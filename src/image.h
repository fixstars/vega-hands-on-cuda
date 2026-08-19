// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file image.h
 * @brief Image processing function declarations using cv::Mat.
 */

#pragma once

#include <opencv2/opencv.hpp>

struct Mat3;

/**
 * @brief Converts a BGR image to grayscale using luminance weights.
 * @param src Input BGR image (CV_8UC3).
 * @return Grayscale image (CV_8UC1).
 */
cv::Mat bgr_to_gray(const cv::Mat& src);

/**
 * @brief Warps the source image into the base image coordinate system.
 *
 * The output has the same size as the base image. Pixels that map outside
 * the source image are left black.
 *
 * @param base Reference image determining the output size.
 * @param src Source image to warp (CV_8UC3).
 * @param H 3x3 homography matrix.
 * @return Warped BGR image (CV_8UC3), same size as base.
 */
cv::Mat warp_image(const cv::Mat& base, const cv::Mat& src, const Mat3& H);

/**
 * @brief Composites the warped image onto the base image as a red-cyan anaglyph.
 *
 * The base image is encoded into the red channel and the warped image into
 * the green+blue channels. Both images must have the same size. Aligned
 * regions collapse to grey/white; misalignment produces colored fringes,
 * making this a useful visualization for registration quality.
 *
 * @param base Base (background) image (CV_8UC3).
 * @param warped Warped image to overlay (CV_8UC3), same size as base.
 * @return Anaglyph BGR image (CV_8UC3).
 */
cv::Mat composite_image(const cv::Mat& base, const cv::Mat& warped);

/**
 * @brief Applies Gaussian blur to a grayscale image.
 * @param src Input grayscale image (CV_8UC1).
 * @param sigma Standard deviation of the Gaussian kernel.
 * @param ksize Kernel size (must be odd).
 * @return Blurred grayscale image (CV_8UC1).
 */
cv::Mat gaussian_blur(const cv::Mat& src, float sigma, int ksize);

/**
 * @brief Computes the horizontal Sobel derivative of a grayscale image.
 * @param src Input grayscale image (CV_8UC1).
 * @return Sobel-x response as CV_16SC1 image.
 */
cv::Mat compute_sobel_x(const cv::Mat& src);

/**
 * @brief Computes the vertical Sobel derivative of a grayscale image.
 * @param src Input grayscale image (CV_8UC1).
 * @return Sobel-y response as CV_16SC1 image.
 */
cv::Mat compute_sobel_y(const cv::Mat& src);

/**
 * @brief Computes the integral (summed-area) image.
 * @param src Input CV_32SC1 image.
 * @return Integral image with CV_64FC1 accumulators, size (w+1) x (h+1).
 */
cv::Mat compute_integral(const cv::Mat& src);
