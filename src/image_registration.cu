// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "image_registration.h"
#include "image.h"
#include "feature.h"
#include "noop.h"

#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>

// Fixed pipeline parameters (current baseline preserved).
namespace {
constexpr float HARRIS_SIGMA = 1.0f;
constexpr int   HARRIS_KSIZE = 5;
constexpr int   HARRIS_WINDOW_HALF = 3;
constexpr int   NMS_SIZE = 5;
constexpr float HARRIS_K = 0.04f;
constexpr float HARRIS_THRESHOLD_RATIO = 0.01f;
constexpr int   HARRIS_MAX_POINTS = 1000;
constexpr float MATCH_RATIO = 0.7f;
constexpr int   RANSAC_ITERATIONS = 2000;
constexpr double RANSAC_THRESHOLD = 3.0;
} // namespace

ImageRegistration::ImageRegistration(int width, int height)
    : width_(width), height_(height) {
    // Validate CUDA build/runtime by launching a no-op kernel.
    launch_noop_and_sync();

    // Grayscale buffers
    gray1_ = cv::Mat::zeros(height_, width_, CV_8UC1);
    gray2_ = cv::Mat::zeros(height_, width_, CV_8UC1);

    // Harris pipeline buffers (intermediate images)
    blurred_      = cv::Mat::zeros(height_, width_, CV_8UC1);
    Ix_           = cv::Mat::zeros(height_, width_, CV_16SC1);
    Iy_           = cv::Mat::zeros(height_, width_, CV_16SC1);
    Ixx_          = cv::Mat::zeros(height_, width_, CV_32SC1);
    Iyy_          = cv::Mat::zeros(height_, width_, CV_32SC1);
    Ixy_          = cv::Mat::zeros(height_, width_, CV_32SC1);
    integral_Ixx_ = cv::Mat::zeros(height_ + 1, width_ + 1, CV_64FC1);
    integral_Iyy_ = cv::Mat::zeros(height_ + 1, width_ + 1, CV_64FC1);
    integral_Ixy_ = cv::Mat::zeros(height_ + 1, width_ + 1, CV_64FC1);
    R_            = cv::Mat::zeros(height_, width_, CV_32FC1);

    // Warp/composite output buffers (base size)
    warped_ = cv::Mat::zeros(height_, width_, CV_8UC3);
    out_    = cv::Mat::zeros(height_, width_, CV_8UC3);
}

void ImageRegistration::process(const cv::Mat& img1, const cv::Mat& img2, cv::Mat& out, Mat3& H) {
    CV_Assert(img1.type() == CV_8UC3 && img1.cols == width_ && img1.rows == height_);
    CV_Assert(img2.type() == CV_8UC3 && img2.cols == width_ && img2.rows == height_);

    // 1. Gray conversion (in-place into pre-allocated buffers)
    gray1_ = bgr_to_gray(img1);
    gray2_ = bgr_to_gray(img2);

    // 2. Harris corner detection (flat sub-step sequence into pre-allocated buffers)
    //     blur -> sobel -> gradient products -> integral -> response map -> NMS
    //     The single set of scratch buffers is reused for both images.
    blurred_      = gaussian_blur(gray1_, HARRIS_SIGMA, HARRIS_KSIZE);
    Ix_           = compute_sobel_x(blurred_);
    Iy_           = compute_sobel_y(blurred_);
    Ixx_          = compute_gradient_product_xx(Ix_, Iy_);
    Iyy_          = compute_gradient_product_yy(Ix_, Iy_);
    Ixy_          = compute_gradient_product_xy(Ix_, Iy_);
    integral_Ixx_ = compute_integral(Ixx_);
    integral_Iyy_ = compute_integral(Iyy_);
    integral_Ixy_ = compute_integral(Ixy_);
    R_            = compute_harris_response_map(integral_Ixx_, integral_Iyy_, integral_Ixy_,
                                               HARRIS_WINDOW_HALF, HARRIS_K);
    auto keypoints1 = non_max_suppression(R_, HARRIS_THRESHOLD_RATIO, NMS_SIZE, HARRIS_MAX_POINTS);

    blurred_      = gaussian_blur(gray2_, HARRIS_SIGMA, HARRIS_KSIZE);
    Ix_           = compute_sobel_x(blurred_);
    Iy_           = compute_sobel_y(blurred_);
    Ixx_          = compute_gradient_product_xx(Ix_, Iy_);
    Iyy_          = compute_gradient_product_yy(Ix_, Iy_);
    Ixy_          = compute_gradient_product_xy(Ix_, Iy_);
    integral_Ixx_ = compute_integral(Ixx_);
    integral_Iyy_ = compute_integral(Iyy_);
    integral_Ixy_ = compute_integral(Ixy_);
    R_            = compute_harris_response_map(integral_Ixx_, integral_Iyy_, integral_Ixy_,
                                               HARRIS_WINDOW_HALF, HARRIS_K);
    auto keypoints2 = non_max_suppression(R_, HARRIS_THRESHOLD_RATIO, NMS_SIZE, HARRIS_MAX_POINTS);

    // 3. Descriptor computation (vectors created per call)
    auto desc1 = compute_descriptors(gray1_, keypoints1);
    auto desc2 = compute_descriptors(gray2_, keypoints2);

    // 4. Feature matching
    auto matches = match_descriptors(desc1, desc2, MATCH_RATIO);

    // 5. Convert matches to point correspondences
    std::vector<Point2D> pts1, pts2;
    for (const auto& m : matches) {
        pts1.push_back({static_cast<double>(desc1[m.idx1].kp.x), static_cast<double>(desc1[m.idx1].kp.y)});
        pts2.push_back({static_cast<double>(desc2[m.idx2].kp.x), static_cast<double>(desc2[m.idx2].kp.y)});
    }

    // 6. Homography estimation (RANSAC)
    H = estimate_homography_ransac(pts2, pts1, RANSAC_ITERATIONS, RANSAC_THRESHOLD);

    // 7. Warp img2 into img1 coordinate system (base size output)
    warped_ = warp_image(img1, img2, H);

    // 8. Composite base + warped (base size output)
    out = composite_image(img1, warped_);
}
