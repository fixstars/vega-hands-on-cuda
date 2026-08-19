// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "feature.h"
#include "image.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>

static double integral_query(const cv::Mat& integral, int cx, int cy, int half, int w, int h) {
    int x1 = std::max(cx - half, 0);
    int y1 = std::max(cy - half, 0);
    int x2 = std::min(cx + half, w - 1);
    int y2 = std::min(cy + half, h - 1);
    return integral.at<double>(y2 + 1, x2 + 1)
         - integral.at<double>(y1, x2 + 1)
         - integral.at<double>(y2 + 1, x1)
         + integral.at<double>(y1, x1);
}

static float compute_harris_response(const cv::Mat& ixx, const cv::Mat& iyy,
                                      const cv::Mat& ixy, int x, int y,
                                      int window_half, int w, int h, float k) {
    double sxx = integral_query(ixx, x, y, window_half, w, h);
    double syy = integral_query(iyy, x, y, window_half, w, h);
    double sxy = integral_query(ixy, x, y, window_half, w, h);
    double det = sxx * syy - sxy * sxy;
    double trace = sxx + syy;
    return static_cast<float>(det - static_cast<double>(k) * trace * trace);
}

cv::Mat compute_gradient_product_xx(const cv::Mat& Ix, const cv::Mat& Iy) {
    CV_Assert(Ix.type() == CV_16SC1 && Iy.type() == CV_16SC1);
    int w = Ix.cols;
    int h = Ix.rows;
    cv::Mat dst = cv::Mat::zeros(h, w, CV_32SC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int16_t ix = Ix.at<int16_t>(y, x);
            dst.at<int32_t>(y, x) = ix * ix;
        }
    }
    return dst;
}

cv::Mat compute_gradient_product_yy(const cv::Mat& Ix, const cv::Mat& Iy) {
    CV_Assert(Ix.type() == CV_16SC1 && Iy.type() == CV_16SC1);
    int w = Iy.cols;
    int h = Iy.rows;
    cv::Mat dst = cv::Mat::zeros(h, w, CV_32SC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int16_t iy = Iy.at<int16_t>(y, x);
            dst.at<int32_t>(y, x) = iy * iy;
        }
    }
    return dst;
}

cv::Mat compute_gradient_product_xy(const cv::Mat& Ix, const cv::Mat& Iy) {
    CV_Assert(Ix.type() == CV_16SC1 && Iy.type() == CV_16SC1);
    int w = Ix.cols;
    int h = Ix.rows;
    cv::Mat dst = cv::Mat::zeros(h, w, CV_32SC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int16_t ix = Ix.at<int16_t>(y, x);
            int16_t iy = Iy.at<int16_t>(y, x);
            dst.at<int32_t>(y, x) = ix * iy;
        }
    }
    return dst;
}

cv::Mat compute_harris_response_map(const cv::Mat& integral_Ixx,
                                     const cv::Mat& integral_Iyy,
                                     const cv::Mat& integral_Ixy,
                                     int window_half, float k) {
    int w = integral_Ixx.cols - 1;
    int h = integral_Ixx.rows - 1;
    cv::Mat R(h, w, CV_32FC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            R.at<float>(y, x) = compute_harris_response(integral_Ixx, integral_Iyy, integral_Ixy,
                                                        x, y, window_half, w, h, k);
        }
    }
    return R;
}

std::vector<KeyPoint> non_max_suppression(const cv::Mat& R, float threshold_ratio,
                                           int nms_size, int max_points) {
    CV_Assert(R.type() == CV_32FC1);
    int w = R.cols;
    int h = R.rows;

    float r_max = 0.0f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float r = R.at<float>(y, x);
            if (r > r_max) r_max = r;
        }
    }

    float threshold = r_max * threshold_ratio;
    int nms_half = nms_size / 2;
    std::vector<KeyPoint> corners;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float r = R.at<float>(y, x);
            if (r < threshold) continue;
            bool is_max = true;
            for (int dy = -nms_half; dy <= nms_half && is_max; ++dy) {
                for (int dx = -nms_half; dx <= nms_half && is_max; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx;
                    int ny = y + dy;
                    if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                        if (R.at<float>(ny, nx) > r) is_max = false;
                    }
                }
            }
            if (is_max) {
                corners.push_back({x, y, r});
            }
        }
    }

    std::sort(corners.begin(), corners.end(), [](const KeyPoint& a, const KeyPoint& b) {
        return a.response > b.response;
    });
    if (static_cast<int>(corners.size()) > max_points) {
        corners.resize(max_points);
    }

    return corners;
}
