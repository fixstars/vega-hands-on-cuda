// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "image.h"
#include "transform.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>

cv::Mat bgr_to_gray(const cv::Mat& src) {
    CV_Assert(src.type() == CV_8UC3);
    cv::Mat dst(src.rows, src.cols, CV_8UC1);
    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            const auto& px = src.at<cv::Vec3b>(y, x);
            dst.at<uchar>(y, x) = static_cast<uchar>(
                0.114 * px[0] + 0.587 * px[1] + 0.299 * px[2] + 0.5);
        }
    }
    return dst;
}

cv::Mat gaussian_blur(const cv::Mat& src, float sigma, int ksize) {
    CV_Assert(src.type() == CV_8UC1);
    int half = ksize / 2;
    std::vector<float> kernel(ksize);
    float sum = 0.0f;
    for (int i = 0; i < ksize; ++i) {
        int x = i - half;
        kernel[i] = std::exp(-(x * x) / (2.0f * sigma * sigma));
        sum += kernel[i];
    }
    for (int i = 0; i < ksize; ++i) kernel[i] /= sum;

    int w = src.cols;
    int h = src.rows;
    cv::Mat tmp(h, w, CV_32FC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            for (int k = -half; k <= half; ++k) {
                int xx = std::clamp(x + k, 0, w - 1);
                v += static_cast<float>(src.at<uchar>(y, xx)) * kernel[k + half];
            }
            tmp.at<float>(y, x) = v;
        }
    }

    cv::Mat dst(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            for (int k = -half; k <= half; ++k) {
                int yy = std::clamp(y + k, 0, h - 1);
                v += tmp.at<float>(yy, x) * kernel[k + half];
            }
            int iv = static_cast<int>(v + 0.5f);
            dst.at<uchar>(y, x) = static_cast<uchar>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
        }
    }
    return dst;
}

cv::Mat compute_sobel_x(const cv::Mat& src) {
    CV_Assert(src.type() == CV_8UC1);
    int w = src.cols;
    int h = src.rows;
    cv::Mat dst = cv::Mat::zeros(h, w, CV_16SC1);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int v = -1 * src.at<uchar>(y - 1, x - 1) + 1 * src.at<uchar>(y - 1, x + 1)
                  - 2 * src.at<uchar>(y,     x - 1) + 2 * src.at<uchar>(y,     x + 1)
                  - 1 * src.at<uchar>(y + 1, x - 1) + 1 * src.at<uchar>(y + 1, x + 1);
            dst.at<int16_t>(y, x) = static_cast<int16_t>(v);
        }
    }
    return dst;
}

cv::Mat compute_sobel_y(const cv::Mat& src) {
    CV_Assert(src.type() == CV_8UC1);
    int w = src.cols;
    int h = src.rows;
    cv::Mat dst = cv::Mat::zeros(h, w, CV_16SC1);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int v = -1 * src.at<uchar>(y - 1, x - 1) - 2 * src.at<uchar>(y - 1, x) - 1 * src.at<uchar>(y - 1, x + 1)
                  + 1 * src.at<uchar>(y + 1, x - 1) + 2 * src.at<uchar>(y + 1, x) + 1 * src.at<uchar>(y + 1, x + 1);
            dst.at<int16_t>(y, x) = static_cast<int16_t>(v);
        }
    }
    return dst;
}

cv::Mat compute_integral(const cv::Mat& src) {
    CV_Assert(src.type() == CV_32SC1);
    int w = src.cols;
    int h = src.rows;
    cv::Mat integral = cv::Mat::zeros(h + 1, w + 1, CV_64FC1);
    for (int y = 0; y < h; ++y) {
        double row_sum = 0.0;
        for (int x = 0; x < w; ++x) {
            row_sum += src.at<int32_t>(y, x);
            integral.at<double>(y + 1, x + 1) = row_sum + integral.at<double>(y, x + 1);
        }
    }
    return integral;
}

cv::Mat warp_image(const cv::Mat& base, const cv::Mat& src, const Mat3& H) {
    int bw = base.cols;
    int bh = base.rows;
    int sw = src.cols;
    int sh = src.rows;

    Mat3 Hinv = mat3_invert(H);
    cv::Mat dst = cv::Mat::zeros(bh, bw, CV_8UC3);

    for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
            Point2D p;
            if (!mat3_transform(Hinv, x, y, p)) continue;

            int ix = static_cast<int>(std::round(p.x));
            int iy = static_cast<int>(std::round(p.y));

            if (ix >= 0 && ix < sw && iy >= 0 && iy < sh) {
                dst.at<cv::Vec3b>(y, x) = src.at<cv::Vec3b>(iy, ix);
            }
        }
    }

    return dst;
}

cv::Mat composite_image(const cv::Mat& base, const cv::Mat& warped) {
    CV_Assert(base.cols == warped.cols && base.rows == warped.rows);
    CV_Assert(base.type() == CV_8UC3 && warped.type() == CV_8UC3);
    int w = base.cols;
    int h = base.rows;
    cv::Mat out = cv::Mat::zeros(h, w, CV_8UC3);

    // Red-cyan anaglyph: base -> red channel, warped -> green+blue channels.
    // Aligned regions collapse to grey/white; misalignment shows colored fringes.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const auto& b = base.at<cv::Vec3b>(y, x);
            const auto& w_px = warped.at<cv::Vec3b>(y, x);
            bool has_warped = w_px != cv::Vec3b(0, 0, 0);
            // Use the green channel of each input as the representative
            // intensity so a grayscale scene maps to pure grey when aligned.
            uchar base_y = static_cast<uchar>(0.114f * b[0] + 0.587f * b[1] + 0.299f * b[2] + 0.5f);
            uchar warp_y = has_warped
                ? static_cast<uchar>(0.114f * w_px[0] + 0.587f * w_px[1] + 0.299f * w_px[2] + 0.5f)
                : 0;
            out.at<cv::Vec3b>(y, x) = cv::Vec3b(warp_y, warp_y, base_y);
        }
    }

    return out;
}
