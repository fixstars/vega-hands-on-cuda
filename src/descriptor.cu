// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "feature.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <algorithm>

float Descriptor::l2_distance(const Descriptor& other) const {
    float sum = 0.0f;
    for (int i = 0; i < DESCRIPTOR_DIM; ++i) {
        float d = data[i] - other.data[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

std::vector<Descriptor> compute_descriptors(const cv::Mat& img, const std::vector<KeyPoint>& keypoints) {
    CV_Assert(img.type() == CV_8UC1);
    constexpr int half = PATCH_SIZE / 2;
    std::vector<Descriptor> descriptors;

    for (const auto& kp : keypoints) {
        Descriptor desc;
        desc.kp = kp;

        int idx = 0;
        for (int dy = -half; dy < half; ++dy) {
            for (int dx = -half; dx < half; ++dx) {
                int xx = std::clamp(kp.x + dx, 0, img.cols - 1);
                int yy = std::clamp(kp.y + dy, 0, img.rows - 1);
                desc.data[idx++] = static_cast<float>(img.at<uchar>(yy, xx));
            }
        }

        float norm = 0.0f;
        for (float v : desc.data) norm += v * v;
        norm = std::sqrt(norm);
        if (norm > 1e-6f) {
            for (float& v : desc.data) v /= norm;
        }

        descriptors.push_back(std::move(desc));
    }
    return descriptors;
}
