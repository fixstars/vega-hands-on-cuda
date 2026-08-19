// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "transform.h"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <random>

void solve_homogeneous_9x9(float ATA[9][9], float h[9]) {
    float Q[9][9]{};
    for (int i = 0; i < 9; ++i) Q[i][i] = 1.0f;

    for (int iter = 0; iter < 15; ++iter) {
        for (int i = 0; i < 9; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                float aii = ATA[i][i];
                float aij = ATA[i][j];
                float ajj = ATA[j][j];

                if (std::fabs(aij) < 1e-6f) continue;

                float tau = (ajj - aii) / (2.0f * aij);
                float t = (tau >= 0 ? 1.0f : -1.0f) / (std::fabs(tau) + std::sqrt(1.0f + tau * tau));
                float c = 1.0f / std::sqrt(1.0f + t * t);
                float s = t * c;

                for (int k = 0; k < 9; ++k) {
                    float qki = Q[k][i];
                    float qkj = Q[k][j];
                    Q[k][i] = c * qki - s * qkj;
                    Q[k][j] = s * qki + c * qkj;
                }

                float new_ii = c*c*aii - 2*s*c*aij + s*s*ajj;
                float new_jj = s*s*aii + 2*s*c*aij + c*c*ajj;

                for (int k = 0; k < 9; ++k) {
                    if (k == i || k == j) continue;
                    float aik = ATA[i][k];
                    float ajk = ATA[j][k];
                    ATA[i][k] = c * aik - s * ajk;
                    ATA[k][i] = ATA[i][k];
                    ATA[j][k] = s * aik + c * ajk;
                    ATA[k][j] = ATA[j][k];
                }
                ATA[i][i] = new_ii;
                ATA[j][j] = new_jj;
                ATA[i][j] = 0; ATA[j][i] = 0;
            }
        }
    }

    int min_idx = 0;
    float min_val = std::fabs(ATA[0][0]);
    for (int i = 1; i < 9; ++i) {
        if (std::fabs(ATA[i][i]) < min_val) {
            min_val = std::fabs(ATA[i][i]);
            min_idx = i;
        }
    }

    for (int i = 0; i < 9; ++i)
        h[i] = Q[i][min_idx];
}

Mat3 estimate_homography_dlt(const std::vector<Point2D>& src, const std::vector<Point2D>& dst) {
    int n = static_cast<int>(src.size());

    double cx = 0, cy = 0, cu = 0, cv = 0;
    for (int i = 0; i < n; ++i) {
        cx += src[i].x; cy += src[i].y;
        cu += dst[i].x; cv += dst[i].y;
    }
    cx /= n; cy /= n; cu /= n; cv /= n;

    double scale_s = 0, scale_d = 0;
    for (int i = 0; i < n; ++i) {
        double ds = std::sqrt((src[i].x - cx) * (src[i].x - cx) + (src[i].y - cy) * (src[i].y - cy));
        double dd = std::sqrt((dst[i].x - cu) * (dst[i].x - cu) + (dst[i].y - cv) * (dst[i].y - cv));
        scale_s += ds;
        scale_d += dd;
    }
    scale_s = (scale_s / n) > MAT3_EPS ? std::sqrt(2.0) / (scale_s / n) : 1.0;
    scale_d = (scale_d / n) > MAT3_EPS ? std::sqrt(2.0) / (scale_d / n) : 1.0;

    int rows = 2 * n;
    std::vector<std::array<float, 9>> A(rows);

    for (int i = 0; i < n; ++i) {
        float x = static_cast<float>((src[i].x - cx) * scale_s);
        float y = static_cast<float>((src[i].y - cy) * scale_s);
        float u = static_cast<float>((dst[i].x - cu) * scale_d);
        float v = static_cast<float>((dst[i].y - cv) * scale_d);

        A[2*i + 0] = { -x, -y, -1,  0,  0,  0,  u*x, u*y, u };
        A[2*i + 1] = {  0,  0,  0, -x, -y, -1,  v*x, v*y, v };
    }

    float ATA[9][9]{};
    for (int i = 0; i < rows; ++i) {
        for (int r = 0; r < 9; ++r) {
            for (int c = r; c < 9; ++c) {
                ATA[r][c] += A[i][r] * A[i][c];
            }
        }
    }
    for (int r = 0; r < 9; ++r)
        for (int c = 0; c < r; ++c)
            ATA[r][c] = ATA[c][r];

    float h[9]{};
    solve_homogeneous_9x9(ATA, h);

    Mat3 Tnorm_s{}, Tnorm_d{}, Tinv_d{};
    Tnorm_s(0,0) = scale_s; Tnorm_s(0,2) = -cx * scale_s;
    Tnorm_s(1,1) = scale_s; Tnorm_s(1,2) = -cy * scale_s;
    Tnorm_s(2,2) = 1.0;

    Tnorm_d(0,0) = scale_d; Tnorm_d(0,2) = -cu * scale_d;
    Tnorm_d(1,1) = scale_d; Tnorm_d(1,2) = -cv * scale_d;
    Tnorm_d(2,2) = 1.0;

    Tinv_d(0,0) = 1.0 / scale_d; Tinv_d(0,2) = cu;
    Tinv_d(1,1) = 1.0 / scale_d; Tinv_d(1,2) = cv;
    Tinv_d(2,2) = 1.0;

    Mat3 Hnorm{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            Hnorm(r, c) = h[r * 3 + c];

    Mat3 H = mat3_mul(Tinv_d, mat3_mul(Hnorm, Tnorm_s));

    mat3_normalize(H);

    return H;
}

static double reprojection_error(const Mat3& H, const Point2D& src, const Point2D& dst) {
    Point2D p;
    if (!mat3_transform(H, src.x, src.y, p)) return 1e9;
    double dx = p.x - dst.x;
    double dy = p.y - dst.y;
    return std::sqrt(dx * dx + dy * dy);
}

Mat3 estimate_homography_ransac(const std::vector<Point2D>& src,
                                const std::vector<Point2D>& dst,
                                int iterations,
                                double threshold) {
    int n = static_cast<int>(src.size());
    if (n < 4) return mat3_identity();

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, n - 1);

    Mat3 best_H = mat3_identity();
    int best_inliers = 0;

    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<int> idx;
        std::set<int> chosen;
        while (static_cast<int>(idx.size()) < 4) {
            int i = dist(rng);
            if (chosen.insert(i).second) idx.push_back(i);
        }

        std::vector<Point2D> s4, d4;
        for (int i : idx) {
            s4.push_back(src[i]);
            d4.push_back(dst[i]);
        }

        Mat3 H = estimate_homography_dlt(s4, d4);

        int inliers = 0;
        for (int i = 0; i < n; ++i) {
            if (reprojection_error(H, src[i], dst[i]) < threshold)
                ++inliers;
        }

        if (inliers > best_inliers) {
            best_inliers = inliers;
            best_H = H;
        }
    }

    std::vector<Point2D> s_in, d_in;
    for (int i = 0; i < n; ++i) {
        if (reprojection_error(best_H, src[i], dst[i]) < threshold) {
            s_in.push_back(src[i]);
            d_in.push_back(dst[i]);
        }
    }

    if (s_in.size() >= 4) {
        best_H = estimate_homography_dlt(s_in, d_in);
    }

    return best_H;
}

