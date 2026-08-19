// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

/**
 * @file transform.h
 * @brief 3x3 matrix types and homography estimation routines for image registration.
 */

#pragma once

#include "image.h"
#include <vector>
#include <cmath>

/** @brief Epsilon threshold used for singularity checks in Mat3 operations. */
constexpr double MAT3_EPS = 1e-12;

/**
 * @brief 3x3 matrix stored in row-major order.
 */
struct Mat3 {
    /** @brief Row-major element storage. */
    double m[3][3];

    /**
     * @brief Read-only element access.
     * @param r Row index (0-2).
     * @param c Column index (0-2).
     * @return Element value at (r, c).
     */
    double operator()(int r, int c) const { return m[r][c]; }

    /**
     * @brief Read-write element access.
     * @param r Row index (0-2).
     * @param c Column index (0-2).
     * @return Reference to element at (r, c).
     */
    double& operator()(int r, int c) { return m[r][c]; }
};

/**
 * @brief 2D point with double-precision coordinates.
 */
struct Point2D {
    /** @brief X coordinate. */
    double x;
    /** @brief Y coordinate. */
    double y;
};

/**
 * @brief Create a 3x3 identity matrix.
 * @return Identity matrix.
 */
inline Mat3 mat3_identity() {
    Mat3 M{};
    M(0, 0) = M(1, 1) = M(2, 2) = 1.0;
    return M;
}

/**
 * @brief Multiply two 3x3 matrices.
 * @param A Left-hand operand.
 * @param B Right-hand operand.
 * @return Product A * B.
 */
inline Mat3 mat3_mul(const Mat3& A, const Mat3& B) {
    Mat3 C{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                C(i, j) += A(i, k) * B(k, j);
    return C;
}

/**
 * @brief Invert a 3x3 matrix using the cofactor method.
 *
 * If the determinant is near zero (below MAT3_EPS), the identity matrix is returned.
 *
 * @param H Matrix to invert.
 * @return Inverse of H, or identity if H is singular.
 */
inline Mat3 mat3_invert(const Mat3& H) {
    double det = H(0,0)*(H(1,1)*H(2,2) - H(1,2)*H(2,1))
               - H(0,1)*(H(1,0)*H(2,2) - H(1,2)*H(2,0))
               + H(0,2)*(H(1,0)*H(2,1) - H(1,1)*H(2,0));

    if (std::fabs(det) < MAT3_EPS) return mat3_identity();

    Mat3 inv{};
    inv(0,0) =  (H(1,1)*H(2,2) - H(1,2)*H(2,1)) / det;
    inv(0,1) =  (H(0,2)*H(2,1) - H(0,1)*H(2,2)) / det;
    inv(0,2) =  (H(0,1)*H(1,2) - H(0,2)*H(1,1)) / det;
    inv(1,0) =  (H(1,2)*H(2,0) - H(1,0)*H(2,2)) / det;
    inv(1,1) =  (H(0,0)*H(2,2) - H(0,2)*H(2,0)) / det;
    inv(1,2) =  (H(0,2)*H(1,0) - H(0,0)*H(1,2)) / det;
    inv(2,0) =  (H(1,0)*H(2,1) - H(1,1)*H(2,0)) / det;
    inv(2,1) =  (H(0,1)*H(2,0) - H(0,0)*H(2,1)) / det;
    inv(2,2) =  (H(0,0)*H(1,1) - H(0,1)*H(1,0)) / det;

    return inv;
}

/**
 * @brief Apply a homography to a 2D point.
 *
 * Computes the homogeneous division; returns false when the resulting
 * homogeneous weight is near zero.
 *
 * @param H 3x3 homography matrix.
 * @param x  X coordinate of the source point.
 * @param y  Y coordinate of the source point.
 * @param out Transformed point (valid only when returning true).
 * @return True on success, false if the point maps to infinity.
 */
inline bool mat3_transform(const Mat3& H, double x, double y, Point2D& out) {
    double w = H(2,0)*x + H(2,1)*y + H(2,2);
    if (std::fabs(w) < MAT3_EPS) return false;
    out.x = (H(0,0)*x + H(0,1)*y + H(0,2)) / w;
    out.y = (H(1,0)*x + H(1,1)*y + H(1,2)) / w;
    return true;
}

/**
 * @brief Normalize a homography so that H(2,2) == 1.
 *
 * Divides every element by H(2,2) when it is non-zero.
 *
 * @param H Matrix to normalize in place.
 */
inline void mat3_normalize(Mat3& H) {
    if (std::fabs(H(2, 2)) > MAT3_EPS) {
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                H(r, c) /= H(2, 2);
    }
}

/**
 * @brief Build a 2D translation matrix.
 * @param tx Translation along X.
 * @param ty Translation along Y.
 * @return 3x3 translation matrix.
 */
inline Mat3 mat3_translation(double tx, double ty) {
    Mat3 M{};
    M(0,0) = 1.0; M(0,2) = tx;
    M(1,1) = 1.0; M(1,2) = ty;
    M(2,2) = 1.0;
    return M;
}

/**
 * @brief Solve the homogeneous 9x9 system ATA·h = 0 via SVD/Eigen decomposition.
 *
 * @param ATA 9x9 symmetric positive (semi-)definite coefficient matrix.
 * @param h   Output 9-element vector (eigenvector for smallest eigenvalue).
 */
void solve_homogeneous_9x9(float ATA[9][9], float h[9]);

/**
 * @brief Estimate a homography from point correspondences using Direct Linear Transform.
 *
 * Requires at least 4 point pairs.
 *
 * @param src Source points.
 * @param dst Destination points.
 * @return Estimated 3x3 homography matrix.
 */
Mat3 estimate_homography_dlt(const std::vector<Point2D>& src, const std::vector<Point2D>& dst);

/**
 * @brief Estimate a homography robustly using RANSAC.
 *
 * Repeatedly samples 4-point minimal sets, fits a homography via DLT,
 * and keeps the model with the most inliers.
 *
 * @param src Source points.
 * @param dst Destination points.
 * @param iterations Number of RANSAC iterations.
 * @param threshold Inlier distance threshold in pixels.
 * @return Best homography matrix found.
 */
Mat3 estimate_homography_ransac(const std::vector<Point2D>& src,
                                const std::vector<Point2D>& dst,
                                int iterations = 2000,
                                double threshold = 3.0);
