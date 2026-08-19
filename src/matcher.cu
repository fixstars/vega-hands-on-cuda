// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "feature.h"
#include <limits>

std::vector<Match> match_descriptors(const std::vector<Descriptor>& desc1, const std::vector<Descriptor>& desc2, float ratio_threshold) {
    std::vector<Match> matches;

    for (size_t i = 0; i < desc1.size(); ++i) {
        float best_dist = std::numeric_limits<float>::max();
        float second_dist = std::numeric_limits<float>::max();
        int best_j = -1;

        for (size_t j = 0; j < desc2.size(); ++j) {
            float d = desc1[i].l2_distance(desc2[j]);
            if (d < best_dist) {
                second_dist = best_dist;
                best_dist = d;
                best_j = static_cast<int>(j);
            } else if (d < second_dist) {
                second_dist = d;
            }
        }

        if (best_j >= 0 && second_dist > 0.0f) {
            float ratio = best_dist / second_dist;
            if (ratio < ratio_threshold) {
                matches.push_back({static_cast<int>(i), best_j, best_dist});
            }
        }
    }

    return matches;
}
