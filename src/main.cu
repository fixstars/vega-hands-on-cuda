// Copyright (c) 2026 Fixstars Corporation. All rights reserved.
// SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

#include "image_registration.h"
#include "timer.h"
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <video1> <video2> <output_video> <result_json>\n", argv[0]);
        return 1;
    }

    const char* path1 = argv[1];
    const char* path2 = argv[2];
    const char* out_path = argv[3];
    const char* json_path = argv[4];

    cv::VideoCapture cap1(path1);
    cv::VideoCapture cap2(path2);
    if (!cap1.isOpened()) { fprintf(stderr, "Error: Cannot open %s\n", path1); return 1; }
    if (!cap2.isOpened()) { fprintf(stderr, "Error: Cannot open %s\n", path2); return 1; }

    const int width  = static_cast<int>(cap1.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height = static_cast<int>(cap1.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double fps = cap1.get(cv::CAP_PROP_FPS);

    const int fourcc = cv::VideoWriter::fourcc('a','v','c','1');
    cv::VideoWriter writer;
    if (!writer.open(out_path, fourcc, fps, cv::Size(width, height))) {
        fprintf(stderr, "Error: Cannot open VideoWriter (H.264) for %s\n", out_path);
        return 1;
    }

    ImageRegistration reg(width, height);

    FILE* json_fp = fopen(json_path, "w");
    if (!json_fp) {
        fprintf(stderr, "Error: Cannot open %s for writing\n", json_path);
        return 1;
    }
    // Image dimensions are written once so downstream comparison tools
    // can reproduce the same representative points without hardcoding.
    fprintf(json_fp, "{\n");
    fprintf(json_fp, "  \"width\": %d,\n", width);
    fprintf(json_fp, "  \"height\": %d,\n", height);
    fprintf(json_fp, "  \"frames\": [\n");

    cv::Mat frame1, frame2, out;
    Mat3 H;
    long frames = 0;
    constexpr long MAX_FRAMES = 30;
    double total_ms = 0.0;
    double max_ms = 0.0;

    puts("Start Image Registration:");
    while (cap1.read(frame1) && cap2.read(frame2)) {
        Timer t;
        reg.process(frame1, frame2, out, H);
        const double ms = t.elapsed_ms();
        total_ms += ms;
        if (ms > max_ms) max_ms = ms;
        ++frames;
        writer.write(out);
        // H printed with full precision so downstream comparison can
        // recompute reprojection errors without rounding loss.
        fprintf(json_fp, "    {\"frame\": %ld, \"H\": [[%.10f,%.10f,%.10f],[%.10f,%.10f,%.10f],[%.10f,%.10f,%.10f]]}%s\n",
            frames,
            H(0,0), H(0,1), H(0,2),
            H(1,0), H(1,1), H(1,2),
            H(2,0), H(2,1), H(2,2),
            (frames < MAX_FRAMES) ? "," : "");
        fputc('.', stdout);
        fflush(stdout);
        if (frames >= MAX_FRAMES) break;
    }
    printf("\n");

    const double avg_ms = frames > 0 ? total_ms / frames : 0.0;
    printf("Frames: %ld\n", frames);
    printf("Total: %.2f ms\n", total_ms);
    printf("Avg: %.2f ms\n", avg_ms);
    printf("Max: %.2f ms\n", max_ms);
    printf("Output video: %s\n", out_path);

    fprintf(json_fp, "  ],\n");
    fprintf(json_fp, "  \"summary\": {\"frames\": %ld, \"total_ms\": %.6f, \"avg_ms\": %.6f, \"max_ms\": %.6f}\n",
        frames, total_ms, avg_ms, max_ms);
    fprintf(json_fp, "}\n");
    fclose(json_fp);
    printf("Result JSON: %s\n", json_path);
    return 0;
}
