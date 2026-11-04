#include <cmath>
#include <cstdio>
#include <fstream>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "preprocess.hpp"

namespace {
constexpr float kTol = 1e-6f;
float expected(int pixel) { return (pixel / 255.0f - 0.5f) / 0.5f; }  // default mean/std 0.5
}  // namespace

// A 32x32 image needs no resizing, so every output value can be checked exactly.
TEST(Preprocess, ConvertsBgrToRgbScalesAndNormalizes) {
    PreprocessConfig cfg;  // 32x32, mean 0.5, std 0.5
    cv::Mat bgr(32, 32, CV_8UC3, cv::Scalar(10, 128, 255));  // OpenCV order: B=10, G=128, R=255

    const auto t = preprocess(bgr, cfg);
    ASSERT_EQ(t.size(), 3u * 32 * 32);
    const size_t plane = 32 * 32;
    EXPECT_NEAR(t[0 * plane], expected(255), kTol);  // channel 0 must be RED
    EXPECT_NEAR(t[1 * plane], expected(128), kTol);  // channel 1 green
    EXPECT_NEAR(t[2 * plane], expected(10), kTol);   // channel 2 blue
}

TEST(Preprocess, UsesChannelFirstLayout) {
    PreprocessConfig cfg;
    cv::Mat bgr(32, 32, CV_8UC3, cv::Scalar(0, 0, 0));
    bgr.at<cv::Vec3b>(3, 7) = cv::Vec3b(0, 0, 255);  // one red pixel at row 3, column 7

    const auto t = preprocess(bgr, cfg);
    EXPECT_NEAR(t[3 * 32 + 7], expected(255), kTol);  // red plane, index = y * width + x
    EXPECT_NEAR(t[3 * 32 + 6], expected(0), kTol);    // its neighbour stays black
}

TEST(Preprocess, ResizesAnyInputToModelSize) {
    PreprocessConfig cfg;
    for (const auto& size : {cv::Size(25, 31), cv::Size(120, 80), cv::Size(243, 243)}) {
        cv::Mat bgr(size, CV_8UC3, cv::Scalar(0, 255, 0));
        const auto t = preprocess(bgr, cfg);
        ASSERT_EQ(t.size(), 3u * 32 * 32);
        EXPECT_NEAR(t[1 * 32 * 32 + 500], expected(255), 1e-5f);  // uniform green stays green after resize
    }
}

// Reference values produced by Pillow: Image.fromarray(a).resize((w, h), Image.BILINEAR),
// i.e. what torchvision's Resize did to every training image.
TEST(ResizeLikePillow, MatchesPillowBilinear) {
    const int r0[3][5] = {{0, 60, 120, 180, 240}, {10, 20, 30, 40, 50}, {255, 0, 255, 0, 255}};
    cv::Mat rgb(3, 5, CV_8UC3);
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 5; ++x)
            rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(r0[y][x], r0[2 - y][x], 7);  // channel 1 = rows reversed

    const cv::Mat shrunk = resize_like_pillow(rgb, 2, 2);
    const int expect_r[2][2] = {{45, 128}, {94, 102}};
    const int expect_g[2][2] = {{94, 102}, {45, 128}};
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            EXPECT_EQ(shrunk.at<cv::Vec3b>(y, x)[0], expect_r[y][x]);
            EXPECT_EQ(shrunk.at<cv::Vec3b>(y, x)[1], expect_g[y][x]);
            EXPECT_EQ(shrunk.at<cv::Vec3b>(y, x)[2], 7);
        }

    const cv::Mat grown = resize_like_pillow(rgb, 7, 4);
    const int expect_grown_r[4][7] = {{0, 34, 77, 120, 163, 206, 240},
                                      {6, 23, 43, 64, 84, 105, 121},
                                      {102, 51, 42, 114, 51, 68, 127},
                                      {255, 109, 73, 255, 73, 109, 255}};
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 7; ++x) EXPECT_EQ(grown.at<cv::Vec3b>(y, x)[0], expect_grown_r[y][x]) << y << "," << x;
}

TEST(Preprocess, RejectsWrongImageType) {
    PreprocessConfig cfg;
    cv::Mat gray(32, 32, CV_8UC1, cv::Scalar(0));
    EXPECT_THROW(preprocess(gray, cfg), std::invalid_argument);
    EXPECT_THROW(preprocess(cv::Mat(), cfg), std::invalid_argument);
}

TEST(Preprocess, LoadsConfigWrittenByTrainPy) {
    const char* path = "test_preprocess.json";
    std::ofstream(path) << R"({"input_size": [32, 32], "channel_order": "RGB", "layout": "NCHW",
                               "mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6], "num_classes": 43})";
    const auto cfg = load_preprocess_config(path);
    std::remove(path);
    EXPECT_EQ(cfg.height, 32);
    EXPECT_EQ(cfg.width, 32);
    EXPECT_FLOAT_EQ(cfg.mean[2], 0.3f);
    EXPECT_FLOAT_EQ(cfg.std[0], 0.4f);
}
