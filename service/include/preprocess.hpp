#pragma once
// Image -> model input tensor. Must match the Python preprocessing in training/train.py exactly,
// otherwise the C++ service gives different answers than the model was trained and tested with.

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct PreprocessConfig {
    int height = 32;
    int width = 32;
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};  // per channel, R G B
    std::array<float, 3> std{0.5f, 0.5f, 0.5f};
};

// Bilinear resize identical to Pillow's Image.resize(..., BILINEAR), which training used. rgb: CV_8UC3.
cv::Mat resize_like_pillow(const cv::Mat& rgb, int out_w, int out_h);

// Reads models/preprocess.json written by train.py.
PreprocessConfig load_preprocess_config(const std::string& path);

// bgr: 8-bit, 3-channel image as returned by cv::imread (OpenCV stores pixels as B, G, R).
// Returns a float tensor in NCHW layout (N = 1): all R values, then all G, then all B,
// each value = (pixel / 255 - mean[c]) / std[c].
std::vector<float> preprocess(const cv::Mat& bgr, const PreprocessConfig& cfg);
