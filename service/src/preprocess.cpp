#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>

namespace {

// ---------------------------------------------------------------------------------------------------------
// Bilinear resize that reproduces Pillow's Image.resize(..., BILINEAR), which torchvision's Resize uses on
// PIL images during training. OpenCV's resize uses different filtering when shrinking, so it would feed the
// model slightly different pixels than it was trained on. Pillow's algorithm (libImaging/Resample.c):
// a separable triangle filter whose width grows with the shrink factor (antialiasing), computed in
// fixed point, horizontal pass first, rounded to 8 bits, then the vertical pass.
// ---------------------------------------------------------------------------------------------------------
constexpr int kPrecisionBits = 32 - 8 - 2;

struct Coeffs {
    std::vector<int> start;   // first input index used for each output index
    std::vector<int> count;   // number of input samples used
    std::vector<int32_t> k;   // fixed-point weights, ksize per output index
    int ksize = 0;
};

Coeffs precompute_coeffs(int in_size, int out_size) {
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 1.0 * filterscale;  // bilinear filter support is 1.0
    Coeffs c;
    c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    c.start.resize(out_size);
    c.count.resize(out_size);
    c.k.assign(static_cast<size_t>(out_size) * c.ksize, 0);

    std::vector<double> w(c.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double total = 0.0;
        for (int x = 0; x < xmax; ++x) {
            double d = std::fabs((x + xmin - center + 0.5) * ss);
            w[x] = d < 1.0 ? 1.0 - d : 0.0;
            total += w[x];
        }
        for (int x = 0; x < xmax; ++x) {
            const double v = total != 0.0 ? w[x] / total : w[x];
            c.k[static_cast<size_t>(xx) * c.ksize + x] =
                static_cast<int32_t>(v < 0 ? -0.5 + v * (1 << kPrecisionBits) : 0.5 + v * (1 << kPrecisionBits));
        }
        c.start[xx] = xmin;
        c.count[xx] = xmax;
    }
    return c;
}

inline uint8_t clip8(int32_t v) {
    v >>= kPrecisionBits;
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

cv::Mat resize_horizontal(const cv::Mat& in, int out_w) {
    const Coeffs c = precompute_coeffs(in.cols, out_w);
    cv::Mat out(in.rows, out_w, CV_8UC3);
    for (int y = 0; y < in.rows; ++y) {
        const cv::Vec3b* src = in.ptr<cv::Vec3b>(y);
        cv::Vec3b* dst = out.ptr<cv::Vec3b>(y);
        for (int xx = 0; xx < out_w; ++xx) {
            const int32_t* k = &c.k[static_cast<size_t>(xx) * c.ksize];
            for (int ch = 0; ch < 3; ++ch) {
                int32_t sum = 1 << (kPrecisionBits - 1);  // rounding
                for (int x = 0; x < c.count[xx]; ++x) sum += src[c.start[xx] + x][ch] * k[x];
                dst[xx][ch] = clip8(sum);
            }
        }
    }
    return out;
}

cv::Mat resize_vertical(const cv::Mat& in, int out_h) {
    const Coeffs c = precompute_coeffs(in.rows, out_h);
    cv::Mat out(out_h, in.cols, CV_8UC3);
    for (int yy = 0; yy < out_h; ++yy) {
        const int32_t* k = &c.k[static_cast<size_t>(yy) * c.ksize];
        cv::Vec3b* dst = out.ptr<cv::Vec3b>(yy);
        for (int x = 0; x < in.cols; ++x) {
            for (int ch = 0; ch < 3; ++ch) {
                int32_t sum = 1 << (kPrecisionBits - 1);
                for (int y = 0; y < c.count[yy]; ++y) sum += in.ptr<cv::Vec3b>(c.start[yy] + y)[x][ch] * k[y];
                dst[x][ch] = clip8(sum);
            }
        }
    }
    return out;
}

}  // namespace

cv::Mat resize_like_pillow(const cv::Mat& rgb, int out_w, int out_h) {
    cv::Mat img = rgb;
    if (img.cols != out_w) img = resize_horizontal(img, out_w);  // Pillow: horizontal pass first
    if (img.rows != out_h) img = resize_vertical(img, out_h);
    return img;
}

PreprocessConfig load_preprocess_config(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    const nlohmann::json j = nlohmann::json::parse(file);

    if (j.value("channel_order", "RGB") != "RGB" || j.value("layout", "NCHW") != "NCHW")
        throw std::runtime_error("preprocess.json: only RGB / NCHW is supported");

    PreprocessConfig cfg;
    cfg.height = j.at("input_size").at(0).get<int>();
    cfg.width = j.at("input_size").at(1).get<int>();
    for (int c = 0; c < 3; ++c) {
        cfg.mean[c] = j.at("mean").at(c).get<float>();
        cfg.std[c] = j.at("std").at(c).get<float>();
    }
    return cfg;
}

std::vector<float> preprocess(const cv::Mat& bgr, const PreprocessConfig& cfg) {
    if (bgr.empty() || bgr.type() != CV_8UC3) throw std::invalid_argument("preprocess: expected 8-bit 3-channel image");

    // 1. OpenCV loads B,G,R; the model was trained on R,G,B (PIL). Forgetting this is the classic bug.
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    // 2. Resize to the model input size exactly the way training did (Pillow bilinear, see above).
    const cv::Mat resized = resize_like_pillow(rgb, cfg.width, cfg.height);

    // 3. HWC uint8 -> CHW float, scaled to [0,1] and normalized per channel.
    const int h = cfg.height, w = cfg.width;
    std::vector<float> tensor(static_cast<size_t>(3) * h * w);
    for (int y = 0; y < h; ++y) {
        const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < 3; ++c) {
                const float v = row[x][c] / 255.0f;
                tensor[static_cast<size_t>(c) * h * w + static_cast<size_t>(y) * w + x] = (v - cfg.mean[c]) / cfg.std[c];
            }
        }
    }
    return tensor;
}
