// Multi-threaded traffic-sign inference service (ONNX Runtime, C++17).
//
// Three stages, each in its own thread, connected by bounded queues:
//
//   [reader]  load image + preprocess  --q1-->  [inference]  ONNX Runtime  --q2-->  [writer]  results + stats
//
// While the inference thread works on frame N, the reader is already preparing frame N+1 and the writer is
// handling frame N-1, the same structure a camera pipeline on a vehicle uses.
//
// Usage:
//   sign_service --model models/model_int8.onnx --images data/test_images
//                [--labels data/test_images/labels.csv] [--config models/preprocess.json]
//                [--out results/predictions.csv] [--summary results/cpp_service.json]
//                [--threads 1] [--queue 4]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>

#include "bounded_queue.hpp"
#include "preprocess.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Frame {
    std::string name;
    std::vector<float> input;
    std::vector<float> logits;
    Clock::time_point start;  // when the reader began loading this image
    double preprocess_ms = 0;
    double inference_ms = 0;
};

struct Args {
    std::string model, images, labels, config = "models/preprocess.json";
    std::string out = "results/predictions.csv", summary = "results/cpp_service.json";
    int threads = 1;
    size_t queue = 4;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
            return argv[++i];
        };
        if (key == "--model") a.model = value();
        else if (key == "--images") a.images = value();
        else if (key == "--labels") a.labels = value();
        else if (key == "--config") a.config = value();
        else if (key == "--out") a.out = value();
        else if (key == "--summary") a.summary = value();
        else if (key == "--threads") a.threads = std::stoi(value());
        else if (key == "--queue") a.queue = std::stoul(value());
        else throw std::runtime_error("unknown argument " + key);
    }
    if (a.model.empty() || a.images.empty())
        throw std::runtime_error("usage: sign_service --model <file.onnx> --images <dir> [--labels labels.csv] ...");
    return a;
}

std::vector<fs::path> list_images(const std::string& dir) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".ppm") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

// labels.csv: header "filename,label", then one row per image.
std::map<std::string, int> load_labels(const std::string& path) {
    std::map<std::string, int> labels;
    if (path.empty()) return labels;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::string line;
    std::getline(file, line);  // header
    while (std::getline(file, line)) {
        const auto comma = line.find(',');
        if (comma == std::string::npos) continue;
        labels[line.substr(0, comma)] = std::stoi(line.substr(comma + 1));
    }
    return labels;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double idx = p / 100.0 * (v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx)), hi = static_cast<size_t>(std::ceil(idx));
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

nlohmann::json stats(const std::vector<double>& v) {
    return {{"p50_ms", percentile(v, 50)}, {"p95_ms", percentile(v, 95)}, {"p99_ms", percentile(v, 99)}};
}

// Wraps the ONNX Runtime session: one image in, 43 logits out.
class Model {
public:
    Model(const std::string& path, int threads) : env_(ORT_LOGGING_LEVEL_WARNING, "sign_service") {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(threads);  // threads ONNX Runtime may use inside one inference
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        input_name_ = session_->GetInputNameAllocated(0, alloc).get();
        output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
    }

    std::vector<float> run(std::vector<float>& input, int h, int w) {
        const std::array<int64_t, 4> shape{1, 3, h, w};
        Ort::Value tensor = Ort::Value::CreateTensor<float>(memory_, input.data(), input.size(), shape.data(), shape.size());
        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
        const float* data = outputs[0].GetTensorData<float>();
        const size_t n = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        return std::vector<float>(data, data + n);
    }

private:
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string input_name_, output_name_;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        const PreprocessConfig cfg = load_preprocess_config(args.config);
        const auto files = list_images(args.images);
        const auto labels = load_labels(args.labels);
        if (files.empty()) throw std::runtime_error("no images found in " + args.images);

        Model model(args.model, args.threads);

        // Warm-up: the first runs allocate memory and fill caches; keep them out of the measurements.
        std::vector<float> zeros(static_cast<size_t>(3) * cfg.height * cfg.width, 0.0f);
        for (int i = 0; i < 20; ++i) model.run(zeros, cfg.height, cfg.width);

        BoundedQueue<Frame> to_inference(args.queue), to_writer(args.queue);
        const auto t_total = Clock::now();

        std::thread reader([&] {
            for (const auto& path : files) {
                Frame f;
                f.name = path.filename().string();
                f.start = Clock::now();
                const cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
                if (image.empty()) {
                    std::cerr << "warning: cannot read " << path << ", skipping\n";
                    continue;
                }
                f.input = preprocess(image, cfg);
                f.preprocess_ms = ms_since(f.start);
                if (!to_inference.push(std::move(f))) break;
            }
            to_inference.close();  // tells the inference thread that no more frames will come
        });

        std::thread inference([&] {
            while (auto f = to_inference.pop()) {
                const auto t0 = Clock::now();
                f->logits = model.run(f->input, cfg.height, cfg.width);
                f->inference_ms = ms_since(t0);
                if (!to_writer.push(std::move(*f))) break;
            }
            to_writer.close();
        });

        // Writer stage runs on the main thread.
        fs::create_directories(fs::path(args.out).parent_path().empty() ? "." : fs::path(args.out).parent_path());
        std::ofstream csv(args.out);
        csv << "filename,predicted,confidence\n";
        std::vector<double> pre_ms, inf_ms, e2e_ms;
        size_t correct = 0, labeled = 0;

        while (auto f = to_writer.pop()) {
            const auto best = std::max_element(f->logits.begin(), f->logits.end());
            const int predicted = static_cast<int>(best - f->logits.begin());
            double sum = 0;  // softmax of the winning class = the model's confidence
            for (float l : f->logits) sum += std::exp(l - *best);
            const double confidence = 1.0 / sum;

            csv << f->name << ',' << predicted << ',' << std::fixed << std::setprecision(4) << confidence << '\n';
            pre_ms.push_back(f->preprocess_ms);
            inf_ms.push_back(f->inference_ms);
            e2e_ms.push_back(ms_since(f->start));  // includes time spent waiting in the queues

            if (auto it = labels.find(f->name); it != labels.end()) {
                ++labeled;
                correct += (it->second == predicted);
            }
        }
        reader.join();
        inference.join();
        const double total_s = ms_since(t_total) / 1000.0;

        nlohmann::json summary = {
            {"model", args.model},
            {"images", e2e_ms.size()},
            {"ort_intra_op_threads", args.threads},
            {"queue_capacity", args.queue},
            {"throughput_fps", e2e_ms.size() / total_s},
            {"preprocess", stats(pre_ms)},
            {"inference", stats(inf_ms)},
            {"end_to_end", stats(e2e_ms)},
        };
        if (labeled > 0) summary["accuracy_pct"] = 100.0 * correct / labeled;

        fs::create_directories(fs::path(args.summary).parent_path().empty() ? "." : fs::path(args.summary).parent_path());
        std::ofstream(args.summary) << summary.dump(2) << '\n';

        std::cout << std::fixed << std::setprecision(4)
                  << "images: " << e2e_ms.size() << "   throughput: " << std::setprecision(1)
                  << summary["throughput_fps"].get<double>() << " FPS\n" << std::setprecision(4)
                  << "stage          p50 ms     p95 ms     p99 ms\n";
        for (const char* stage : {"preprocess", "inference", "end_to_end"}) {
            std::cout << std::left << std::setw(12) << stage << std::right
                      << std::setw(10) << summary[stage]["p50_ms"].get<double>()
                      << std::setw(11) << summary[stage]["p95_ms"].get<double>()
                      << std::setw(11) << summary[stage]["p99_ms"].get<double>() << '\n';
        }
        if (labeled > 0) std::cout << std::setprecision(2) << "accuracy: " << summary["accuracy_pct"].get<double>() << "% (" << labeled << " labeled)\n";
        std::cout << "wrote " << args.out << " and " << args.summary << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
