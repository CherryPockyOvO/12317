#include "cnz_codec.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rknn_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kHmsVersion = 1;
constexpr uint8_t kHmsMagic[4] = {'H', 'M', 'S', '1'};
std::mutex g_log_mutex;

void log_stdout(const std::string& text, bool flush = false) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::cout << text << "\n";
    if (flush) {
        std::cout.flush();
    }
}

void log_stderr(const std::string& text) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::cerr << text << "\n";
}

struct Shape4 {
    int n = 1;
    int c = 0;
    int h = 0;
    int w = 0;

    size_t count() const {
        return static_cast<size_t>(n) * static_cast<size_t>(c) *
               static_cast<size_t>(h) * static_cast<size_t>(w);
    }
};

struct HyperParams {
    int channels_y = 0;
    int channels_z = 0;
    float quant_step_y = 1.0f;
    float quant_step_z = 1.0f;
    std::string model_variant;
    std::vector<float> z_medians;
};

struct Metadata {
    int source_h = 0;
    int source_w = 0;
    int orig_h = 0;
    int orig_w = 0;
    int padded_h = 0;
    int padded_w = 0;
    Shape4 y_shape;
    Shape4 z_shape;
};

struct TensorNchw {
    Shape4 shape;
    std::vector<float> data;
};

struct StreamPayload {
    uint32_t dtype = cnz::kDtypeInt16;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> payload;
    int32_t min_symbol = 0;
    int32_t max_symbol = 0;
};

struct HyperInferenceResult {
    Metadata metadata;
    TensorNchw y;
    TensorNchw z;
    TensorNchw scales;
    TensorNchw means;
    double timing_preprocess_ms = 0.0;
    double timing_rknn_run_ms = 0.0;
    double timing_output_copy_ms = 0.0;
    double timing_total_ms = 0.0;
};

template <typename T>
void append_le(std::vector<uint8_t>& out, T value) {
    static_assert(std::is_integral<T>::value || std::is_floating_point<T>::value,
                  "append_le only supports scalar values");
    uint8_t bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

std::map<std::string, std::string> parse_args(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) {
            throw std::runtime_error("expected --key argument, got: " + key);
        }
        if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
            args[key] = "true";
        } else {
            args[key] = argv[++i];
        }
    }
    return args;
}

std::string require_arg(const std::map<std::string, std::string>& args, const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end()) {
        throw std::runtime_error("missing required argument: " + key);
    }
    return it->second;
}

std::string optional_arg(
    const std::map<std::string, std::string>& args,
    const std::string& key,
    const std::string& fallback
) {
    const auto it = args.find(key);
    return it == args.end() ? fallback : it->second;
}

int optional_int(const std::map<std::string, std::string>& args, const std::string& key, int fallback) {
    const auto it = args.find(key);
    return it == args.end() ? fallback : std::stoi(it->second);
}

std::string normalize_entropy_effort(const std::string& value) {
    if (value == "fast" || value == "balanced" || value == "max") {
        return value;
    }
    throw std::runtime_error("--entropy-effort must be one of: fast, balanced, max");
}

std::string normalize_y_entropy(const std::string& value) {
    if (value == "gaussian-rans" || value == "zlib") {
        return value;
    }
    throw std::runtime_error("--y-entropy must be one of: gaussian-rans, zlib");
}

std::string read_text_file(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open text file: " + path);
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open binary file: " + path);
    }
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("failed to determine file size: " + path);
    }
    input.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!data.empty()) {
        input.read(reinterpret_cast<char*>(data.data()), size);
    }
    return data;
}

void write_binary_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
}

float extract_float(const std::string& text, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*([-+0-9.eE]+)");
    std::smatch match;
    if (!std::regex_search(text, match, pattern)) {
        throw std::runtime_error("missing numeric JSON key: " + key);
    }
    return std::stof(match[1].str());
}

int extract_int(const std::string& text, const std::string& key) {
    return static_cast<int>(extract_float(text, key));
}

std::string extract_string_optional(const std::string& text, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (!std::regex_search(text, match, pattern)) {
        return "";
    }
    return match[1].str();
}

std::vector<float> extract_float_array(const std::string& text, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
    std::smatch match;
    if (!std::regex_search(text, match, pattern)) {
        throw std::runtime_error("missing float array JSON key: " + key);
    }
    std::vector<float> values;
    const std::string array_text = match[1].str();
    const std::regex number_pattern("[-+0-9.eE]+");
    auto begin = std::sregex_iterator(array_text.begin(), array_text.end(), number_pattern);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) {
        values.push_back(std::stof(it->str()));
    }
    return values;
}

HyperParams load_params(const std::string& path) {
    const std::string text = read_text_file(path);
    HyperParams params;
    params.channels_y = extract_int(text, "channels_y");
    params.channels_z = extract_int(text, "channels_z");
    params.quant_step_y = extract_float(text, "quant_step_y");
    params.quant_step_z = extract_float(text, "quant_step_z");
    params.model_variant = extract_string_optional(text, "model_variant");
    params.z_medians = extract_float_array(text, "z_medians");
    if (params.channels_y <= 0 || params.channels_z <= 0) {
        throw std::runtime_error("channels_y/channels_z must be positive");
    }
    if (params.quant_step_y <= 0.0f || params.quant_step_z <= 0.0f) {
        throw std::runtime_error("quant steps must be positive");
    }
    if (params.z_medians.size() != static_cast<size_t>(params.channels_z)) {
        throw std::runtime_error("z_medians count does not match channels_z");
    }
    return params;
}

std::string json_escape(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (char ch : value) {
        if (ch == '\\' || ch == '"') {
            out.push_back('\\');
        }
        out.push_back(ch);
    }
    return out;
}

std::vector<float> make_input_tensor(
    const cv::Mat& image_bgr,
    int width,
    int height,
    rknn_tensor_format fmt
) {
    cv::Mat resized;
    cv::resize(image_bgr, resized, cv::Size(width, height), 0.0, 0.0, cv::INTER_CUBIC);
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

    if (fmt == RKNN_TENSOR_NHWC) {
        std::vector<float> input(static_cast<size_t>(height) * static_cast<size_t>(width) * 3);
        size_t offset = 0;
        for (int h = 0; h < height; ++h) {
            const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(h);
            for (int w = 0; w < width; ++w) {
                input[offset++] = static_cast<float>(row[w][0]) / 255.0f;
                input[offset++] = static_cast<float>(row[w][1]) / 255.0f;
                input[offset++] = static_cast<float>(row[w][2]) / 255.0f;
            }
        }
        return input;
    }

    std::vector<float> input(3 * static_cast<size_t>(height) * static_cast<size_t>(width));
    const size_t plane = static_cast<size_t>(height) * static_cast<size_t>(width);
    for (int h = 0; h < height; ++h) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(h);
        for (int w = 0; w < width; ++w) {
            const size_t i = static_cast<size_t>(h) * static_cast<size_t>(width) + static_cast<size_t>(w);
            input[i] = static_cast<float>(row[w][0]) / 255.0f;
            input[plane + i] = static_cast<float>(row[w][1]) / 255.0f;
            input[2 * plane + i] = static_cast<float>(row[w][2]) / 255.0f;
        }
    }
    return input;
}

Shape4 shape_from_attr(const rknn_tensor_attr& attr, int expected_channels, const std::string& name) {
    if (attr.n_dims != 4) {
        throw std::runtime_error(name + " output must be 4D");
    }
    Shape4 shape;
    if (attr.fmt == RKNN_TENSOR_NHWC) {
        shape.n = attr.dims[0];
        shape.h = attr.dims[1];
        shape.w = attr.dims[2];
        shape.c = attr.dims[3];
    } else {
        shape.n = attr.dims[0];
        shape.c = attr.dims[1];
        shape.h = attr.dims[2];
        shape.w = attr.dims[3];
    }
    if (shape.n != 1 || shape.c != expected_channels || shape.h <= 0 || shape.w <= 0) {
        std::ostringstream msg;
        msg << name << " unexpected shape n=" << shape.n << " c=" << shape.c
            << " h=" << shape.h << " w=" << shape.w
            << " expected_channels=" << expected_channels;
        throw std::runtime_error(msg.str());
    }
    return shape;
}

TensorNchw copy_output_nchw(
    const rknn_output& output,
    const rknn_tensor_attr& attr,
    int expected_channels,
    const std::string& name
) {
    Shape4 shape = shape_from_attr(attr, expected_channels, name);
    const float* src = static_cast<const float*>(output.buf);
    if (src == nullptr) {
        throw std::runtime_error(name + " output buffer is null");
    }

    TensorNchw tensor;
    tensor.shape = shape;
    tensor.data.resize(shape.count());
    if (attr.fmt == RKNN_TENSOR_NHWC) {
        const size_t plane = static_cast<size_t>(shape.h) * static_cast<size_t>(shape.w);
        for (int h = 0; h < shape.h; ++h) {
            for (int w = 0; w < shape.w; ++w) {
                for (int c = 0; c < shape.c; ++c) {
                    const size_t src_i =
                        ((static_cast<size_t>(h) * shape.w + w) * shape.c) + c;
                    const size_t dst_i = static_cast<size_t>(c) * plane +
                                         static_cast<size_t>(h) * shape.w +
                                         static_cast<size_t>(w);
                    tensor.data[dst_i] = src[src_i];
                }
            }
        }
    } else {
        std::copy(src, src + tensor.data.size(), tensor.data.begin());
    }
    return tensor;
}

std::vector<int32_t> quantize_y(
    const TensorNchw& y,
    const TensorNchw& means,
    float quant_step
) {
    if (y.shape.count() != means.shape.count()) {
        throw std::runtime_error("y and means_y sizes do not match");
    }
    std::vector<int32_t> symbols(y.data.size());
    for (size_t i = 0; i < y.data.size(); ++i) {
        symbols[i] = cnz::round_to_even((y.data[i] - means.data[i]) / quant_step);
    }
    return symbols;
}

std::vector<int32_t> quantize_z(
    const TensorNchw& z,
    const std::vector<float>& medians,
    float quant_step
) {
    if (medians.size() != static_cast<size_t>(z.shape.c)) {
        throw std::runtime_error("z_medians count does not match z channels");
    }
    const size_t plane = static_cast<size_t>(z.shape.h) * static_cast<size_t>(z.shape.w);
    std::vector<int32_t> symbols(z.data.size());
    for (int c = 0; c < z.shape.c; ++c) {
        const float median = medians[static_cast<size_t>(c)];
        for (size_t i = 0; i < plane; ++i) {
            const size_t offset = static_cast<size_t>(c) * plane + i;
            symbols[offset] = cnz::round_to_even((z.data[offset] - median) / quant_step);
        }
    }
    return symbols;
}

StreamPayload encode_stream(
    const std::vector<int32_t>& symbols,
    uint32_t codec,
    int zlib_level,
    const std::string& entropy_effort
) {
    if (symbols.empty()) {
        throw std::runtime_error("cannot encode empty symbol stream");
    }
    StreamPayload stream;
    auto minmax = std::minmax_element(symbols.begin(), symbols.end());
    stream.min_symbol = *minmax.first;
    stream.max_symbol = *minmax.second;

    const uint32_t narrowest_fixed_dtype =
        cnz::can_store_int8(symbols) ? cnz::kDtypeInt8 :
        (cnz::can_store_int16(symbols) ? cnz::kDtypeInt16 : cnz::kDtypeInt32);

    std::vector<uint32_t> candidate_dtypes;
    if (entropy_effort == "fast") {
        candidate_dtypes.push_back(narrowest_fixed_dtype);
    } else if (entropy_effort == "max") {
        candidate_dtypes.push_back(cnz::kDtypeDeltaZigZagVarint);
        candidate_dtypes.push_back(cnz::kDtypeZigZagVarint);
        if (cnz::can_store_int8(symbols)) {
            candidate_dtypes.push_back(cnz::kDtypeInt8);
        }
        if (cnz::can_store_int16(symbols)) {
            candidate_dtypes.push_back(cnz::kDtypeInt16);
        }
        candidate_dtypes.push_back(cnz::kDtypeInt32);
    } else {
        candidate_dtypes.push_back(narrowest_fixed_dtype);
        candidate_dtypes.push_back(cnz::kDtypeDeltaZigZagVarint);
        candidate_dtypes.push_back(cnz::kDtypeZigZagVarint);
    }

    bool have_best = false;
    for (uint32_t dtype : candidate_dtypes) {
        StreamPayload candidate;
        candidate.min_symbol = stream.min_symbol;
        candidate.max_symbol = stream.max_symbol;
        candidate.dtype = dtype;
        candidate.raw = cnz::pack_symbols_bytes(symbols, dtype);
        candidate.payload = cnz::compress_raw_bytes(candidate.raw, codec, zlib_level);
        if (!have_best ||
            candidate.payload.size() < stream.payload.size() ||
            (candidate.payload.size() == stream.payload.size() && candidate.raw.size() < stream.raw.size())) {
            stream = std::move(candidate);
            have_best = true;
        }
    }
    return stream;
}

StreamPayload encode_y_stream(
    const std::vector<int32_t>& symbols,
    const TensorNchw& scales,
    float quant_step,
    const std::string& y_entropy,
    uint32_t codec,
    int zlib_level,
    const std::string& entropy_effort
) {
    if (y_entropy == "zlib") {
        return encode_stream(symbols, codec, zlib_level, entropy_effort);
    }
    if (scales.shape.count() != symbols.size()) {
        throw std::runtime_error("scales_y and y_symbols sizes do not match");
    }
    const auto encoded = cnz::encode_gaussian_rans(
        symbols,
        scales.data.data(),
        scales.shape.c,
        scales.shape.h,
        scales.shape.w,
        quant_step
    );
    StreamPayload stream;
    stream.dtype = cnz::kDtypeGaussianRans;
    stream.payload = encoded.payload;
    stream.min_symbol = encoded.min_symbol;
    stream.max_symbol = encoded.max_symbol;
    const uint32_t raw_dtype =
        cnz::can_store_int8(symbols) ? cnz::kDtypeInt8 :
        (cnz::can_store_int16(symbols) ? cnz::kDtypeInt16 : cnz::kDtypeInt32);
    stream.raw = cnz::pack_symbols_bytes(symbols, raw_dtype);
    return stream;
}

std::string build_header_json(
    const Metadata& metadata,
    const HyperParams& params,
    const StreamPayload& y,
    const StreamPayload& z,
    uint32_t codec,
    const std::string& y_entropy
) {
    std::ostringstream out;
    out << "{";
    out << "\"format\":\"compressai-nano-hyper-ms-cpp-v1\",";
    out << "\"model_variant\":\"" << json_escape(params.model_variant) << "\",";
    out << "\"model_type\":\"mean_scale_hyperprior\",";
    out << "\"source_h\":" << metadata.source_h << ",";
    out << "\"source_w\":" << metadata.source_w << ",";
    out << "\"orig_h\":" << metadata.orig_h << ",";
    out << "\"orig_w\":" << metadata.orig_w << ",";
    out << "\"padded_h\":" << metadata.padded_h << ",";
    out << "\"padded_w\":" << metadata.padded_w << ",";
    out << "\"y_shape\":[1," << metadata.y_shape.c << "," << metadata.y_shape.h << "," << metadata.y_shape.w << "],";
    out << "\"z_shape\":[1," << metadata.z_shape.c << "," << metadata.z_shape.h << "," << metadata.z_shape.w << "],";
    out << "\"channels_y\":" << params.channels_y << ",";
    out << "\"channels_z\":" << params.channels_z << ",";
    out << "\"quant_step_y\":" << params.quant_step_y << ",";
    out << "\"quant_step_z\":" << params.quant_step_z << ",";
    out << "\"codec\":\"" << cnz::codec_name(codec) << "\",";
    out << "\"y_entropy\":\"" << json_escape(y_entropy) << "\",";
    out << "\"y_dtype\":\"" << cnz::dtype_name(y.dtype) << "\",";
    out << "\"z_dtype\":\"" << cnz::dtype_name(z.dtype) << "\",";
    out << "\"y_symbol_min\":" << y.min_symbol << ",";
    out << "\"y_symbol_max\":" << y.max_symbol << ",";
    out << "\"z_symbol_min\":" << z.min_symbol << ",";
    out << "\"z_symbol_max\":" << z.max_symbol << ",";
    out << "\"y_raw_size\":" << y.raw.size() << ",";
    out << "\"z_raw_size\":" << z.raw.size() << ",";
    out << "\"y_payload_size\":" << y.payload.size() << ",";
    out << "\"z_payload_size\":" << z.payload.size();
    out << "}";
    return out.str();
}

std::vector<uint8_t> build_hms_file(
    const std::string& header_json,
    const StreamPayload& y,
    const StreamPayload& z,
    uint32_t codec
) {
    std::vector<uint8_t> output;
    output.insert(output.end(), kHmsMagic, kHmsMagic + 4);
    append_le<uint32_t>(output, kHmsVersion);
    append_le<uint32_t>(output, static_cast<uint32_t>(header_json.size()));
    append_le<uint32_t>(output, codec);
    append_le<uint32_t>(output, y.dtype);
    append_le<uint32_t>(output, z.dtype);
    append_le<uint64_t>(output, static_cast<uint64_t>(y.raw.size()));
    append_le<uint64_t>(output, static_cast<uint64_t>(z.raw.size()));
    append_le<uint64_t>(output, static_cast<uint64_t>(y.payload.size()));
    append_le<uint64_t>(output, static_cast<uint64_t>(z.payload.size()));
    output.insert(output.end(), header_json.begin(), header_json.end());
    output.insert(output.end(), y.payload.begin(), y.payload.end());
    output.insert(output.end(), z.payload.begin(), z.payload.end());
    return output;
}

rknn_core_mask parse_core_mask(const std::string& value) {
    if (value == "auto") return RKNN_NPU_CORE_AUTO;
    if (value == "0" || value == "core0") return RKNN_NPU_CORE_0;
    if (value == "1" || value == "core1") return RKNN_NPU_CORE_1;
    if (value == "2" || value == "core2") return RKNN_NPU_CORE_2;
    if (value == "0,1" || value == "01") return RKNN_NPU_CORE_0_1;
    // This RKNN header has no RKNN_NPU_CORE_1_2 enum, but core masks are bit values.
    if (value == "1,2" || value == "12") return static_cast<rknn_core_mask>(RKNN_NPU_CORE_1 | RKNN_NPU_CORE_2);
    if (value == "0,1,2" || value == "012" || value == "all") return RKNN_NPU_CORE_0_1_2;
    throw std::runtime_error("unknown --core-mask value: " + value);
}

void check_rknn(int ret, const std::string& what) {
    if (ret != RKNN_SUCC) {
        throw std::runtime_error(what + " failed, ret=" + std::to_string(ret));
    }
}

double elapsed_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool has_arg(const std::map<std::string, std::string>& args, const std::string& key) {
    return args.find(key) != args.end();
}

std::string trim(const std::string& text);

bool optional_bool(const std::map<std::string, std::string>& args, const std::string& key, bool fallback) {
    const auto it = args.find(key);
    if (it == args.end()) {
        return fallback;
    }
    const std::string value = it->second;
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string quote_json(const std::string& text) {
    return "\"" + json_escape(text) + "\"";
}

std::string path_string(const std::filesystem::path& path) {
    return path.generic_string();
}

std::string zero_padded_index(int index, int width = 8) {
    std::ostringstream out;
    out << std::setw(width) << std::setfill('0') << index;
    return out.str();
}

std::vector<std::string> split_csv(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (!item.empty()) {
            items.push_back(item);
        }
    }
    if (items.empty()) {
        items.push_back("auto");
    }
    return items;
}

std::vector<std::string> split_tabs(const std::string& text) {
    std::vector<std::string> items;
    size_t start = 0;
    while (true) {
        const size_t pos = text.find('\t', start);
        if (pos == std::string::npos) {
            items.push_back(text.substr(start));
            break;
        }
        items.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    return items;
}

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return closed_ || capacity_ == 0 || queue_.size() < capacity_; });
        if (closed_) {
            return false;
        }
        queue_.push_back(std::move(item));
        not_empty_.notify_one();
        return true;
    }

    bool pop(T& item) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) {
            return false;
        }
        item = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return true;
    }

    void close(bool discard = false) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (discard) {
                queue_.clear();
            }
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    size_t capacity_;
    std::deque<T> queue_;
    bool closed_ = false;
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
};

struct CompressStats {
    Metadata metadata;
    Shape4 y_shape;
    Shape4 z_shape;
    std::string y_dtype;
    std::string z_dtype;
    int32_t y_min = 0;
    int32_t y_max = 0;
    int32_t z_min = 0;
    int32_t z_max = 0;
    size_t payload_size = 0;
    double timing_preprocess_ms = 0.0;
    double timing_rknn_run_ms = 0.0;
    double timing_post_encode_ms = 0.0;
    double timing_total_ms = 0.0;
};

struct BatchItem {
    std::string input;
    std::string output;
};

std::string trim(const std::string& text) {
    const auto begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const auto end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::string stem_for_path(const std::string& path) {
    return std::filesystem::path(path).stem().string();
}

std::vector<BatchItem> read_batch_items(
    const std::string& list_path,
    const std::string& output_dir
) {
    std::ifstream input(list_path);
    if (!input) {
        throw std::runtime_error("failed to open input list: " + list_path);
    }

    std::vector<BatchItem> items;
    std::string line;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::string in_path;
        std::string out_path;
        const auto tab = line.find('\t');
        if (tab != std::string::npos) {
            in_path = trim(line.substr(0, tab));
            out_path = trim(line.substr(tab + 1));
        } else {
            in_path = line;
        }
        if (out_path.empty()) {
            if (output_dir.empty()) {
                throw std::runtime_error("input-list lines without output path require --output-dir");
            }
            out_path = (std::filesystem::path(output_dir) / (stem_for_path(in_path) + ".hms")).string();
        }
        items.push_back(BatchItem{in_path, out_path});
    }
    if (items.empty()) {
        throw std::runtime_error("input list is empty: " + list_path);
    }
    return items;
}

CompressStats encode_inference_to_file(
    const HyperInferenceResult& inference,
    const HyperParams& params,
    const std::string& output_path,
    uint32_t codec,
    int zlib_level,
    const std::string& entropy_effort,
    const std::string& y_entropy
) {
    const auto t_post0 = std::chrono::steady_clock::now();
    const auto y_symbols = quantize_y(inference.y, inference.means, params.quant_step_y);
    const auto z_symbols = quantize_z(inference.z, params.z_medians, params.quant_step_z);
    const StreamPayload y_stream = encode_y_stream(
        y_symbols,
        inference.scales,
        params.quant_step_y,
        y_entropy,
        codec,
        zlib_level,
        entropy_effort
    );
    const StreamPayload z_stream = encode_stream(z_symbols, codec, zlib_level, entropy_effort);
    const std::string header_json = build_header_json(
        inference.metadata,
        params,
        y_stream,
        z_stream,
        codec,
        y_entropy
    );
    const auto hms = build_hms_file(header_json, y_stream, z_stream, codec);

    const auto parent = std::filesystem::path(output_path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    write_binary_file(output_path, hms);
    const auto t_post1 = std::chrono::steady_clock::now();

    CompressStats stats;
    stats.metadata = inference.metadata;
    stats.y_shape = inference.y.shape;
    stats.z_shape = inference.z.shape;
    stats.y_dtype = cnz::dtype_name(y_stream.dtype);
    stats.z_dtype = cnz::dtype_name(z_stream.dtype);
    stats.y_min = y_stream.min_symbol;
    stats.y_max = y_stream.max_symbol;
    stats.z_min = z_stream.min_symbol;
    stats.z_max = z_stream.max_symbol;
    stats.payload_size = hms.size();
    stats.timing_preprocess_ms = inference.timing_preprocess_ms;
    stats.timing_rknn_run_ms = inference.timing_rknn_run_ms;
    stats.timing_post_encode_ms = elapsed_ms(t_post0, t_post1);
    stats.timing_total_ms = inference.timing_total_ms + stats.timing_post_encode_ms;
    return stats;
}

class RknnHyperCompressor {
public:
    RknnHyperCompressor(
        const std::string& rknn_path,
        const std::string& params_path,
        int width,
        int height,
        const std::string& core_mask_arg,
        uint32_t codec,
        int zlib_level,
        const std::string& entropy_effort,
        const std::string& y_entropy
    )
        : params_(load_params(params_path)),
          width_(width),
          height_(height),
          codec_(codec),
          zlib_level_(zlib_level),
          entropy_effort_(entropy_effort),
          y_entropy_(y_entropy) {
        model_data_ = read_binary_file(rknn_path);
        check_rknn(rknn_init(&ctx_, const_cast<uint8_t*>(model_data_.data()), model_data_.size(), 0, nullptr), "rknn_init");
        check_rknn(rknn_set_core_mask(ctx_, parse_core_mask(core_mask_arg)), "rknn_set_core_mask");

        check_rknn(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_)), "query io num");
        if (io_num_.n_input != 1 || io_num_.n_output < 4) {
            throw std::runtime_error("expected 1 input and at least 4 outputs");
        }

        rknn_tensor_attr input_attr{};
        input_attr.index = 0;
        check_rknn(rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr)), "query input attr");
        input_fmt_ = input_attr.fmt == RKNN_TENSOR_NHWC ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;

        output_attrs_.resize(io_num_.n_output);
        for (uint32_t i = 0; i < io_num_.n_output; ++i) {
            output_attrs_[i].index = i;
            check_rknn(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr)),
                       "query output attr");
        }
    }

    ~RknnHyperCompressor() {
        if (ctx_ != 0) {
            rknn_destroy(ctx_);
        }
    }

    RknnHyperCompressor(const RknnHyperCompressor&) = delete;
    RknnHyperCompressor& operator=(const RknnHyperCompressor&) = delete;

    CompressStats compress_one(const std::string& input_path, const std::string& output_path) {
        std::vector<rknn_output> outputs(io_num_.n_output);
        bool outputs_acquired = false;
        try {
            const auto total_t0 = std::chrono::steady_clock::now();
            cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
            if (image.empty()) {
                throw std::runtime_error("failed to read image: " + input_path);
            }

            Metadata metadata;
            metadata.source_h = image.rows;
            metadata.source_w = image.cols;
            metadata.orig_h = height_;
            metadata.orig_w = width_;
            metadata.padded_h = height_;
            metadata.padded_w = width_;

            const auto t_pre0 = std::chrono::steady_clock::now();
            std::vector<float> input_tensor = make_input_tensor(image, width_, height_, input_fmt_);
            const auto t_pre1 = std::chrono::steady_clock::now();

            rknn_input input{};
            input.index = 0;
            input.type = RKNN_TENSOR_FLOAT32;
            input.fmt = input_fmt_;
            input.size = input_tensor.size() * sizeof(float);
            input.buf = input_tensor.data();
            check_rknn(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");

            const auto t_run0 = std::chrono::steady_clock::now();
            check_rknn(rknn_run(ctx_, nullptr), "rknn_run");
            const auto t_run1 = std::chrono::steady_clock::now();

            for (uint32_t i = 0; i < io_num_.n_output; ++i) {
                outputs[i].want_float = 1;
                outputs[i].is_prealloc = 0;
            }
            check_rknn(rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr), "rknn_outputs_get");
            outputs_acquired = true;

            const auto t_post0 = std::chrono::steady_clock::now();
            TensorNchw y = copy_output_nchw(outputs[0], output_attrs_[0], params_.channels_y, "y");
            TensorNchw z = copy_output_nchw(outputs[1], output_attrs_[1], params_.channels_z, "z");
            TensorNchw scales = copy_output_nchw(outputs[2], output_attrs_[2], params_.channels_y, "scales_y");
            TensorNchw means = copy_output_nchw(outputs[3], output_attrs_[3], params_.channels_y, "means_y");
            metadata.y_shape = y.shape;
            metadata.z_shape = z.shape;

            const auto y_symbols = quantize_y(y, means, params_.quant_step_y);
            const auto z_symbols = quantize_z(z, params_.z_medians, params_.quant_step_z);
            const StreamPayload y_stream = encode_y_stream(
                y_symbols,
                scales,
                params_.quant_step_y,
                y_entropy_,
                codec_,
                zlib_level_,
                entropy_effort_
            );
            const StreamPayload z_stream = encode_stream(z_symbols, codec_, zlib_level_, entropy_effort_);
            const std::string header_json = build_header_json(
                metadata,
                params_,
                y_stream,
                z_stream,
                codec_,
                y_entropy_
            );
            const auto hms = build_hms_file(header_json, y_stream, z_stream, codec_);

            const auto parent = std::filesystem::path(output_path).parent_path();
            if (!parent.empty()) {
                std::filesystem::create_directories(parent);
            }
            write_binary_file(output_path, hms);
            const auto t_post1 = std::chrono::steady_clock::now();

            rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
            outputs_acquired = false;

            const auto total_t1 = std::chrono::steady_clock::now();
            CompressStats stats;
            stats.metadata = metadata;
            stats.y_shape = y.shape;
            stats.z_shape = z.shape;
            stats.y_dtype = cnz::dtype_name(y_stream.dtype);
            stats.z_dtype = cnz::dtype_name(z_stream.dtype);
            stats.y_min = y_stream.min_symbol;
            stats.y_max = y_stream.max_symbol;
            stats.z_min = z_stream.min_symbol;
            stats.z_max = z_stream.max_symbol;
            stats.payload_size = hms.size();
            stats.timing_preprocess_ms = elapsed_ms(t_pre0, t_pre1);
            stats.timing_rknn_run_ms = elapsed_ms(t_run0, t_run1);
            stats.timing_post_encode_ms = elapsed_ms(t_post0, t_post1);
            stats.timing_total_ms = elapsed_ms(total_t0, total_t1);
            return stats;
        } catch (...) {
            if (outputs_acquired && !outputs.empty()) {
                rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
            }
            throw;
        }
    }

    HyperInferenceResult infer_mat(const cv::Mat& image) {
        if (image.empty()) {
            throw std::runtime_error("cannot compress empty image tile");
        }

        std::vector<rknn_output> outputs(io_num_.n_output);
        bool outputs_acquired = false;
        try {
            const auto total_t0 = std::chrono::steady_clock::now();
            Metadata metadata;
            metadata.source_h = image.rows;
            metadata.source_w = image.cols;
            metadata.orig_h = height_;
            metadata.orig_w = width_;
            metadata.padded_h = height_;
            metadata.padded_w = width_;

            const auto t_pre0 = std::chrono::steady_clock::now();
            std::vector<float> input_tensor = make_input_tensor(image, width_, height_, input_fmt_);
            const auto t_pre1 = std::chrono::steady_clock::now();

            rknn_input input{};
            input.index = 0;
            input.type = RKNN_TENSOR_FLOAT32;
            input.fmt = input_fmt_;
            input.size = input_tensor.size() * sizeof(float);
            input.buf = input_tensor.data();
            check_rknn(rknn_inputs_set(ctx_, 1, &input), "rknn_inputs_set");

            const auto t_run0 = std::chrono::steady_clock::now();
            check_rknn(rknn_run(ctx_, nullptr), "rknn_run");
            const auto t_run1 = std::chrono::steady_clock::now();

            for (uint32_t i = 0; i < io_num_.n_output; ++i) {
                outputs[i].want_float = 1;
                outputs[i].is_prealloc = 0;
            }
            check_rknn(rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr), "rknn_outputs_get");
            outputs_acquired = true;

            const auto t_copy0 = std::chrono::steady_clock::now();
            TensorNchw y = copy_output_nchw(outputs[0], output_attrs_[0], params_.channels_y, "y");
            TensorNchw z = copy_output_nchw(outputs[1], output_attrs_[1], params_.channels_z, "z");
            TensorNchw scales = copy_output_nchw(outputs[2], output_attrs_[2], params_.channels_y, "scales_y");
            TensorNchw means = copy_output_nchw(outputs[3], output_attrs_[3], params_.channels_y, "means_y");
            metadata.y_shape = y.shape;
            metadata.z_shape = z.shape;
            const auto t_copy1 = std::chrono::steady_clock::now();

            rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
            outputs_acquired = false;

            const auto total_t1 = std::chrono::steady_clock::now();
            HyperInferenceResult result;
            result.metadata = metadata;
            result.y = std::move(y);
            result.z = std::move(z);
            result.scales = std::move(scales);
            result.means = std::move(means);
            result.timing_preprocess_ms = elapsed_ms(t_pre0, t_pre1);
            result.timing_rknn_run_ms = elapsed_ms(t_run0, t_run1);
            result.timing_output_copy_ms = elapsed_ms(t_copy0, t_copy1);
            result.timing_total_ms = elapsed_ms(total_t0, total_t1);
            return result;
        } catch (...) {
            if (outputs_acquired && !outputs.empty()) {
                rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
            }
            throw;
        }
    }

    CompressStats compress_mat(const cv::Mat& image, const std::string& output_path) {
        const auto inference = infer_mat(image);
        return encode_inference_to_file(
            inference,
            params_,
            output_path,
            codec_,
            zlib_level_,
            entropy_effort_,
            y_entropy_
        );
    }

private:
    HyperParams params_;
    int width_ = 512;
    int height_ = 512;
    uint32_t codec_ = cnz::kCodecZlib;
    int zlib_level_ = 6;
    std::string entropy_effort_ = "balanced";
    std::string y_entropy_ = "gaussian-rans";
    rknn_context ctx_ = 0;
    rknn_input_output_num io_num_{};
    rknn_tensor_format input_fmt_ = RKNN_TENSOR_NHWC;
    std::vector<rknn_tensor_attr> output_attrs_;
    std::vector<uint8_t> model_data_;
};

void print_single_stats(const std::string& output_path, const CompressStats& stats) {
    const double pixels = static_cast<double>(stats.metadata.orig_h) * static_cast<double>(stats.metadata.orig_w);
    const double bpp = pixels > 0.0 ? static_cast<double>(stats.payload_size * 8) / pixels : 0.0;
    std::cout << "saved: " << output_path << "\n";
    std::cout << "source_size: " << stats.metadata.source_w << "x" << stats.metadata.source_h << "\n";
    std::cout << "model_input: " << stats.metadata.orig_w << "x" << stats.metadata.orig_h << "\n";
    std::cout << "y_shape: [1," << stats.y_shape.c << "," << stats.y_shape.h << "," << stats.y_shape.w << "]\n";
    std::cout << "z_shape: [1," << stats.z_shape.c << "," << stats.z_shape.h << "," << stats.z_shape.w << "]\n";
    std::cout << "y_dtype: " << stats.y_dtype << "\n";
    std::cout << "z_dtype: " << stats.z_dtype << "\n";
    std::cout << "y_symbol_min: " << stats.y_min << "\n";
    std::cout << "y_symbol_max: " << stats.y_max << "\n";
    std::cout << "z_symbol_min: " << stats.z_min << "\n";
    std::cout << "z_symbol_max: " << stats.z_max << "\n";
    std::cout << "payload_size: " << stats.payload_size << "\n";
    std::cout << "payload_bpp: " << bpp << "\n";
    std::cout << "timing_preprocess_ms: " << stats.timing_preprocess_ms << "\n";
    std::cout << "timing_rknn_run_ms: " << stats.timing_rknn_run_ms << "\n";
    std::cout << "timing_post_encode_ms: " << stats.timing_post_encode_ms << "\n";
    std::cout << "timing_total_ms: " << stats.timing_total_ms << "\n";
}

struct TileJob {
    int index = 0;
    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;
    std::string output;
};

struct TileInputJob {
    TileJob tile;
    cv::Mat image;
    double crop_ms = 0.0;
    std::chrono::steady_clock::time_point started_at;
};

struct TileEncodeJob {
    TileJob tile;
    HyperInferenceResult inference;
    int npu_worker_id = 0;
    std::string core_mask;
    double crop_ms = 0.0;
    std::chrono::steady_clock::time_point started_at;
};

struct FrameRecord {
    int index = 0;
    int tile_index = 0;
    int tile_x = 0;
    int tile_y = 0;
    int tile_w = 0;
    int tile_h = 0;
    int source_w = 0;
    int source_h = 0;
    int npu_worker_id = 0;
    std::string core_mask;
    std::string hms;
    std::string y_dtype;
    std::string z_dtype;
    size_t bytes = 0;
    double elapsed_ms = 0.0;
    double crop_ms = 0.0;
    double pre_ms = 0.0;
    double rknn_ms = 0.0;
    double copy_ms = 0.0;
    double encode_ms = 0.0;
};

std::vector<int> tile_positions(int length, int tile, int overlap) {
    if (length <= 0 || tile <= 0) {
        throw std::runtime_error("invalid image or tile dimension");
    }
    if (length <= tile) {
        return {0};
    }
    const int stride = tile - std::max(0, overlap);
    if (stride <= 0) {
        throw std::runtime_error("--tile-overlap must be smaller than tile size");
    }
    std::vector<int> positions;
    for (int value = 0; value <= length - tile; value += stride) {
        positions.push_back(value);
    }
    const int last = length - tile;
    if (positions.empty() || positions.back() != last) {
        positions.push_back(last);
    }
    return positions;
}

std::vector<std::string> core_schedule(const std::string& core_masks, int workers_per_core) {
    const auto cores = split_csv(core_masks);
    std::vector<std::string> schedule;
    for (int replica = 0; replica < std::max(1, workers_per_core); ++replica) {
        schedule.insert(schedule.end(), cores.begin(), cores.end());
    }
    return schedule;
}

void write_tiled_manifest(
    const std::filesystem::path& manifest_path,
    const std::string& input_path,
    int source_w,
    int source_h,
    int tile_w,
    int tile_h,
    int tile_overlap,
    const std::vector<std::string>& cores,
    int workers_per_core,
    int queue_depth,
    int crop_workers,
    int entropy_workers,
    const std::vector<FrameRecord>& records,
    double elapsed_sec
) {
    std::ofstream out(manifest_path);
    if (!out) {
        throw std::runtime_error("failed to open manifest for writing: " + path_string(manifest_path));
    }
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"format\": \"rk3588-hyper-hms-tiled-image-v1\",\n";
    out << "  \"input\": " << quote_json(input_path) << ",\n";
    out << "  \"height\": " << tile_h << ",\n";
    out << "  \"width\": " << tile_w << ",\n";
    out << "  \"tile_large_images\": true,\n";
    out << "  \"tile_overlap\": " << tile_overlap << ",\n";
    out << "  \"workers_per_core\": " << workers_per_core << ",\n";
    out << "  \"npu_worker_count\": " << cores.size() << ",\n";
    out << "  \"queue_depth\": " << queue_depth << ",\n";
    out << "  \"crop_workers\": " << crop_workers << ",\n";
    out << "  \"entropy_workers\": " << entropy_workers << ",\n";
    out << "  \"core_masks\": [";
    for (size_t i = 0; i < cores.size(); ++i) {
        if (i) out << ", ";
        out << quote_json(cores[i]);
    }
    out << "],\n";
    out << "  \"image_count\": 1,\n";
    out << "  \"frame_count\": " << records.size() << ",\n";
    out << "  \"elapsed_sec\": " << elapsed_sec << ",\n";
    out << "  \"images\": [\n";
    out << "    {\n";
    out << "      \"image_id\": 0,\n";
    out << "      \"source\": " << quote_json(std::filesystem::path(input_path).filename().string()) << ",\n";
    out << "      \"source_h\": " << source_h << ",\n";
    out << "      \"source_w\": " << source_w << ",\n";
    out << "      \"tile_h\": " << tile_h << ",\n";
    out << "      \"tile_w\": " << tile_w << ",\n";
    out << "      \"tile_overlap\": " << tile_overlap << ",\n";
    out << "      \"stride_h\": " << (tile_h - tile_overlap) << ",\n";
    out << "      \"stride_w\": " << (tile_w - tile_overlap) << ",\n";
    out << "      \"tile_count\": " << records.size() << "\n";
    out << "    }\n";
    out << "  ],\n";
    out << "  \"frames\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        out << "    {\n";
        out << "      \"index\": " << record.index << ",\n";
        out << "      \"image_id\": 0,\n";
        out << "      \"tile_index\": " << record.tile_index << ",\n";
        out << "      \"source\": " << quote_json(std::filesystem::path(input_path).filename().string()) << ",\n";
        out << "      \"hms\": " << quote_json(record.hms) << ",\n";
        out << "      \"y_dtype\": " << quote_json(record.y_dtype) << ",\n";
        out << "      \"z_dtype\": " << quote_json(record.z_dtype) << ",\n";
        out << "      \"core_mask\": " << quote_json(record.core_mask) << ",\n";
        out << "      \"npu_worker_id\": " << record.npu_worker_id << ",\n";
        out << "      \"source_h\": " << record.source_h << ",\n";
        out << "      \"source_w\": " << record.source_w << ",\n";
        out << "      \"orig_h\": " << tile_h << ",\n";
        out << "      \"orig_w\": " << tile_w << ",\n";
        out << "      \"padded_h\": " << tile_h << ",\n";
        out << "      \"padded_w\": " << tile_w << ",\n";
        out << "      \"tile_x\": " << record.tile_x << ",\n";
        out << "      \"tile_y\": " << record.tile_y << ",\n";
        out << "      \"tile_h\": " << record.tile_h << ",\n";
        out << "      \"tile_w\": " << record.tile_w << ",\n";
        out << "      \"bytes\": " << record.bytes << ",\n";
        out << "      \"elapsed_sec\": " << (record.elapsed_ms / 1000.0) << ",\n";
        out << "      \"crop_ms\": " << record.crop_ms << ",\n";
        out << "      \"pre_ms\": " << record.pre_ms << ",\n";
        out << "      \"rknn_ms\": " << record.rknn_ms << ",\n";
        out << "      \"copy_ms\": " << record.copy_ms << ",\n";
        out << "      \"encode_ms\": " << record.encode_ms << "\n";
        out << "    }" << (i + 1 == records.size() ? "\n" : ",\n");
    }
    out << "  ]\n";
    out << "}\n";
}

using RknnCompressorPool = std::vector<std::unique_ptr<RknnHyperCompressor>>;

int run_tiled_cpp(
    const std::map<std::string, std::string>& args,
    RknnCompressorPool* persistent_compressors = nullptr,
    const HyperParams* persistent_entropy_params = nullptr,
    const std::function<void()>& npu_begin_callback = {},
    const std::function<void()>& npu_done_callback = {}
) {
    const std::string input_path = require_arg(args, "--input");
    const std::filesystem::path output_dir = require_arg(args, "--output");
    const std::string rknn_path = require_arg(args, "--rknn");
    const std::string params_path = require_arg(args, "--params");
    const int tile_w = optional_int(args, "--width", 512);
    const int tile_h = optional_int(args, "--height", 512);
    const int tile_overlap = optional_int(args, "--tile-overlap", 4);
    const int workers_per_core = optional_int(args, "--workers-per-core", 4);
    const int queue_depth = optional_int(args, "--queue-depth", 128);
    const int crop_workers = optional_int(args, "--crop-workers", 4);
    const int entropy_workers = optional_int(args, "--entropy-workers", 6);
    const std::string core_masks = optional_arg(args, "--core-masks", optional_arg(args, "--core-mask", "0,1,2"));
    const uint32_t codec = cnz::codec_from_name(optional_arg(args, "--codec", "zlib"));
    const int zlib_level = optional_int(args, "--zlib-level", 6);
    const std::string entropy_effort = normalize_entropy_effort(optional_arg(args, "--entropy-effort", "balanced"));
    const std::string y_entropy = normalize_y_entropy(optional_arg(args, "--y-entropy", "gaussian-rans"));

    if (workers_per_core <= 0) {
        throw std::runtime_error("--workers-per-core must be > 0");
    }
    if (queue_depth <= 0) {
        throw std::runtime_error("--queue-depth must be > 0");
    }
    if (crop_workers <= 0) {
        throw std::runtime_error("--crop-workers must be > 0");
    }
    if (entropy_workers <= 0) {
        throw std::runtime_error("--entropy-workers must be > 0");
    }

    cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("failed to read image: " + input_path);
    }
    const int source_h = image.rows;
    const int source_w = image.cols;

    std::filesystem::create_directories(output_dir / "frames");

    const auto xs = tile_positions(source_w, tile_w, tile_overlap);
    const auto ys = tile_positions(source_h, tile_h, tile_overlap);
    std::vector<TileJob> jobs;
    int index = 0;
    for (int y : ys) {
        for (int x : xs) {
            const int w = std::min(tile_w, source_w - x);
            const int h = std::min(tile_h, source_h - y);
            const auto out = output_dir / "frames" / (zero_padded_index(index) + ".hms");
            jobs.push_back(TileJob{index, x, y, w, h, path_string(out)});
            ++index;
        }
    }

    const auto cores = core_schedule(core_masks, workers_per_core);
    HyperParams local_entropy_params;
    const HyperParams* entropy_params = persistent_entropy_params;
    if (entropy_params == nullptr) {
        local_entropy_params = load_params(params_path);
        entropy_params = &local_entropy_params;
    }
    if (persistent_compressors != nullptr && persistent_compressors->size() != cores.size()) {
        throw std::runtime_error("persistent RKNN compressor count does not match NPU worker count");
    }
    BoundedQueue<TileJob> crop_queue(static_cast<size_t>(queue_depth));
    BoundedQueue<TileInputJob> npu_queue(static_cast<size_t>(queue_depth));
    BoundedQueue<TileEncodeJob> entropy_queue(static_cast<size_t>(std::max(queue_depth, entropy_workers * 4)));
    std::vector<FrameRecord> records;
    std::vector<std::string> errors;
    std::mutex records_mutex;
    std::mutex errors_mutex;
    std::atomic<bool> abort_requested{false};

    auto crop_worker = [&](int worker_id) {
        try {
            TileJob job;
            while (!abort_requested.load() && crop_queue.pop(job)) {
                const auto t0 = std::chrono::steady_clock::now();
                TileInputJob input_job;
                input_job.tile = job;
                input_job.started_at = t0;
                input_job.image = image(cv::Rect(job.x, job.y, job.w, job.h)).clone();
                const auto t1 = std::chrono::steady_clock::now();
                input_job.crop_ms = elapsed_ms(t0, t1);
                if (!npu_queue.push(std::move(input_job))) {
                    break;
                }
            }
        } catch (const std::exception& exc) {
            abort_requested.store(true);
            crop_queue.close(true);
            npu_queue.close(true);
            entropy_queue.close(true);
            std::lock_guard<std::mutex> lock(errors_mutex);
            errors.push_back("crop worker " + std::to_string(worker_id) + ": " + exc.what());
        }
    };

    auto npu_worker = [&](int worker_id, const std::string& core_mask) {
        try {
            std::unique_ptr<RknnHyperCompressor> local_compressor;
            RknnHyperCompressor* compressor = nullptr;
            if (persistent_compressors != nullptr) {
                compressor = (*persistent_compressors)[static_cast<size_t>(worker_id)].get();
            } else {
                local_compressor = std::make_unique<RknnHyperCompressor>(
                    rknn_path,
                    params_path,
                    tile_w,
                    tile_h,
                    core_mask,
                    codec,
                    zlib_level,
                    entropy_effort,
                    y_entropy
                );
                compressor = local_compressor.get();
            }
            TileInputJob job;
            while (!abort_requested.load() && npu_queue.pop(job)) {
                TileEncodeJob encode_job;
                encode_job.tile = job.tile;
                encode_job.inference = compressor->infer_mat(job.image);
                encode_job.npu_worker_id = worker_id;
                encode_job.core_mask = core_mask;
                encode_job.crop_ms = job.crop_ms;
                encode_job.started_at = job.started_at;
                if (!entropy_queue.push(std::move(encode_job))) {
                    break;
                }
            }
        } catch (const std::exception& exc) {
            abort_requested.store(true);
            crop_queue.close(true);
            npu_queue.close(true);
            entropy_queue.close(true);
            std::lock_guard<std::mutex> lock(errors_mutex);
            errors.push_back("npu worker " + std::to_string(worker_id) + " core=" + core_mask + ": " + exc.what());
        }
    };

    auto entropy_worker = [&](int worker_id) {
        try {
            TileEncodeJob job;
            while (!abort_requested.load() && entropy_queue.pop(job)) {
                const auto stats = encode_inference_to_file(
                    job.inference,
                    *entropy_params,
                    job.tile.output,
                    codec,
                    zlib_level,
                    entropy_effort,
                    y_entropy
                );
                const auto t1 = std::chrono::steady_clock::now();

                FrameRecord record;
                record.index = job.tile.index;
                record.tile_index = job.tile.index;
                record.tile_x = job.tile.x;
                record.tile_y = job.tile.y;
                record.tile_w = job.tile.w;
                record.tile_h = job.tile.h;
                record.source_w = source_w;
                record.source_h = source_h;
                record.npu_worker_id = job.npu_worker_id;
                record.core_mask = job.core_mask;
                record.hms = path_string(std::filesystem::relative(job.tile.output, output_dir));
                record.y_dtype = stats.y_dtype;
                record.z_dtype = stats.z_dtype;
                record.bytes = stats.payload_size;
                record.elapsed_ms = elapsed_ms(job.started_at, t1);
                record.crop_ms = job.crop_ms;
                record.pre_ms = stats.timing_preprocess_ms;
                record.rknn_ms = stats.timing_rknn_run_ms;
                record.copy_ms = job.inference.timing_output_copy_ms;
                record.encode_ms = stats.timing_post_encode_ms;

                int done = 0;
                {
                    std::lock_guard<std::mutex> lock(records_mutex);
                    records.push_back(record);
                    done = static_cast<int>(records.size());
                }
                std::ostringstream log;
                log << "[" << done << "/" << jobs.size() << "] tile " << job.tile.index
                    << " -> " << record.hms
                    << " y_dtype=" << record.y_dtype
                    << " z_dtype=" << record.z_dtype
                    << " core=" << job.core_mask
                    << " npu_worker=" << job.npu_worker_id
                    << " entropy_worker=" << worker_id
                    << " crop_ms=" << job.crop_ms
                    << " pre_ms=" << stats.timing_preprocess_ms
                    << " rknn_ms=" << record.rknn_ms
                    << " copy_ms=" << job.inference.timing_output_copy_ms
                    << " encode_ms=" << stats.timing_post_encode_ms
                    << " total_ms=" << record.elapsed_ms;
                log_stdout(log.str());
            }
        } catch (const std::exception& exc) {
            abort_requested.store(true);
            crop_queue.close(true);
            npu_queue.close(true);
            entropy_queue.close(true);
            std::lock_guard<std::mutex> lock(errors_mutex);
            errors.push_back("entropy worker " + std::to_string(worker_id) + ": " + exc.what());
        }
    };

    log_stdout("input: " + input_path);
    log_stdout("source_size: " + std::to_string(source_w) + "x" + std::to_string(source_h));
    {
        std::ostringstream log;
        log << "tiles: " << jobs.size() << " tile_size=" << tile_w << "x" << tile_h
            << " overlap=" << tile_overlap;
        log_stdout(log.str());
    }
    {
        std::ostringstream log;
        log << "core_masks: " << core_masks << " workers_per_core=" << workers_per_core
            << " npu_workers=" << cores.size() << " queue_depth=" << queue_depth
            << " crop_workers=" << crop_workers
            << " entropy_workers=" << entropy_workers
            << " entropy_effort=" << entropy_effort
            << " zlib_level=" << zlib_level;
        log_stdout(log.str());
    }

    if (npu_begin_callback) {
        npu_begin_callback();
    }
    const auto run_t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> crop_threads;
    std::vector<std::thread> npu_threads;
    std::vector<std::thread> entropy_threads;
    for (int i = 0; i < crop_workers; ++i) {
        crop_threads.emplace_back(crop_worker, i);
    }
    for (int i = 0; i < entropy_workers; ++i) {
        entropy_threads.emplace_back(entropy_worker, i);
    }
    for (size_t i = 0; i < cores.size(); ++i) {
        npu_threads.emplace_back(npu_worker, static_cast<int>(i), cores[i]);
    }
    for (const auto& job : jobs) {
        if (abort_requested.load() || !crop_queue.push(job)) {
            break;
        }
    }
    crop_queue.close();
    for (auto& thread : crop_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    npu_queue.close();
    for (auto& thread : npu_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    if (npu_done_callback) {
        npu_done_callback();
    }
    entropy_queue.close();
    for (auto& thread : entropy_threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    const auto run_t1 = std::chrono::steady_clock::now();

    if (!errors.empty()) {
        for (const auto& error : errors) {
            log_stderr("error: " + error);
        }
        return 2;
    }

    std::sort(records.begin(), records.end(), [](const FrameRecord& a, const FrameRecord& b) {
        return a.index < b.index;
    });
    double sum_crop = 0.0;
    double sum_pre = 0.0;
    double sum_rknn = 0.0;
    double sum_copy = 0.0;
    double sum_encode = 0.0;
    double sum_total = 0.0;
    for (const auto& record : records) {
        sum_crop += record.crop_ms;
        sum_pre += record.pre_ms;
        sum_rknn += record.rknn_ms;
        sum_copy += record.copy_ms;
        sum_encode += record.encode_ms;
        sum_total += record.elapsed_ms;
    }
    const double denom = records.empty() ? 1.0 : static_cast<double>(records.size());
    write_tiled_manifest(
        output_dir / "manifest.json",
        input_path,
        source_w,
        source_h,
        tile_w,
        tile_h,
        tile_overlap,
        cores,
        workers_per_core,
        queue_depth,
        crop_workers,
        entropy_workers,
        records,
        elapsed_ms(run_t0, run_t1) / 1000.0
    );
    log_stdout("manifest: " + path_string(output_dir / "manifest.json"));
    {
        std::ostringstream log;
        log << "avg_stage_ms: crop=" << (sum_crop / denom)
            << " pre=" << (sum_pre / denom)
            << " rknn=" << (sum_rknn / denom)
            << " copy=" << (sum_copy / denom)
            << " encode=" << (sum_encode / denom)
            << " total=" << (sum_total / denom);
        log_stdout(log.str());
    }
    log_stdout(
        "done: " + std::to_string(records.size()) + "/" + std::to_string(jobs.size()) + " tiles"
    );
    return records.size() == jobs.size() ? 0 : 3;
}

int run_tiled_server(const std::map<std::string, std::string>& args) {
    const std::string rknn_path = require_arg(args, "--rknn");
    const std::string params_path = require_arg(args, "--params");
    const int tile_w = optional_int(args, "--width", 512);
    const int tile_h = optional_int(args, "--height", 512);
    const int workers_per_core = optional_int(args, "--workers-per-core", 4);
    const std::string core_masks = optional_arg(args, "--core-masks", optional_arg(args, "--core-mask", "0,1,2"));
    const uint32_t codec = cnz::codec_from_name(optional_arg(args, "--codec", "zlib"));
    const int zlib_level = optional_int(args, "--zlib-level", 6);
    const std::string entropy_effort = normalize_entropy_effort(optional_arg(args, "--entropy-effort", "balanced"));
    const std::string y_entropy = normalize_y_entropy(optional_arg(args, "--y-entropy", "gaussian-rans"));
    const auto cores = core_schedule(core_masks, workers_per_core);
    const HyperParams entropy_params = load_params(params_path);

    RknnCompressorPool compressors;
    compressors.reserve(cores.size());
    log_stdout("tiled_server_initializing: npu_workers=" + std::to_string(cores.size()));
    for (size_t i = 0; i < cores.size(); ++i) {
        compressors.push_back(std::make_unique<RknnHyperCompressor>(
            rknn_path,
            params_path,
            tile_w,
            tile_h,
            cores[i],
            codec,
            zlib_level,
            entropy_effort,
            y_entropy
        ));
        log_stdout(
            "tiled_server_context_ready: " + std::to_string(i + 1) + "/" +
            std::to_string(cores.size()) + " core=" + cores[i]
        );
    }
    log_stdout("@@HYPER_SERVER_READY@@\t" + std::to_string(compressors.size()), true);

    std::mutex npu_slot_mutex;
    std::condition_variable npu_slot_available;
    bool npu_slot_free = true;
    size_t next_npu_ticket = 0;
    size_t issued_ticket = 0;
    std::mutex active_jobs_mutex;
    std::condition_variable active_jobs_done;
    size_t active_jobs = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        const auto fields = split_tabs(line);
        if (fields.size() != 3 || fields[0].empty() || fields[1].empty() || fields[2].empty()) {
            log_stderr("tiled server expected: job_id<TAB>input<TAB>output");
            log_stdout("@@HYPER_JOB_DONE@@\tinvalid\t1", true);
            continue;
        }

        const std::string& job_id = fields[0];
        const size_t job_ticket = issued_ticket++;
        auto job_args = args;
        job_args["--input"] = fields[1];
        job_args["--output"] = fields[2];

        {
            std::lock_guard<std::mutex> lock(active_jobs_mutex);
            ++active_jobs;
        }
        std::thread([&, job_id, job_ticket, job_args = std::move(job_args)]() {
            std::atomic<bool> acquired_npu_slot{false};
            std::atomic<bool> released_npu_slot{false};
            auto acquire_npu_slot = [&]() {
                if (acquired_npu_slot.load()) {
                    return;
                }
                std::unique_lock<std::mutex> lock(npu_slot_mutex);
                npu_slot_available.wait(lock, [&] {
                    return npu_slot_free && job_ticket == next_npu_ticket;
                });
                npu_slot_free = false;
                acquired_npu_slot.store(true);
                log_stdout("@@HYPER_NPU_BEGIN@@\t" + job_id, true);
            };
            auto release_npu_slot = [&]() {
                if (released_npu_slot.exchange(true)) {
                    return;
                }
                acquire_npu_slot();
                {
                    std::lock_guard<std::mutex> lock(npu_slot_mutex);
                    npu_slot_free = true;
                    ++next_npu_ticket;
                }
                log_stdout("@@HYPER_NPU_DONE@@\t" + job_id, true);
                npu_slot_available.notify_all();
            };

            int result = 1;
            try {
                result = run_tiled_cpp(
                    job_args,
                    &compressors,
                    &entropy_params,
                    acquire_npu_slot,
                    release_npu_slot
                );
            } catch (const std::exception& exc) {
                log_stderr("tiled server job " + job_id + " error: " + exc.what());
                result = 1;
            }
            release_npu_slot();
            log_stdout(
                "@@HYPER_JOB_DONE@@\t" + job_id + "\t" + std::to_string(result),
                true
            );
            {
                std::lock_guard<std::mutex> lock(active_jobs_mutex);
                --active_jobs;
            }
            active_jobs_done.notify_one();
        }).detach();
    }
    {
        std::unique_lock<std::mutex> lock(active_jobs_mutex);
        active_jobs_done.wait(lock, [&] { return active_jobs == 0; });
    }
    log_stdout("tiled_server_stopped", true);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse_args(argc, argv);
        const std::string rknn_path = require_arg(args, "--rknn");
        const std::string params_path = require_arg(args, "--params");
        const int width = optional_int(args, "--width", 512);
        const int height = optional_int(args, "--height", 512);
        const std::string core_mask_arg = optional_arg(args, "--core-mask", "auto");
        const uint32_t codec = cnz::codec_from_name(optional_arg(args, "--codec", "zlib"));
        const int zlib_level = optional_int(args, "--zlib-level", 6);
        const std::string entropy_effort = normalize_entropy_effort(optional_arg(args, "--entropy-effort", "balanced"));
        const std::string y_entropy = normalize_y_entropy(optional_arg(args, "--y-entropy", "gaussian-rans"));

        if (has_arg(args, "--tiled-server")) {
            return run_tiled_server(args);
        }
        if (has_arg(args, "--tile-large-images")) {
            return run_tiled_cpp(args);
        }

        RknnHyperCompressor compressor(
            rknn_path,
            params_path,
            width,
            height,
            core_mask_arg,
            codec,
            zlib_level,
            entropy_effort,
            y_entropy
        );
        if (has_arg(args, "--input-list")) {
            const std::string output_dir = optional_arg(args, "--output-dir", "");
            const auto items = read_batch_items(require_arg(args, "--input-list"), output_dir);
            const auto batch_t0 = std::chrono::steady_clock::now();
            size_t total_bytes = 0;
            double total_run_ms = 0.0;
            for (size_t i = 0; i < items.size(); ++i) {
                const auto stats = compressor.compress_one(items[i].input, items[i].output);
                total_bytes += stats.payload_size;
                total_run_ms += stats.timing_rknn_run_ms;
                std::cout << "[" << (i + 1) << "/" << items.size() << "] saved: " << items[i].output
                          << " bytes=" << stats.payload_size
                          << " rknn_ms=" << stats.timing_rknn_run_ms
                          << " total_ms=" << stats.timing_total_ms << "\n";
            }
            const auto batch_t1 = std::chrono::steady_clock::now();
            std::cout << "batch_count: " << items.size() << "\n";
            std::cout << "batch_payload_size: " << total_bytes << "\n";
            std::cout << "batch_avg_rknn_ms: " << (items.empty() ? 0.0 : total_run_ms / items.size()) << "\n";
            std::cout << "batch_total_ms: " << elapsed_ms(batch_t0, batch_t1) << "\n";
            return 0;
        }

        const std::string input_path = require_arg(args, "--input");
        const std::string output_path = require_arg(args, "--output");
        const auto stats = compressor.compress_one(input_path, output_path);
        print_single_stats(output_path, stats);
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "rknn_hyper_ms_compress error: " << exc.what() << "\n";
        return 1;
    }
}
