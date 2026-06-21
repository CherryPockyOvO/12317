#include "cnz_codec.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cnz {
namespace {

constexpr uint8_t kMagic[4] = {'C', 'N', 'Z', '4'};
constexpr size_t kFixedHeaderSize = 68;
constexpr uint8_t kGaussianRansMagic[4] = {'G', 'R', 'S', '1'};
constexpr uint32_t kGaussianRansVersion = 1;
constexpr uint32_t kGaussianPrecisionBits = 15;
constexpr uint32_t kGaussianTotalFrequency = 1U << kGaussianPrecisionBits;
constexpr uint32_t kRansLowerBound = 1U << 23;
constexpr double kMinScaleSymbols = 0.11;
constexpr double kMaxScaleSymbols = 64.0;

template <typename T>
void append_le(std::vector<uint8_t>& out, T value) {
    static_assert(std::is_integral<T>::value || std::is_floating_point<T>::value,
                  "append_le only supports scalar values");
    uint8_t bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
T read_le(const std::vector<uint8_t>& data, size_t& offset) {
    if (offset + sizeof(T) > data.size()) {
        throw std::runtime_error("unexpected end of file while reading CNZ header");
    }
    T value{};
    std::memcpy(&value, data.data() + offset, sizeof(T));
    offset += sizeof(T);
    return value;
}

std::vector<uint8_t> zlib_compress_with_strategy(
    const std::vector<uint8_t>& raw,
    int zlib_level,
    int strategy
) {
    z_stream stream{};
    const int rc_init = deflateInit2(&stream, zlib_level, Z_DEFLATED, MAX_WBITS, 9, strategy);
    if (rc_init != Z_OK) {
        throw std::runtime_error("zlib deflateInit2 failed with code " + std::to_string(rc_init));
    }

    std::vector<uint8_t> output(compressBound(static_cast<uLong>(raw.size())));
    stream.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(raw.data()));
    stream.avail_in = static_cast<uInt>(raw.size());
    stream.next_out = output.data();
    stream.avail_out = static_cast<uInt>(output.size());

    const int rc = deflate(&stream, Z_FINISH);
    if (rc != Z_STREAM_END) {
        deflateEnd(&stream);
        throw std::runtime_error("zlib deflate failed with code " + std::to_string(rc));
    }

    output.resize(stream.total_out);
    deflateEnd(&stream);
    return output;
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open file for reading: " + path);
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
        throw std::runtime_error("failed to open file for writing: " + path);
    }
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
}

std::string read_text_file(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open JSON file: " + path);
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

float extract_float(const std::string& text, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*([-+0-9.eE]+)");
    std::smatch match;
    if (!std::regex_search(text, match, pattern)) {
        throw std::runtime_error("missing numeric JSON key: " + key);
    }
    return std::stof(match[1].str());
}

uint32_t extract_uint(const std::string& text, const std::string& key) {
    const float value = extract_float(text, key);
    if (value < 0.0f) {
        throw std::runtime_error("negative JSON integer key: " + key);
    }
    return static_cast<uint32_t>(value);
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

void validate_header(const CnzHeader& header) {
    if (header.version != kVersion) {
        throw std::runtime_error("unsupported CNZ version: " + std::to_string(header.version));
    }
    if (header.latent_c == 0 || header.latent_h == 0 || header.latent_w == 0) {
        throw std::runtime_error("latent dimensions must be positive");
    }
    if (header.quant_step <= 0.0f) {
        throw std::runtime_error("quant_step must be positive");
    }
    if (header.num_medians != header.latent_c) {
        throw std::runtime_error("num_medians does not match latent_c");
    }
    const uint32_t expected_header_size = static_cast<uint32_t>(kFixedHeaderSize + header.num_medians * sizeof(float));
    if (header.header_size != expected_header_size) {
        throw std::runtime_error("CNZ header_size mismatch");
    }
    if (header.dtype != kDtypeInt16 && header.dtype != kDtypeInt32) {
        throw std::runtime_error("unsupported CNZ dtype: " + std::to_string(header.dtype));
    }
    if (header.codec != kCodecNone && header.codec != kCodecZlib &&
        header.codec != kCodecLz4 && header.codec != kCodecZstd) {
        throw std::runtime_error("unsupported CNZ codec: " + std::to_string(header.codec));
    }
}

int nearest_scale_index(double scale, int num_bins) {
    scale = std::max(kMinScaleSymbols, std::min(kMaxScaleSymbols, scale));
    const double position =
        (std::log(scale) - std::log(kMinScaleSymbols)) /
        (std::log(kMaxScaleSymbols) - std::log(kMinScaleSymbols)) *
        static_cast<double>(num_bins - 1);
    return std::max(0, std::min(num_bins - 1, static_cast<int>(std::floor(position + 0.5))));
}

double scale_value_for_index(int index, int num_bins) {
    const double ratio = static_cast<double>(index) / static_cast<double>(num_bins - 1);
    return std::exp(
        std::log(kMinScaleSymbols) +
        ratio * (std::log(kMaxScaleSymbols) - std::log(kMinScaleSymbols))
    );
}

std::vector<uint16_t> build_gaussian_cdf(
    double scale,
    int32_t min_symbol,
    int32_t max_symbol
) {
    const int64_t alphabet64 =
        static_cast<int64_t>(max_symbol) - static_cast<int64_t>(min_symbol) + 1;
    if (alphabet64 <= 0 || alphabet64 > kGaussianTotalFrequency) {
        throw std::runtime_error("Gaussian alphabet size is outside the supported range");
    }
    const size_t alphabet = static_cast<size_t>(alphabet64);
    const double inv = 1.0 / (scale * std::sqrt(2.0));
    std::vector<double> probabilities(alphabet);
    double probability_sum = 0.0;
    for (size_t i = 0; i < alphabet; ++i) {
        const double symbol = static_cast<double>(
            static_cast<int64_t>(min_symbol) + static_cast<int64_t>(i)
        );
        const double upper = 0.5 * (1.0 + std::erf((symbol + 0.5) * inv));
        const double lower = 0.5 * (1.0 + std::erf((symbol - 0.5) * inv));
        probabilities[i] = std::max(0.0, upper - lower);
        probability_sum += probabilities[i];
    }
    if (!std::isfinite(probability_sum) || probability_sum <= 0.0) {
        std::fill(probabilities.begin(), probabilities.end(), 1.0);
        probability_sum = static_cast<double>(alphabet);
    }

    const uint32_t distributable =
        kGaussianTotalFrequency - static_cast<uint32_t>(alphabet);
    std::vector<uint32_t> frequencies(alphabet, 1);
    std::vector<std::pair<double, size_t>> fractions;
    fractions.reserve(alphabet);
    uint32_t frequency_sum = static_cast<uint32_t>(alphabet);
    for (size_t i = 0; i < alphabet; ++i) {
        const double exact = probabilities[i] / probability_sum *
                             static_cast<double>(distributable);
        const uint32_t base = static_cast<uint32_t>(std::floor(exact));
        frequencies[i] += base;
        frequency_sum += base;
        fractions.emplace_back(exact - static_cast<double>(base), i);
    }
    std::sort(
        fractions.begin(),
        fractions.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        }
    );
    const uint32_t remaining = kGaussianTotalFrequency - frequency_sum;
    for (uint32_t i = 0; i < remaining; ++i) {
        ++frequencies[fractions[static_cast<size_t>(i)].second];
    }

    std::vector<uint16_t> cdf(alphabet + 1);
    uint32_t cumulative = 0;
    cdf[0] = 0;
    for (size_t i = 0; i < alphabet; ++i) {
        cumulative += frequencies[i];
        cdf[i + 1] = static_cast<uint16_t>(cumulative);
    }
    if (cumulative != kGaussianTotalFrequency) {
        throw std::runtime_error("Gaussian CDF frequency total mismatch");
    }
    return cdf;
}

size_t gaussian_context_index(
    size_t flat_index,
    int H,
    int W,
    int block_h,
    int block_w
) {
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t channel = flat_index / plane;
    const size_t spatial = flat_index - channel * plane;
    const size_t y = spatial / static_cast<size_t>(W);
    const size_t x = spatial - y * static_cast<size_t>(W);
    const size_t grid_h =
        (static_cast<size_t>(H) + static_cast<size_t>(block_h) - 1) /
        static_cast<size_t>(block_h);
    const size_t grid_w =
        (static_cast<size_t>(W) + static_cast<size_t>(block_w) - 1) /
        static_cast<size_t>(block_w);
    return (channel * grid_h + y / static_cast<size_t>(block_h)) * grid_w +
           x / static_cast<size_t>(block_w);
}

std::vector<uint8_t> rans_encode_gaussian(
    const std::vector<int32_t>& symbols,
    int32_t min_symbol,
    const std::vector<std::vector<uint16_t>>& cdfs,
    const std::vector<uint8_t>& context_indexes,
    int H,
    int W,
    int block_h,
    int block_w
) {
    uint32_t state = kRansLowerBound;
    std::vector<uint8_t> emitted;
    emitted.reserve(symbols.size() / 2);
    for (size_t reverse = symbols.size(); reverse > 0; --reverse) {
        const size_t flat_index = reverse - 1;
        const size_t context = gaussian_context_index(flat_index, H, W, block_h, block_w);
        const uint8_t table_index = context_indexes.at(context);
        const auto& cdf = cdfs.at(table_index);
        const int64_t symbol_index64 =
            static_cast<int64_t>(symbols[flat_index]) - static_cast<int64_t>(min_symbol);
        if (symbol_index64 < 0 ||
            static_cast<size_t>(symbol_index64 + 1) >= cdf.size()) {
            throw std::runtime_error("Gaussian rANS symbol is outside the CDF");
        }
        const size_t symbol_index = static_cast<size_t>(symbol_index64);
        const uint32_t cumulative = cdf[symbol_index];
        const uint32_t frequency =
            static_cast<uint32_t>(cdf[symbol_index + 1]) - cumulative;
        const uint64_t threshold =
            static_cast<uint64_t>(((kRansLowerBound >> kGaussianPrecisionBits) << 8)) *
            static_cast<uint64_t>(frequency);
        while (static_cast<uint64_t>(state) >= threshold) {
            emitted.push_back(static_cast<uint8_t>(state & 0xFFU));
            state >>= 8;
        }
        state =
            ((state / frequency) << kGaussianPrecisionBits) +
            (state % frequency) +
            cumulative;
    }

    std::vector<uint8_t> output;
    output.reserve(sizeof(uint32_t) + emitted.size());
    append_le<uint32_t>(output, state);
    output.insert(output.end(), emitted.rbegin(), emitted.rend());
    return output;
}

}  // namespace

EntropyParams load_entropy_params_json(const std::string& path) {
    const std::string text = read_text_file(path);
    EntropyParams params;
    params.channels = extract_uint(text, "channels");
    params.quant_step = extract_float(text, "quant_step");
    params.downsampling_factor = extract_uint(text, "downsampling_factor");
    params.model_config_name = extract_string_optional(text, "model_config_name");
    params.medians = extract_float_array(text, "medians");
    if (params.channels == 0) {
        throw std::runtime_error("entropy params channels must be positive");
    }
    if (params.quant_step <= 0.0f) {
        throw std::runtime_error("entropy params quant_step must be positive");
    }
    if (params.medians.size() != params.channels) {
        throw std::runtime_error("entropy params medians count does not match channels");
    }
    return params;
}

int32_t round_to_even(float x) {
    // Match PyTorch torch.round: nearest integer, ties go to nearest even.
    // Non-.5 values follow normal nearest rounding. std::round is not used
    // because it rounds .5 away from zero on many platforms.
    const float lower_f = std::floor(x);
    const float frac = x - lower_f;
    int64_t lower = static_cast<int64_t>(lower_f);
    int64_t result = lower;
    if (frac > 0.5f) {
        result = lower + 1;
    } else if (frac == 0.5f) {
        result = (lower % 2 == 0) ? lower : lower + 1;
    }
    if (result < std::numeric_limits<int32_t>::min() ||
        result > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("rounded symbol is outside int32 range");
    }
    return static_cast<int32_t>(result);
}

void validate_shape(int C, int H, int W, const EntropyParams& params) {
    if (C <= 0 || H <= 0 || W <= 0) {
        throw std::runtime_error("latent dimensions must be positive");
    }
    if (static_cast<uint32_t>(C) != params.channels) {
        throw std::runtime_error("latent C does not match entropy params channels");
    }
    if (params.medians.size() != static_cast<size_t>(C)) {
        throw std::runtime_error("median count does not match latent C");
    }
    if (params.quant_step <= 0.0f) {
        throw std::runtime_error("quant_step must be positive");
    }
}

std::vector<int32_t> quantize_to_int32(
    const float* y,
    const float* medians,
    int C,
    int H,
    int W,
    float quant_step
) {
    if (!y || !medians) {
        throw std::runtime_error("quantize_to_int32 received null pointer");
    }
    if (C <= 0 || H <= 0 || W <= 0 || quant_step <= 0.0f) {
        throw std::runtime_error("invalid quantize_to_int32 shape or quant_step");
    }
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<int32_t> symbols(static_cast<size_t>(C) * plane);
    for (int c = 0; c < C; ++c) {
        const float median = medians[c];
        for (size_t i = 0; i < plane; ++i) {
            const size_t offset = static_cast<size_t>(c) * plane + i;
            symbols[offset] = round_to_even((y[offset] - median) / quant_step);
        }
    }
    return symbols;
}

std::vector<int32_t> quantize_latent(
    const float* y,
    const float* medians,
    int C,
    int H,
    int W,
    float quant_step
) {
    return quantize_to_int32(y, medians, C, H, W, quant_step);
}

std::vector<float> dequantize_to_float(
    const int32_t* symbols,
    const float* medians,
    int C,
    int H,
    int W,
    float quant_step
) {
    if (!symbols || !medians) {
        throw std::runtime_error("dequantize_to_float received null pointer");
    }
    if (C <= 0 || H <= 0 || W <= 0 || quant_step <= 0.0f) {
        throw std::runtime_error("invalid dequantize_to_float shape or quant_step");
    }
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<float> output(static_cast<size_t>(C) * plane);
    for (int c = 0; c < C; ++c) {
        const float median = medians[c];
        for (size_t i = 0; i < plane; ++i) {
            const size_t offset = static_cast<size_t>(c) * plane + i;
            output[offset] = static_cast<float>(symbols[offset]) * quant_step + median;
        }
    }
    return output;
}

std::vector<float> dequantize_latent(
    const int32_t* symbols,
    const float* medians,
    int C,
    int H,
    int W,
    float quant_step
) {
    return dequantize_to_float(symbols, medians, C, H, W, quant_step);
}

bool can_store_int16(const std::vector<int32_t>& symbols) {
    for (int32_t value : symbols) {
        if (value < std::numeric_limits<int16_t>::min() ||
            value > std::numeric_limits<int16_t>::max()) {
            return false;
        }
    }
    return true;
}

bool can_store_int8(const std::vector<int32_t>& symbols) {
    for (int32_t value : symbols) {
        if (value < std::numeric_limits<int8_t>::min() ||
            value > std::numeric_limits<int8_t>::max()) {
            return false;
        }
    }
    return true;
}

uint32_t codec_from_name(const std::string& codec) {
    if (codec == "none") return kCodecNone;
    if (codec == "zlib") return kCodecZlib;
    if (codec == "lz4") return kCodecLz4;
    if (codec == "zstd") return kCodecZstd;
    throw std::runtime_error("unsupported codec name: " + codec);
}

std::string codec_name(uint32_t codec) {
    if (codec == kCodecNone) return "none";
    if (codec == kCodecZlib) return "zlib";
    if (codec == kCodecLz4) return "lz4";
    if (codec == kCodecZstd) return "zstd";
    return "unknown";
}

std::string dtype_name(uint32_t dtype) {
    if (dtype == kDtypeInt16) return "int16";
    if (dtype == kDtypeInt32) return "int32";
    if (dtype == kDtypeInt8) return "int8";
    if (dtype == kDtypeZigZagVarint) return "zigzag-varint";
    if (dtype == kDtypeDeltaZigZagVarint) return "delta-zigzag-varint";
    if (dtype == kDtypeGaussianRans) return "gaussian-rans";
    return "unknown";
}

GaussianRansResult encode_gaussian_rans(
    const std::vector<int32_t>& symbols,
    const float* scales,
    int C,
    int H,
    int W,
    float quant_step,
    int block_size,
    int num_scale_bins
) {
    if (!scales) {
        throw std::runtime_error("encode_gaussian_rans received null scales");
    }
    if (C <= 0 || H <= 0 || W <= 0 || quant_step <= 0.0f) {
        throw std::runtime_error("invalid Gaussian rANS shape or quant_step");
    }
    if (block_size <= 0 || num_scale_bins <= 1 || num_scale_bins > 256) {
        throw std::runtime_error("invalid Gaussian rANS block size or scale bin count");
    }
    const size_t expected_count =
        static_cast<size_t>(C) * static_cast<size_t>(H) * static_cast<size_t>(W);
    if (symbols.size() != expected_count || symbols.empty()) {
        throw std::runtime_error("Gaussian rANS symbol count does not match shape");
    }

    auto minmax = std::minmax_element(symbols.begin(), symbols.end());
    const int32_t min_symbol = *minmax.first;
    const int32_t max_symbol = *minmax.second;
    const uint32_t alphabet_size = static_cast<uint32_t>(
        static_cast<int64_t>(max_symbol) - static_cast<int64_t>(min_symbol) + 1
    );
    if (alphabet_size == 0 || alphabet_size > kGaussianTotalFrequency) {
        throw std::runtime_error("Gaussian rANS alphabet is too large");
    }

    const int grid_h = (H + block_size - 1) / block_size;
    const int grid_w = (W + block_size - 1) / block_size;
    std::vector<int> global_indexes;
    global_indexes.reserve(
        static_cast<size_t>(C) * static_cast<size_t>(grid_h) * static_cast<size_t>(grid_w)
    );
    const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W);
    for (int c = 0; c < C; ++c) {
        for (int block_y = 0; block_y < grid_h; ++block_y) {
            const int y0 = block_y * block_size;
            const int y1 = std::min(H, y0 + block_size);
            for (int block_x = 0; block_x < grid_w; ++block_x) {
                const int x0 = block_x * block_size;
                const int x1 = std::min(W, x0 + block_size);
                double sum = 0.0;
                size_t count = 0;
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        const size_t offset =
                            static_cast<size_t>(c) * plane +
                            static_cast<size_t>(y) * static_cast<size_t>(W) +
                            static_cast<size_t>(x);
                        sum += static_cast<double>(scales[offset]);
                        ++count;
                    }
                }
                const double scale_symbols =
                    (sum / static_cast<double>(count)) / static_cast<double>(quant_step);
                global_indexes.push_back(nearest_scale_index(scale_symbols, num_scale_bins));
            }
        }
    }

    std::vector<int> used_global = global_indexes;
    std::sort(used_global.begin(), used_global.end());
    used_global.erase(std::unique(used_global.begin(), used_global.end()), used_global.end());
    if (used_global.size() > 256) {
        throw std::runtime_error("Gaussian rANS uses more than 256 probability tables");
    }
    std::vector<int> local_by_global(static_cast<size_t>(num_scale_bins), -1);
    for (size_t i = 0; i < used_global.size(); ++i) {
        local_by_global[static_cast<size_t>(used_global[i])] = static_cast<int>(i);
    }
    std::vector<uint8_t> context_indexes(global_indexes.size());
    for (size_t i = 0; i < global_indexes.size(); ++i) {
        const int local = local_by_global[static_cast<size_t>(global_indexes[i])];
        context_indexes[i] = static_cast<uint8_t>(local);
    }

    std::vector<std::vector<uint16_t>> cdfs;
    cdfs.reserve(used_global.size());
    for (int global_index : used_global) {
        cdfs.push_back(
            build_gaussian_cdf(
                scale_value_for_index(global_index, num_scale_bins),
                min_symbol,
                max_symbol
            )
        );
    }
    const auto rans = rans_encode_gaussian(
        symbols,
        min_symbol,
        cdfs,
        context_indexes,
        H,
        W,
        block_size,
        block_size
    );

    std::vector<uint8_t> payload;
    payload.reserve(
        56 +
        context_indexes.size() +
        cdfs.size() * (static_cast<size_t>(alphabet_size) + 1) * sizeof(uint16_t) +
        rans.size()
    );
    payload.insert(payload.end(), kGaussianRansMagic, kGaussianRansMagic + 4);
    append_le<uint32_t>(payload, kGaussianRansVersion);
    append_le<uint32_t>(payload, kGaussianPrecisionBits);
    append_le<uint32_t>(payload, static_cast<uint32_t>(C));
    append_le<uint32_t>(payload, static_cast<uint32_t>(H));
    append_le<uint32_t>(payload, static_cast<uint32_t>(W));
    append_le<uint32_t>(payload, static_cast<uint32_t>(block_size));
    append_le<uint32_t>(payload, static_cast<uint32_t>(block_size));
    append_le<int32_t>(payload, min_symbol);
    append_le<int32_t>(payload, max_symbol);
    append_le<uint32_t>(payload, static_cast<uint32_t>(cdfs.size()));
    append_le<uint32_t>(payload, alphabet_size);
    append_le<uint64_t>(payload, static_cast<uint64_t>(rans.size()));
    payload.insert(payload.end(), context_indexes.begin(), context_indexes.end());
    for (const auto& cdf : cdfs) {
        for (uint16_t value : cdf) {
            append_le<uint16_t>(payload, value);
        }
    }
    payload.insert(payload.end(), rans.begin(), rans.end());

    GaussianRansResult result;
    result.payload = std::move(payload);
    result.min_symbol = min_symbol;
    result.max_symbol = max_symbol;
    result.context_count = static_cast<uint32_t>(context_indexes.size());
    result.table_count = static_cast<uint32_t>(cdfs.size());
    return result;
}

size_t dtype_size(uint32_t dtype) {
    if (dtype == kDtypeInt8) return sizeof(int8_t);
    if (dtype == kDtypeInt16) return sizeof(int16_t);
    if (dtype == kDtypeInt32) return sizeof(int32_t);
    throw std::runtime_error("unsupported dtype code: " + std::to_string(dtype));
}

uint32_t zigzag_encode(int32_t value) {
    return (static_cast<uint32_t>(value) << 1) ^ static_cast<uint32_t>(value >> 31);
}

int32_t zigzag_decode(uint32_t value) {
    return static_cast<int32_t>((value >> 1) ^ (0U - (value & 1U)));
}

uint64_t zigzag_encode64(int64_t value) {
    return (static_cast<uint64_t>(value) << 1) ^ static_cast<uint64_t>(value >> 63);
}

int64_t zigzag_decode64(uint64_t value) {
    return static_cast<int64_t>((value >> 1) ^ (0ULL - (value & 1ULL)));
}

void append_varint64(std::vector<uint8_t>& raw, uint64_t value) {
    while (value >= 0x80ULL) {
        raw.push_back(static_cast<uint8_t>((value & 0x7FULL) | 0x80ULL));
        value >>= 7;
    }
    raw.push_back(static_cast<uint8_t>(value));
}

std::vector<uint8_t> pack_symbols_bytes(const std::vector<int32_t>& symbols, uint32_t dtype) {
    std::vector<uint8_t> raw;
    if (dtype == kDtypeInt8) {
        raw.resize(symbols.size() * sizeof(int8_t));
        for (size_t i = 0; i < symbols.size(); ++i) {
            if (symbols[i] < std::numeric_limits<int8_t>::min() ||
                symbols[i] > std::numeric_limits<int8_t>::max()) {
                throw std::runtime_error("symbol overflows int8");
            }
            const int8_t value = static_cast<int8_t>(symbols[i]);
            std::memcpy(raw.data() + i * sizeof(int8_t), &value, sizeof(int8_t));
        }
    } else if (dtype == kDtypeInt16) {
        raw.resize(symbols.size() * sizeof(int16_t));
        for (size_t i = 0; i < symbols.size(); ++i) {
            if (symbols[i] < std::numeric_limits<int16_t>::min() ||
                symbols[i] > std::numeric_limits<int16_t>::max()) {
                throw std::runtime_error("symbol overflows int16");
            }
            const int16_t value = static_cast<int16_t>(symbols[i]);
            std::memcpy(raw.data() + i * sizeof(int16_t), &value, sizeof(int16_t));
        }
    } else if (dtype == kDtypeInt32) {
        raw.resize(symbols.size() * sizeof(int32_t));
        std::memcpy(raw.data(), symbols.data(), raw.size());
    } else if (dtype == kDtypeZigZagVarint) {
        raw.reserve(symbols.size());
        for (int32_t symbol : symbols) {
            uint32_t value = zigzag_encode(symbol);
            while (value >= 0x80U) {
                raw.push_back(static_cast<uint8_t>((value & 0x7FU) | 0x80U));
                value >>= 7;
            }
            raw.push_back(static_cast<uint8_t>(value));
        }
    } else if (dtype == kDtypeDeltaZigZagVarint) {
        raw.reserve(symbols.size());
        int64_t previous = 0;
        for (int32_t symbol : symbols) {
            const int64_t current = static_cast<int64_t>(symbol);
            const int64_t delta = current - previous;
            append_varint64(raw, zigzag_encode64(delta));
            previous = current;
        }
    } else {
        throw std::runtime_error("unsupported dtype in pack_symbols_bytes");
    }
    return raw;
}

std::vector<int32_t> unpack_symbols_bytes(const std::vector<uint8_t>& raw, uint32_t dtype) {
    if (dtype == kDtypeInt8) {
        std::vector<int32_t> symbols(raw.size() / sizeof(int8_t));
        for (size_t i = 0; i < symbols.size(); ++i) {
            int8_t value = 0;
            std::memcpy(&value, raw.data() + i * sizeof(int8_t), sizeof(int8_t));
            symbols[i] = static_cast<int32_t>(value);
        }
        return symbols;
    }
    if (dtype == kDtypeInt16) {
        if (raw.size() % sizeof(int16_t) != 0) {
            throw std::runtime_error("int16 raw payload size is not aligned");
        }
        std::vector<int32_t> symbols(raw.size() / sizeof(int16_t));
        for (size_t i = 0; i < symbols.size(); ++i) {
            int16_t value = 0;
            std::memcpy(&value, raw.data() + i * sizeof(int16_t), sizeof(int16_t));
            symbols[i] = static_cast<int32_t>(value);
        }
        return symbols;
    }
    if (dtype == kDtypeInt32) {
        if (raw.size() % sizeof(int32_t) != 0) {
            throw std::runtime_error("int32 raw payload size is not aligned");
        }
        std::vector<int32_t> symbols(raw.size() / sizeof(int32_t));
        std::memcpy(symbols.data(), raw.data(), raw.size());
        return symbols;
    }
    if (dtype == kDtypeZigZagVarint) {
        std::vector<int32_t> symbols;
        symbols.reserve(raw.size());
        uint32_t value = 0;
        int shift = 0;
        for (uint8_t byte : raw) {
            value |= static_cast<uint32_t>(byte & 0x7FU) << shift;
            if ((byte & 0x80U) == 0) {
                symbols.push_back(zigzag_decode(value));
                value = 0;
                shift = 0;
            } else {
                shift += 7;
                if (shift > 28) {
                    throw std::runtime_error("varint symbol is too large");
                }
            }
        }
        if (shift != 0) {
            throw std::runtime_error("truncated varint symbol stream");
        }
        return symbols;
    }
    if (dtype == kDtypeDeltaZigZagVarint) {
        std::vector<int32_t> symbols;
        symbols.reserve(raw.size());
        uint64_t value = 0;
        int shift = 0;
        int64_t previous = 0;
        for (uint8_t byte : raw) {
            value |= static_cast<uint64_t>(byte & 0x7FU) << shift;
            if ((byte & 0x80U) == 0) {
                const int64_t current = previous + zigzag_decode64(value);
                if (current < std::numeric_limits<int32_t>::min() ||
                    current > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("delta varint symbol is outside int32 range");
                }
                symbols.push_back(static_cast<int32_t>(current));
                previous = current;
                value = 0;
                shift = 0;
            } else {
                shift += 7;
                if (shift > 63) {
                    throw std::runtime_error("delta varint symbol is too large");
                }
            }
        }
        if (shift != 0) {
            throw std::runtime_error("truncated delta varint symbol stream");
        }
        return symbols;
    }
    throw std::runtime_error("unsupported dtype in unpack_symbols_bytes");
}

std::vector<uint8_t> encode_symbols_to_payload(
    const std::vector<int32_t>& symbols,
    uint32_t dtype,
    uint32_t codec,
    int zlib_level
) {
    const auto raw = pack_symbols_bytes(symbols, dtype);
    return compress_raw_bytes(raw, codec, zlib_level);
}

std::vector<int32_t> decode_symbols_from_payload(
    const std::vector<uint8_t>& payload,
    uint32_t dtype,
    uint32_t codec,
    size_t expected_symbol_count
) {
    if (dtype == kDtypeZigZagVarint) {
        throw std::runtime_error("varint decode requires an explicit raw byte size");
    }
    const size_t expected_raw_size = expected_symbol_count * dtype_size(dtype);
    const auto raw = decompress_raw_bytes(payload, codec, expected_raw_size);
    auto symbols = unpack_symbols_bytes(raw, dtype);
    if (symbols.size() != expected_symbol_count) {
        throw std::runtime_error("decoded symbol count mismatch");
    }
    return symbols;
}

std::vector<uint8_t> compress_raw_bytes(
    const std::vector<uint8_t>& raw,
    uint32_t codec,
    int zlib_level
) {
    if (codec == kCodecNone) {
        return raw;
    }
    if (codec == kCodecZlib) {
        const int level = std::max(1, std::min(9, zlib_level));
        std::vector<uint8_t> best = zlib_compress_with_strategy(raw, level, Z_DEFAULT_STRATEGY);
        if (level >= 8 && raw.size() >= 1024) {
            const int strategies[] = {Z_FILTERED, Z_RLE, Z_HUFFMAN_ONLY};
            for (int strategy : strategies) {
                std::vector<uint8_t> candidate = zlib_compress_with_strategy(raw, level, strategy);
                if (candidate.size() < best.size()) {
                    best = std::move(candidate);
                }
            }
        }
        return best;
    }
    if (codec == kCodecLz4) {
        throw std::runtime_error("LZ4 support was not compiled in");
    }
    if (codec == kCodecZstd) {
        throw std::runtime_error("Zstd support was not compiled in");
    }
    throw std::runtime_error("unsupported codec");
}

std::vector<uint8_t> decompress_raw_bytes(
    const std::vector<uint8_t>& payload,
    uint32_t codec,
    size_t expected_raw_size
) {
    if (codec == kCodecNone) {
        if (payload.size() != expected_raw_size) {
            throw std::runtime_error("uncompressed payload size mismatch");
        }
        return payload;
    }
    if (codec == kCodecZlib) {
        std::vector<uint8_t> raw(expected_raw_size);
        uLongf dest_len = static_cast<uLongf>(raw.size());
        int rc = uncompress(raw.data(), &dest_len, payload.data(), static_cast<uLong>(payload.size()));
        if (rc != Z_OK) {
            throw std::runtime_error("zlib uncompress failed with code " + std::to_string(rc));
        }
        if (dest_len != expected_raw_size) {
            throw std::runtime_error("zlib decompressed size mismatch");
        }
        return raw;
    }
    if (codec == kCodecLz4) {
        throw std::runtime_error("LZ4 support was not compiled in");
    }
    if (codec == kCodecZstd) {
        throw std::runtime_error("Zstd support was not compiled in");
    }
    throw std::runtime_error("unsupported codec");
}

void write_cnz_file(
    const std::string& path,
    const CnzHeader& input_header,
    const std::vector<float>& medians,
    const std::vector<uint8_t>& payload
) {
    CnzHeader header = input_header;
    header.version = kVersion;
    header.num_medians = static_cast<uint32_t>(medians.size());
    header.header_size = static_cast<uint32_t>(kFixedHeaderSize + medians.size() * sizeof(float));
    header.payload_size = static_cast<uint64_t>(payload.size());
    validate_header(header);

    std::vector<uint8_t> output;
    output.reserve(header.header_size + payload.size());
    output.insert(output.end(), kMagic, kMagic + 4);
    append_le<uint32_t>(output, header.version);
    append_le<uint32_t>(output, header.header_size);
    append_le<uint32_t>(output, header.orig_h);
    append_le<uint32_t>(output, header.orig_w);
    append_le<uint32_t>(output, header.padded_h);
    append_le<uint32_t>(output, header.padded_w);
    append_le<uint32_t>(output, header.latent_c);
    append_le<uint32_t>(output, header.latent_h);
    append_le<uint32_t>(output, header.latent_w);
    append_le<uint32_t>(output, header.down_factor);
    append_le<uint32_t>(output, header.dtype);
    append_le<uint32_t>(output, header.codec);
    append_le<float>(output, header.quant_step);
    append_le<uint32_t>(output, header.num_medians);
    append_le<uint64_t>(output, header.payload_size);
    for (float median : medians) {
        append_le<float>(output, median);
    }
    output.insert(output.end(), payload.begin(), payload.end());
    write_binary_file(path, output);
}

CnzFile read_cnz_file(const std::string& path) {
    const std::vector<uint8_t> data = read_binary_file(path);
    if (data.size() < kFixedHeaderSize) {
        throw std::runtime_error("CNZ file is too small");
    }
    if (!std::equal(kMagic, kMagic + 4, data.begin())) {
        throw std::runtime_error("invalid CNZ magic");
    }
    size_t offset = 4;
    CnzHeader header;
    header.version = read_le<uint32_t>(data, offset);
    header.header_size = read_le<uint32_t>(data, offset);
    header.orig_h = read_le<uint32_t>(data, offset);
    header.orig_w = read_le<uint32_t>(data, offset);
    header.padded_h = read_le<uint32_t>(data, offset);
    header.padded_w = read_le<uint32_t>(data, offset);
    header.latent_c = read_le<uint32_t>(data, offset);
    header.latent_h = read_le<uint32_t>(data, offset);
    header.latent_w = read_le<uint32_t>(data, offset);
    header.down_factor = read_le<uint32_t>(data, offset);
    header.dtype = read_le<uint32_t>(data, offset);
    header.codec = read_le<uint32_t>(data, offset);
    header.quant_step = read_le<float>(data, offset);
    header.num_medians = read_le<uint32_t>(data, offset);
    header.payload_size = read_le<uint64_t>(data, offset);
    validate_header(header);
    if (data.size() < header.header_size + header.payload_size) {
        throw std::runtime_error("CNZ file is truncated");
    }
    std::vector<float> medians(header.num_medians);
    for (uint32_t i = 0; i < header.num_medians; ++i) {
        medians[i] = read_le<float>(data, offset);
    }
    if (offset != header.header_size) {
        throw std::runtime_error("CNZ median section size mismatch");
    }
    std::vector<uint8_t> payload(
        data.begin() + static_cast<std::ptrdiff_t>(header.header_size),
        data.begin() + static_cast<std::ptrdiff_t>(header.header_size + header.payload_size)
    );
    return CnzFile{header, medians, payload};
}

std::vector<float> read_float32_file(const std::string& path) {
    const std::vector<uint8_t> bytes = read_binary_file(path);
    if (bytes.size() % sizeof(float) != 0) {
        throw std::runtime_error("float32 file size is not divisible by 4");
    }
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

void write_float32_file(const std::string& path, const std::vector<float>& data) {
    std::vector<uint8_t> bytes(data.size() * sizeof(float));
    std::memcpy(bytes.data(), data.data(), bytes.size());
    write_binary_file(path, bytes);
}

EncodeResult encode_latent_to_payload(
    const float* latent,
    int C,
    int H,
    int W,
    const EntropyParams& params,
    uint32_t codec,
    int zlib_level
) {
    validate_shape(C, H, W, params);
    EncodeResult result;
    result.symbols = quantize_to_int32(latent, params.medians.data(), C, H, W, params.quant_step);
    auto minmax = std::minmax_element(result.symbols.begin(), result.symbols.end());
    result.min_symbol = *minmax.first;
    result.max_symbol = *minmax.second;
    result.header.dtype = can_store_int16(result.symbols) ? kDtypeInt16 : kDtypeInt32;
    result.header.codec = codec;
    result.raw_bytes = pack_symbols_bytes(result.symbols, result.header.dtype);
    result.compressed_payload = compress_raw_bytes(result.raw_bytes, codec, zlib_level);
    result.header.latent_c = static_cast<uint32_t>(C);
    result.header.latent_h = static_cast<uint32_t>(H);
    result.header.latent_w = static_cast<uint32_t>(W);
    result.header.quant_step = params.quant_step;
    result.header.down_factor = params.downsampling_factor;
    result.header.num_medians = params.channels;
    result.header.payload_size = result.compressed_payload.size();
    result.header.header_size = static_cast<uint32_t>(kFixedHeaderSize + params.medians.size() * sizeof(float));
    return result;
}

}  // namespace cnz
