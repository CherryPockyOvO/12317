#include "cnz_codec.h"
#include <zlib.h>

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
uLong compressBound(uLong source_len) {
    return source_len + 64;
}

int deflateInit2_(
    z_streamp,
    int,
    int,
    int,
    int,
    int,
    const char*,
    int
) {
    return Z_STREAM_ERROR;
}

int deflate(z_streamp, int) {
    return Z_STREAM_ERROR;
}

int deflateEnd(z_streamp) {
    return Z_OK;
}

int uncompress(Bytef*, uLongf*, const Bytef*, uLong) {
    return Z_DATA_ERROR;
}
}


int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    constexpr int C = 12;
    constexpr int H = 16;
    constexpr int W = 16;
    std::vector<int32_t> symbols(static_cast<size_t>(C * H * W));
    std::vector<float> scales(symbols.size());
    for (size_t i = 0; i < symbols.size(); ++i) {
        symbols[i] = static_cast<int32_t>(i % 25) - 12;
        scales[i] = 0.15f + static_cast<float>(i % 31) * 0.125f;
    }
    const auto encoded = cnz::encode_gaussian_rans(
        symbols,
        scales.data(),
        C,
        H,
        W,
        1.0f,
        8,
        32
    );
    std::ofstream output(argv[1], std::ios::binary);
    if (!output) {
        throw std::runtime_error("failed to open smoke output");
    }
    output.write(
        reinterpret_cast<const char*>(encoded.payload.data()),
        static_cast<std::streamsize>(encoded.payload.size())
    );
    return output ? 0 : 1;
}
