from __future__ import annotations

import bisect
import math
import struct
from dataclasses import dataclass

import numpy as np
import torch


MAGIC = b"GRS1"
VERSION = 1
PRECISION_BITS = 15
TOTAL_FREQUENCY = 1 << PRECISION_BITS
RANS_L = 1 << 23
DEFAULT_BLOCK_SIZE = 8
DEFAULT_SCALE_BINS = 32
MIN_SCALE_SYMBOLS = 0.11
MAX_SCALE_SYMBOLS = 64.0

HEADER_FORMAT = "<4sIIIIIIIiiIIQ"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


@dataclass(frozen=True)
class GaussianRansStats:
    min_symbol: int
    max_symbol: int
    alphabet_size: int
    context_count: int
    table_count: int
    payload_size: int


def _as_int32_nchw(value: torch.Tensor | np.ndarray) -> np.ndarray:
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if array.ndim != 4 or array.shape[0] != 1:
        raise ValueError(f"expected symbols shape [1,C,H,W], got {array.shape}")
    return np.asarray(array, dtype=np.int32, order="C")


def _as_float32_nchw(value: torch.Tensor | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if tuple(array.shape) != shape:
        raise ValueError(f"scale shape {array.shape} does not match symbols {shape}")
    return np.asarray(array, dtype=np.float32, order="C")


def _scale_table(num_bins: int = DEFAULT_SCALE_BINS) -> np.ndarray:
    if num_bins <= 1 or num_bins > 256:
        raise ValueError("num_bins must be in [2, 256]")
    return np.geomspace(MIN_SCALE_SYMBOLS, MAX_SCALE_SYMBOLS, num=num_bins, dtype=np.float64)


def _nearest_scale_index(scale: float, num_bins: int) -> int:
    scale = min(MAX_SCALE_SYMBOLS, max(MIN_SCALE_SYMBOLS, float(scale)))
    position = (
        (math.log(scale) - math.log(MIN_SCALE_SYMBOLS))
        / (math.log(MAX_SCALE_SYMBOLS) - math.log(MIN_SCALE_SYMBOLS))
        * (num_bins - 1)
    )
    return max(0, min(num_bins - 1, int(math.floor(position + 0.5))))


def _build_cdf(scale: float, min_symbol: int, max_symbol: int) -> np.ndarray:
    alphabet_size = max_symbol - min_symbol + 1
    if alphabet_size <= 0 or alphabet_size > TOTAL_FREQUENCY:
        raise ValueError(
            f"Gaussian alphabet size {alphabet_size} must be in [1, {TOTAL_FREQUENCY}]"
        )
    inv = 1.0 / (float(scale) * math.sqrt(2.0))
    probabilities = []
    for symbol in range(min_symbol, max_symbol + 1):
        upper = 0.5 * (1.0 + math.erf((symbol + 0.5) * inv))
        lower = 0.5 * (1.0 + math.erf((symbol - 0.5) * inv))
        probabilities.append(max(0.0, upper - lower))
    probability_sum = sum(probabilities)
    if not math.isfinite(probability_sum) or probability_sum <= 0.0:
        probabilities = [1.0] * alphabet_size
        probability_sum = float(alphabet_size)

    distributable = TOTAL_FREQUENCY - alphabet_size
    frequencies = []
    fractions: list[tuple[float, int]] = []
    for index, probability in enumerate(probabilities):
        exact = probability / probability_sum * distributable
        base = int(math.floor(exact))
        frequencies.append(1 + base)
        fractions.append((exact - base, index))
    remaining = TOTAL_FREQUENCY - sum(frequencies)
    fractions.sort(key=lambda item: (-item[0], item[1]))
    for _, index in fractions[:remaining]:
        frequencies[index] += 1

    cdf = np.empty(alphabet_size + 1, dtype=np.uint16)
    cdf[0] = 0
    cumulative = 0
    for index, frequency in enumerate(frequencies):
        cumulative += frequency
        cdf[index + 1] = cumulative
    if cumulative != TOTAL_FREQUENCY:
        raise AssertionError(f"invalid Gaussian CDF total: {cumulative}")
    return cdf


def _context_indexes(
    scales: np.ndarray,
    quant_step: float,
    block_h: int,
    block_w: int,
    num_scale_bins: int,
) -> tuple[np.ndarray, list[int]]:
    if quant_step <= 0:
        raise ValueError("quant_step must be positive")
    _, channels, height, width = scales.shape
    grid_h = (height + block_h - 1) // block_h
    grid_w = (width + block_w - 1) // block_w
    global_indexes: list[int] = []
    for channel in range(channels):
        for block_y in range(grid_h):
            y0 = block_y * block_h
            y1 = min(height, y0 + block_h)
            for block_x in range(grid_w):
                x0 = block_x * block_w
                x1 = min(width, x0 + block_w)
                scale = float(scales[0, channel, y0:y1, x0:x1].mean()) / quant_step
                global_indexes.append(_nearest_scale_index(scale, num_scale_bins))

    used_global = sorted(set(global_indexes))
    local_by_global = {global_index: index for index, global_index in enumerate(used_global)}
    local_indexes = np.asarray(
        [local_by_global[index] for index in global_indexes],
        dtype=np.uint8,
    )
    return local_indexes, used_global


def _table_for_flat_index(
    flat_index: int,
    height: int,
    width: int,
    block_h: int,
    block_w: int,
    context_indexes: np.ndarray,
) -> int:
    plane = height * width
    channel = flat_index // plane
    spatial = flat_index - channel * plane
    y = spatial // width
    x = spatial - y * width
    grid_h = (height + block_h - 1) // block_h
    grid_w = (width + block_w - 1) // block_w
    context_index = (channel * grid_h + y // block_h) * grid_w + x // block_w
    return int(context_indexes[context_index])


def _rans_encode(
    symbols: np.ndarray,
    min_symbol: int,
    cdfs: list[np.ndarray],
    context_indexes: np.ndarray,
    height: int,
    width: int,
    block_h: int,
    block_w: int,
) -> bytes:
    state = RANS_L
    emitted = bytearray()
    flat = symbols.reshape(-1)
    for flat_index in range(flat.size - 1, -1, -1):
        table_index = _table_for_flat_index(
            flat_index, height, width, block_h, block_w, context_indexes
        )
        cdf = cdfs[table_index]
        symbol_index = int(flat[flat_index]) - min_symbol
        cumulative = int(cdf[symbol_index])
        frequency = int(cdf[symbol_index + 1]) - cumulative
        threshold = ((RANS_L >> PRECISION_BITS) << 8) * frequency
        while state >= threshold:
            emitted.append(state & 0xFF)
            state >>= 8
        state = ((state // frequency) << PRECISION_BITS) + (state % frequency) + cumulative
    return struct.pack("<I", state) + bytes(reversed(emitted))


def _rans_decode(
    payload: bytes,
    symbol_count: int,
    min_symbol: int,
    cdfs: list[np.ndarray],
    context_indexes: np.ndarray,
    height: int,
    width: int,
    block_h: int,
    block_w: int,
) -> np.ndarray:
    if len(payload) < 4:
        raise ValueError("Gaussian rANS payload is too small")
    state = struct.unpack_from("<I", payload, 0)[0]
    offset = 4
    mask = TOTAL_FREQUENCY - 1
    output = np.empty(symbol_count, dtype=np.int32)
    for flat_index in range(symbol_count):
        table_index = _table_for_flat_index(
            flat_index, height, width, block_h, block_w, context_indexes
        )
        cdf = cdfs[table_index]
        slot = state & mask
        symbol_index = bisect.bisect_right(cdf, slot) - 1
        if symbol_index < 0 or symbol_index + 1 >= len(cdf):
            raise ValueError("Gaussian rANS slot is outside the CDF")
        cumulative = int(cdf[symbol_index])
        frequency = int(cdf[symbol_index + 1]) - cumulative
        output[flat_index] = min_symbol + symbol_index
        state = frequency * (state >> PRECISION_BITS) + slot - cumulative
        while state < RANS_L:
            if offset >= len(payload):
                raise ValueError("truncated Gaussian rANS payload")
            state = (state << 8) | payload[offset]
            offset += 1
    if offset != len(payload):
        raise ValueError(f"Gaussian rANS payload has {len(payload) - offset} trailing bytes")
    return output


def encode_gaussian_rans(
    symbols: torch.Tensor | np.ndarray,
    scales_y: torch.Tensor | np.ndarray,
    quant_step: float,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
    num_scale_bins: int = DEFAULT_SCALE_BINS,
) -> tuple[bytes, GaussianRansStats]:
    symbols_np = _as_int32_nchw(symbols)
    scales_np = _as_float32_nchw(scales_y, tuple(symbols_np.shape))
    _, channels, height, width = symbols_np.shape
    min_symbol = int(symbols_np.min())
    max_symbol = int(symbols_np.max())
    alphabet_size = max_symbol - min_symbol + 1
    context_indexes, used_global_indexes = _context_indexes(
        scales_np, quant_step, block_size, block_size, num_scale_bins
    )
    scale_table = _scale_table(num_scale_bins)
    cdfs = [
        _build_cdf(float(scale_table[global_index]), min_symbol, max_symbol)
        for global_index in used_global_indexes
    ]
    rans = _rans_encode(
        symbols_np,
        min_symbol,
        cdfs,
        context_indexes,
        height,
        width,
        block_size,
        block_size,
    )
    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        VERSION,
        PRECISION_BITS,
        channels,
        height,
        width,
        block_size,
        block_size,
        min_symbol,
        max_symbol,
        len(cdfs),
        alphabet_size,
        len(rans),
    )
    table_bytes = b"".join(cdf.astype("<u2", copy=False).tobytes() for cdf in cdfs)
    payload = header + context_indexes.tobytes() + table_bytes + rans
    return payload, GaussianRansStats(
        min_symbol=min_symbol,
        max_symbol=max_symbol,
        alphabet_size=alphabet_size,
        context_count=int(context_indexes.size),
        table_count=len(cdfs),
        payload_size=len(payload),
    )


def decode_gaussian_rans(
    payload: bytes,
    expected_shape: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    if len(payload) < HEADER_SIZE:
        raise ValueError("Gaussian rANS stream is too small")
    (
        magic,
        version,
        precision_bits,
        channels,
        height,
        width,
        block_h,
        block_w,
        min_symbol,
        max_symbol,
        table_count,
        alphabet_size,
        rans_size,
    ) = struct.unpack_from(HEADER_FORMAT, payload, 0)
    if magic != MAGIC:
        raise ValueError(f"invalid Gaussian rANS magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"unsupported Gaussian rANS version: {version}")
    if precision_bits != PRECISION_BITS:
        raise ValueError(f"unsupported Gaussian rANS precision: {precision_bits}")
    shape = (1, int(channels), int(height), int(width))
    if expected_shape is not None and tuple(expected_shape) != shape:
        raise ValueError(f"Gaussian rANS shape {shape} does not match HMS shape {expected_shape}")
    if max_symbol - min_symbol + 1 != alphabet_size:
        raise ValueError("Gaussian rANS alphabet metadata is inconsistent")
    if table_count <= 0 or table_count > 256:
        raise ValueError(f"invalid Gaussian table count: {table_count}")

    grid_h = (height + block_h - 1) // block_h
    grid_w = (width + block_w - 1) // block_w
    context_count = channels * grid_h * grid_w
    offset = HEADER_SIZE
    context_end = offset + context_count
    if context_end > len(payload):
        raise ValueError("truncated Gaussian context indexes")
    context_indexes = np.frombuffer(payload[offset:context_end], dtype=np.uint8).copy()
    if context_indexes.size and int(context_indexes.max()) >= table_count:
        raise ValueError("Gaussian context index references a missing table")
    offset = context_end

    cdf_items = alphabet_size + 1
    table_end = offset + table_count * cdf_items * 2
    if table_end > len(payload):
        raise ValueError("truncated Gaussian CDF tables")
    cdf_array = np.frombuffer(
        payload[offset:table_end], dtype="<u2"
    ).reshape(table_count, cdf_items)
    cdfs = [cdf_array[index] for index in range(table_count)]
    for cdf in cdfs:
        if int(cdf[0]) != 0 or int(cdf[-1]) != TOTAL_FREQUENCY:
            raise ValueError("invalid Gaussian CDF endpoints")
        if np.any(cdf[1:].astype(np.int32) <= cdf[:-1].astype(np.int32)):
            raise ValueError("Gaussian CDF is not strictly increasing")
    offset = table_end
    rans_end = offset + int(rans_size)
    if rans_end != len(payload):
        raise ValueError("Gaussian rANS payload size mismatch")
    decoded = _rans_decode(
        payload[offset:rans_end],
        channels * height * width,
        min_symbol,
        cdfs,
        context_indexes,
        height,
        width,
        block_h,
        block_w,
    )
    return torch.from_numpy(decoded.reshape(shape))
