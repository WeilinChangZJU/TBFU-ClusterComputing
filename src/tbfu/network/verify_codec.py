from __future__ import annotations
import numpy as np

P = 268650
BLOCK = 64
_F = np.dtype("<f4")
_U = np.dtype("<u4")
_WIDTH_NIBBLES = np.array([4, 5, 6, 8], np.uint8)
_ORDER = np.arange(8, dtype=np.uint32)
_SHIFT = 4 * _ORDER


def _vector(x):
    if not isinstance(x, np.ndarray) or x.ndim != 1 or (not x.size):
        raise ValueError("expected one nonempty FP32 vector")
    if x.dtype.kind != "f" or x.dtype.itemsize != 4:
        raise TypeError("expected FP32, no implicit precision conversion")
    return np.ascontiguousarray(x, dtype=_F)


def _pair(x, old):
    x, old = (_vector(x), _vector(old))
    if x.size != old.size:
        raise ValueError("endpoint lengths differ")
    return (x, old)


def _header(mode):
    return bytes((mode, 0, 0, 0))


def _message(blob, modes):
    data = memoryview(blob).cast("B")
    if len(data) < 4 or data[0] not in modes or any(data[1:4]):
        raise ValueError("invalid mode, reserved bytes or header")
    return (data[0], data[4:])


def _pack(codes, bits):
    lanes = 8 // bits
    out = np.zeros((len(codes) + lanes - 1) // lanes, dtype=np.uint8)
    for i in range(lanes):
        values = codes[i::lanes]
        out[: len(values)] |= values << i * bits
    return out.tobytes()


def _unpack(section, count, bits):
    if len(section) != (count * bits + 7) // 8:
        raise ValueError("truncated or overlong packed section")
    used = count * bits % 8
    if used and section[-1] >> used:
        raise ValueError("nonzero alignment bits")
    src = np.frombuffer(section, np.uint8)
    lanes = 8 // bits
    out = np.empty(count, dtype=np.uint8)
    for i in range(lanes):
        view = out[i::lanes]
        view[:] = src[: len(view)] >> i * bits & (1 << bits) - 1
    return out


def encode_exact(x, old) -> bytes:
    x, old = _pair(x, old)
    diff = x.view(_U) ^ old.view(_U)
    if not diff.any():
        return _header(0)
    tags = np.searchsorted(np.array([65535, 1048575, 16777215], _U), diff, side="left").astype(np.uint8)
    widths = _WIDTH_NIBBLES[tags]
    nibbles = int(widths.sum())
    compact_size = (len(tags) + 3) // 4 + (nibbles + 1) // 2
    if compact_size > x.nbytes:
        return _header(1) + x.tobytes()
    values = (diff[:, None] >> _SHIFT & 15).astype(np.uint8)
    payload = values[_ORDER < widths[:, None]]
    return _header(2) + _pack(tags, 2) + _pack(payload, 4)


def decode_exact(blob, old) -> np.ndarray:
    old = _vector(old)
    mode, body = _message(blob, (0, 1, 2))
    if mode == 0:
        if len(body):
            raise ValueError("unexpected identical-vector payload")
        return old.copy()
    if mode == 1:
        if len(body) != old.nbytes:
            raise ValueError("wrong raw vector length")
        return np.frombuffer(body, dtype=_F).copy()
    tag_bytes = (old.size + 3) // 4
    tags = _unpack(body[:tag_bytes], old.size, 2)
    widths = _WIDTH_NIBBLES[tags]
    payload = _unpack(body[tag_bytes:], int(widths.sum()), 4)
    values = np.zeros((len(old), 8), dtype=_U)
    values[_ORDER < widths[:, None]] = payload
    values <<= _SHIFT
    diff = np.bitwise_or.reduce(values, axis=1)
    return (old.view(_U) ^ diff).astype(_U, copy=False).view(_F)


def encode_low(x, old, bits) -> bytes:
    if bits not in (4, 8):
        raise ValueError("signed residual width must be 4 or 8")
    x, old = _pair(x, old)
    bits = int(bits)
    limit = (1 << bits - 1) - 1
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        delta = np.subtract(x, old, dtype=np.float32)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite or overflowing FP32 delta")
        peaks = np.maximum.reduceat(np.abs(delta), np.arange(0, len(x), BLOCK))
        scales = (peaks * np.float32(1 / limit)).astype(_F, copy=False)
        scales[scales == 0] = 1.0
        levels = np.rint(delta / np.repeat(scales, BLOCK)[: len(x)])
        levels = np.clip(levels, -limit, limit).astype(np.int8)
    codes = levels.view(np.uint8) & (1 << bits) - 1
    return _header(3 if bits == 4 else 4) + scales.tobytes() + _pack(codes, bits)


def decode_low(blob, old) -> np.ndarray:
    old = _vector(old)
    mode, body = _message(blob, (3, 4))
    bits = 4 if mode == 3 else 8
    blocks = (old.size + BLOCK - 1) // BLOCK
    boundary = 4 * blocks
    if len(body) != boundary + (old.size * bits + 7) // 8:
        raise ValueError("wrong quantized message length")
    scales = np.frombuffer(body[:boundary], dtype=_F)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("scales must be finite and positive")
    codes = _unpack(body[boundary:], old.size, bits)
    sign = 1 << bits - 1
    if (codes == sign).any():
        raise ValueError("unused signed minimum code")
    q = (codes ^ sign).astype(np.int16) - sign
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        correction = q.astype(np.float32) * np.repeat(scales, BLOCK)[: old.size]
        result = old + correction
    if not np.isfinite(result).all():
        raise ValueError("nonfinite decoded value")
    return result.astype(_F, copy=False)


def _scalar_exact(x, old):
    raw = [int(a) ^ int(b) for a, b in zip(x.view(_U), old.view(_U))]
    if not any(raw):
        return bytes(4)
    tags = payload = position = 0
    for i, d in enumerate(raw):
        tag, width = next(((j, w) for j, w in enumerate((16, 20, 24, 32)) if d < 2**w))
        tags |= tag << 2 * i
        payload |= d << position
        position += width
    data = tags.to_bytes((len(raw) + 3) // 4, "little") + payload.to_bytes((position + 7) // 8, "little")
    return bytes((1, 0, 0, 0)) + x.tobytes() if len(data) > len(x) * 4 else bytes((2, 0, 0, 0)) + data


def _scalar_low(x, old, bits):
    import struct

    limit = 2 ** (bits - 1) - 1
    section = bytearray()
    packed = position = 0
    result = np.empty_like(x)
    for start in range(0, len(x), BLOCK):
        ids = range(start, min(start + BLOCK, len(x)))
        diff = [np.float32(x[k] - old[k]) for k in ids]
        scale = np.float32(max(map(abs, diff)) * np.float32(1 / limit)) or np.float32(1)
        section.extend(struct.pack("<f", scale))
        for i, d in zip(ids, diff):
            q = max(-limit, min(limit, round(float(np.float32(d / scale)))))
            packed |= q % (1 << bits) << position
            position += bits
            result[i] = np.float32(old[i] + np.float32(q) * scale)
    data = (
        bytes((3 if bits == 4 else 4, 0, 0, 0))
        + bytes(section)
        + packed.to_bytes((position + 7) // 8, "little")
    )
    return (data, result)


def self_test():
    import struct

    rng = np.random.default_rng(9860)

    def reject(f, *args):
        try:
            f(*args)
        except (ValueError, TypeError):
            return
        raise AssertionError("malformed input accepted")

    counts = [0] * 5
    for n in (1, 2, 3, 4, 5, 7, 8, 15, 63, 64, 65, 127, 128, 129, 257, 1025, P):
        old = rng.normal(size=n).astype(_F)
        for high in (0, 16, 20, 24, 32):
            diff = rng.integers(0, 1 << high, size=n, dtype=_U)
            x = (old.view(_U) ^ diff).view(_F)
            wire = encode_exact(x, old)
            counts[wire[0]] += 1
            assert type(wire) is bytes
            assert decode_exact(wire, old).tobytes() == x.tobytes()
            assert len(wire) <= 4 + old.nbytes
            if n < P:
                assert wire == _scalar_exact(x, old)
        x = rng.normal(size=n).astype(_F)
        x[: min(n, 64)] = old[: min(n, 64)]
        for bits in (4, 8):
            data = encode_low(x, old, bits)
            counts[data[0]] += 1
            assert len(data) == 4 + 4 * ((n + 63) // 64) + (n * bits + 7) // 8
            assert data[4:8] == struct.pack("<f", 1.0)
            decoded = decode_low(data, old)
            if n < P:
                oracle, answer = _scalar_low(x, old, bits)
                assert data == oracle and decoded.tobytes() == answer.tobytes()
            else:
                scales = np.frombuffer(data, dtype=_F, offset=4, count=(n + 63) // 64)
                assert (np.abs(decoded - x) <= np.repeat(scales, 64)[:n] * 0.5 + 2e-06).all()
                print("bits", bits, "vector", n, "bytes", len(data), "tail", n % 64)
            reject(decode_low, data[:-1], old)
            reject(decode_low, data + b"\x00", old)
    words = np.array(
        [
            65535,
            65536,
            1048575,
            1048576,
            16777215,
            16777216,
            2147483648,
            2143289410,
            4294967295,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        dtype=_U,
    )
    old = np.zeros(len(words), dtype=_F)
    exact = encode_exact(words.view(_F), old)
    assert exact[0] == 2 and exact == _scalar_exact(words.view(_F), old)
    assert decode_exact(exact, old).tobytes() == words.tobytes()
    reject(decode_exact, exact[:-1], old)
    reject(decode_exact, exact + b"\x00", old)
    reject(decode_exact, bytes((0, 1, 0, 0)), old)
    reject(decode_exact, b"\x01", old)
    a = np.array([65536, 1, 2], _U).view(_F)
    blob = encode_exact(a, old[:3])
    assert blob[0] == 2 and blob == _scalar_exact(a, old[:3])
    reject(decode_exact, blob[:-1] + bytes([blob[-1] | 128]), old[:3])
    for bits in (4, 8):
        limit = (1 << bits - 1) - 1
        x = np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5, limit, -limit, 0], _F)
        data = encode_low(x, old[:9], bits)
        assert data == _scalar_low(x, old[:9], bits)[0]
        assert decode_low(data, old[:9]).tolist() == [0.0, 0.0, 2.0, -2.0, 2.0, -2.0, limit, -limit, 0.0]
        reject(decode_low, data[:4] + bytes(4) + data[8:], old[:9])
        reject(decode_low, data[:8] + bytes([1 << bits - 1]) + data[9:], old[:9])
    reject(encode_low, old, old, 3)
    reject(encode_low, words.view(_F), old, 8)
    reject(encode_exact, old, old[:-1])
    reject(encode_exact, old.astype(float), old)
    assert all(counts)
    print("CPU byte round-trip and scalar oracle checks passed", counts)


if __name__ == "__main__":
    self_test()
