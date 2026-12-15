"""
TensorDelta: lossless storage for sequences of neural network checkpoints.

Stores a training run checkpoint sequence far smaller than generic
compression by encoding each tensor against its predecessors: an ordered
float transform, per tensor mode competition (delta, second order
trajectory prediction, XOR, sparse residual, raw), byte plane
transposition, and an LZMA backend. Restore is byte exact, verified by
hash in the test suite.

Part of the BAAL STUDIOS open tooling line. https://thebrokentavern.com
"""
import io, json, lzma, struct
from concurrent.futures import ProcessPoolExecutor
import numpy as np

PRESET = 6
BASE_EVERY = 12

def _lz(b): return lzma.compress(b, preset=PRESET)

def ordered_u16(bf16_u16):
    x = bf16_u16.astype(np.int32)
    return np.where(x & 0x8000, (~x) & 0xFFFF, x | 0x8000).astype(np.uint16)

def unordered_u16(o):
    x = o.astype(np.int32)
    return np.where(x & 0x8000, x & 0x7FFF, (~x) & 0xFFFF).astype(np.uint16)

def ordered_u32(f32):
    x = f32.view(np.int32)
    return np.where(x < 0, ~x, x | 0x80000000).astype(np.uint32)

def unordered_u32(o):
    x = o.astype(np.int64)
    return np.where(x & 0x80000000, x & 0x7FFFFFFF, (~x) & 0xFFFFFFFF).astype(np.uint32)

def planes_u(u, width):
    return b"".join(u.astype(f"<u{width}").view(np.uint8).reshape(-1, width)[:, i].tobytes()
                    for i in range(width - 1, -1, -1))

def unplanes_u(data, count, width):
    cols = [np.frombuffer(data[i * count:(i + 1) * count], dtype=np.uint8)
            for i in range(width)]
    arr = np.stack(cols[::-1], axis=1)
    return arr.copy().view(f"<u{width}").ravel()

def zz(d): return np.where(d < 0, -2 * d - 1, 2 * d)
def unzz(z): return np.where(z % 2 == 0, z // 2, -((z + 1) // 2))

SAMPLE_BYTES = 512 * 1024
SPARSE_MIN_ZEROFRAC = 0.30
RUNNER_UP_MARGIN = 0.03

# ---------- sparse payload helpers ----------
def sparse_payloads(resid, width):
    """resid: int64 residual array. Returns {suffix: bytes} for BM and GAP."""
    nz_idx = np.nonzero(resid)[0]
    vals = zz(resid[nz_idx]).astype(np.uint64)
    val_part = planes_u(vals, width)
    bm = np.packbits(resid != 0).tobytes()
    out = {"BM": bm + val_part}
    gaps = np.diff(nz_idx, prepend=0)
    if len(nz_idx):
        gaps[0] = nz_idx[0]
    gap_part = planes_u(zz(gaps).astype(np.uint64), 4)
    out["GAP"] = struct.pack("<Q", len(gap_part)) + gap_part + val_part
    return out

def sparse_resid(payload, suffix, count, width):
    if suffix == "BM":
        nbytes = (count + 7) // 8
        bits = np.unpackbits(np.frombuffer(payload[:nbytes], dtype=np.uint8))[:count]
        idx = np.nonzero(bits)[0]
        vals = unzz(unplanes_u(payload[nbytes:], len(idx), width).astype(np.int64))
    else:
        (glen,) = struct.unpack_from("<Q", payload, 0)
        gaps = unzz(unplanes_u(payload[8:8 + glen], _gap_count(payload, glen, width, count), 4).astype(np.int64))
        idx = np.cumsum(gaps)
        nvals = len(idx)
        vals = unzz(unplanes_u(payload[8 + glen:], nvals, width).astype(np.int64))
    r = np.zeros(count, dtype=np.int64)
    r[idx] = vals
    return r

def _gap_count(payload, glen, width, count):
    # gap part holds one u32 per nonzero; its length is width4 * nnz
    return glen // 4

# ---------- transforms ----------
def transforms4(arr, dtype, prev, prev2):
    if dtype == "u8":
        return {"RAW": np.ascontiguousarray(arr, dtype=np.uint8).tobytes()}
    if dtype == "bf16":
        cur = arr.astype(np.uint16).ravel()
        width = 4
        if prev is None:
            return {"BASE_PLANES": planes_u(ordered_u16(cur), 2),
                    "BASE_RAWPLANES": planes_u(cur, 2),
                    "RAW": cur.astype("<u2").tobytes()}
        co = ordered_u16(cur).astype(np.int64)
        po = ordered_u16(prev.astype(np.uint16).ravel()).astype(np.int64)
        resid = co - po
        out = {"DELTA": planes_u(zz(resid).astype(np.uint64), width),
               "XOR": planes_u((cur ^ prev.astype(np.uint16).ravel()).astype(np.uint16), 2),
               "RAW": cur.astype("<u2").tobytes()}
        zf = float(np.mean(resid == 0)) if resid.size else 0.0
        if zf >= SPARSE_MIN_ZEROFRAC:
            for suf, p in sparse_payloads(resid, width).items():
                out["SPARSE_" + suf] = p
        if prev2 is not None:
            p2 = ordered_u16(prev2.astype(np.uint16).ravel()).astype(np.int64)
            resid2 = co - (2 * po - p2)
            out["PREDICT2"] = planes_u(zz(resid2).astype(np.uint64), width)
            zf2 = float(np.mean(resid2 == 0)) if resid2.size else 0.0
            if zf2 >= SPARSE_MIN_ZEROFRAC:
                for suf, p in sparse_payloads(resid2, width).items():
                    out["SP2_" + suf] = p
        return out
    else:  # float32
        cur = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        width = 8
        if prev is None:
            return {"BASE_PLANES": planes_u(ordered_u32(cur), 4),
                    "BASE_RAWPLANES": planes_u(cur.view(np.uint32), 4),
                    "RAW": cur.tobytes()}
        co = ordered_u32(cur).astype(np.int64)
        po = ordered_u32(np.ascontiguousarray(prev, dtype=np.float32).ravel()).astype(np.int64)
        resid = co - po
        cb = cur.view(np.uint32); pb = np.ascontiguousarray(prev, dtype=np.float32).ravel().view(np.uint32)
        out = {"DELTA": planes_u(zz(resid).astype(np.uint64), width),
               "XOR": planes_u((cb ^ pb).astype(np.uint32), 4),
               "RAW": cur.tobytes()}
        zf = float(np.mean(resid == 0)) if resid.size else 0.0
        if zf >= SPARSE_MIN_ZEROFRAC:
            for suf, p in sparse_payloads(resid, width).items():
                out["SPARSE_" + suf] = p
        if prev2 is not None:
            p2 = ordered_u32(np.ascontiguousarray(prev2, dtype=np.float32).ravel()).astype(np.int64)
            resid2 = co - (2 * po - p2)
            out["PREDICT2"] = planes_u(zz(resid2).astype(np.uint64), width)
            zf2 = float(np.mean(resid2 == 0)) if resid2.size else 0.0
            if zf2 >= SPARSE_MIN_ZEROFRAC:
                for suf, p in sparse_payloads(resid2, width).items():
                    out["SP2_" + suf] = p
        return out

def invert4(mode, data, dtype, shape, prev, prev2):
    count = int(np.prod(shape))
    if dtype == "u8":
        return np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
    if mode == "RAW":
        if dtype == "bf16":
            return np.frombuffer(data, dtype="<u2").reshape(shape).copy()
        return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
    if dtype == "bf16":
        width = 4
        if mode == "BASE_PLANES":
            return unordered_u16(unplanes_u(data, count, 2).astype(np.uint16)).reshape(shape).copy()
        if mode == "BASE_RAWPLANES":
            return unplanes_u(data, count, 2).astype(np.uint16).reshape(shape).copy()
        if mode == "XOR":
            x = unplanes_u(data, count, 2).astype(np.uint16)
            return (x ^ prev.astype(np.uint16).ravel()).reshape(shape).copy()
        po = ordered_u16(prev.astype(np.uint16).ravel()).astype(np.int64)
        if mode.startswith("SPARSE"):
            d = sparse_resid(data, mode.rsplit("_", 1)[1], count, width)
        elif mode.startswith("SP2"):
            d = sparse_resid(data, mode.rsplit("_", 1)[1], count, width)
            p2 = ordered_u16(prev2.astype(np.uint16).ravel()).astype(np.int64)
            return unordered_u16(((2 * po - p2) + d).astype(np.uint16)).reshape(shape).copy()
        elif mode == "DELTA":
            d = unzz(unplanes_u(data, count, width).astype(np.int64))
        else:  # PREDICT2
            d = unzz(unplanes_u(data, count, width).astype(np.int64))
            p2 = ordered_u16(prev2.astype(np.uint16).ravel()).astype(np.int64)
            return unordered_u16(((2 * po - p2) + d).astype(np.uint16)).reshape(shape).copy()
        return unordered_u16((po + d).astype(np.uint16)).reshape(shape).copy()
    else:
        width = 8
        if mode == "BASE_PLANES":
            return unordered_u32(unplanes_u(data, count, 4)).view(np.float32).reshape(shape).copy()
        if mode == "BASE_RAWPLANES":
            return unplanes_u(data, count, 4).view(np.float32).reshape(shape).copy()
        if mode == "XOR":
            x = unplanes_u(data, count, 4)
            pb = np.ascontiguousarray(prev, dtype=np.float32).ravel().view(np.uint32)
            return (x ^ pb).astype(np.uint32).view(np.float32).reshape(shape).copy()
        po = ordered_u32(np.ascontiguousarray(prev, dtype=np.float32).ravel()).astype(np.int64)
        if mode.startswith("SPARSE"):
            d = sparse_resid(data, mode.rsplit("_", 1)[1], count, width)
        elif mode.startswith("SP2"):
            d = sparse_resid(data, mode.rsplit("_", 1)[1], count, width)
            p2 = ordered_u32(np.ascontiguousarray(prev2, dtype=np.float32).ravel()).astype(np.int64)
            return unordered_u32((2 * po - p2) + d).view(np.float32).reshape(shape).copy()
        elif mode == "DELTA":
            d = unzz(unplanes_u(data, count, width).astype(np.int64))
        else:
            d = unzz(unplanes_u(data, count, width).astype(np.int64))
            p2 = ordered_u32(np.ascontiguousarray(prev2, dtype=np.float32).ravel()).astype(np.int64)
            return unordered_u32((2 * po - p2) + d).view(np.float32).reshape(shape).copy()
        return unordered_u32(po + d).view(np.float32).reshape(shape).copy()

# ---------- sampled scoring ----------
def _sample(data):
    n = len(data)
    if n <= SAMPLE_BYTES:
        return data, True
    chunks = 16
    per = SAMPLE_BYTES // chunks
    step = n // chunks
    parts = [data[i * step: i * step + per] for i in range(chunks)]
    return b"".join(parts), False

def _estimate(data):
    s, exact = _sample(data)
    c = len(_lz(s))
    if exact:
        return float(c), True
    return c * (len(data) / len(s)), False

def pick_winner(cands):
    scored = []
    for mode, data in cands.items():
        est, exact = _estimate(data)
        scored.append((est, mode, exact))
    scored.sort()
    est0, mode0, exact0 = scored[0]
    blob0 = _lz(cands[mode0])
    if len(scored) > 1:
        est1, mode1, exact1 = scored[1]
        if est1 <= est0 * (1 + RUNNER_UP_MARGIN) and not (exact0 and exact1):
            blob1 = _lz(cands[mode1])
            if len(blob1) < len(blob0):
                return mode1, blob1
    return mode0, blob0

def _score_task(task):
    name, dtype, arr, prev, prev2, is_base = task
    cands = transforms4(arr, dtype, None if is_base else prev,
                        None if (is_base or prev2 is None) else prev2)
    mode, blob = pick_winner(cands)
    return name, mode, blob

def pack_stream4(checkpoints, jobs=1):
    manifest = {"format": 2, "base_every": BASE_EVERY, "checkpoints": []}
    blocks = []
    mode_counts = {}
    prev = None; prev2 = None
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs and jobs > 1 else None
    try:
        for ci, tensors in enumerate(checkpoints):
            is_base = (ci % BASE_EVERY == 0) or prev is None
            entry = {"base": is_base, "tensors": {}}
            tasks = []
            for name in sorted(tensors):
                dtype, shape, arr = tensors[name]
                tasks.append((name, dtype, arr,
                              None if is_base else prev[name][2],
                              None if (is_base or prev2 is None) else prev2[name][2],
                              is_base))
            if pool:
                results = list(pool.map(_score_task, tasks))
            else:
                results = [_score_task(t) for t in tasks]
            by_name = {n: (m, b) for n, m, b in results}
            for name in sorted(tensors):
                dtype, shape, arr = tensors[name]
                mode, blob = by_name[name]
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                blocks.append(blob)
                entry["tensors"][name] = {"mode": mode, "dtype": dtype, "shape": list(shape)}
            manifest["checkpoints"].append(entry)
            prev2 = prev; prev = tensors
    finally:
        if pool:
            pool.shutdown()
    mc = _lz(json.dumps(manifest).encode())
    out = io.BytesIO()
    out.write(b"TDLTR002")
    out.write(struct.pack("<Q", len(mc))); out.write(mc)
    out.write(struct.pack("<I", len(blocks)))
    for b in blocks: out.write(struct.pack("<Q", len(b)))
    for b in blocks: out.write(b)
    return out.getvalue(), {"mode_counts": mode_counts}

def unpack_iter4(archive):
    assert archive[:8] == b"TDLTR002"
    pos = 8
    (mlen,) = struct.unpack_from("<Q", archive, pos); pos += 8
    manifest = json.loads(lzma.decompress(archive[pos:pos + mlen])); pos += mlen
    (n,) = struct.unpack_from("<I", archive, pos); pos += 4
    lens = []
    for _ in range(n):
        (l,) = struct.unpack_from("<Q", archive, pos); pos += 8
        lens.append(l)
    blocks = []
    for l in lens:
        blocks.append(archive[pos:pos + l]); pos += l
    bi = 0
    prev = None; prev2 = None
    for entry in manifest["checkpoints"]:
        tensors = {}
        for name in sorted(entry["tensors"]):
            meta = entry["tensors"][name]
            data = lzma.decompress(blocks[bi]); bi += 1
            if entry["base"]:
                arr = invert4(meta["mode"], data, meta["dtype"], meta["shape"], None, None)
            else:
                arr = invert4(meta["mode"], data, meta["dtype"], meta["shape"],
                              prev[name][2], prev2[name][2] if prev2 else None)
            tensors[name] = (meta["dtype"], tuple(meta["shape"]), arr)
        prev2 = prev; prev = tensors
        yield tensors
