"""TensorDelta command line tool.

Packs a folder of .npz checkpoint files (one per save, sorted by file
name gives the sequence order) into a single .td archive, and restores
them byte exact.

    tensordelta pack   CHECKPOINT_DIR OUT.td
    tensordelta unpack IN.td OUT_DIR
    tensordelta info   IN.td

Supported tensor element sizes: 1, 2, and 4 bytes (float32, bfloat16,
float16, int32, uint8, bool, and friends). The codec core is bit exact
for any dtype of those sizes; the true numpy dtype of every tensor is
recorded in the archive and restored. Tensors of other element sizes
(for example float64 or int64) are refused with a clear error, because
the lossless promise comes first.
"""
import io, json, lzma, os, struct, sys
import numpy as np
import tensordelta as td

MAGIC = b"TDCLI001"
_CODEC_DTYPE = {1: "u8", 2: "bf16", 4: "fp32"}

def _load_npz(path):
    tensors, meta = {}, {}
    with np.load(path) as z:
        for name in z.files:
            arr = z[name]
            esize = arr.dtype.itemsize
            if esize not in _CODEC_DTYPE:
                raise SystemExit(
                    f"{path}: tensor '{name}' has element size {esize} "
                    f"(dtype {arr.dtype}); only 1, 2, or 4 byte tensors are supported")
            if esize == 1:
                view = np.ascontiguousarray(arr, dtype=np.uint8)
            elif esize == 2:
                view = np.ascontiguousarray(arr).view(np.uint16)
            else:
                view = np.ascontiguousarray(arr).view(np.float32)
            tensors[name] = (_CODEC_DTYPE[esize], tuple(arr.shape), view)
            meta[name] = {"dtype": arr.dtype.str, "shape": list(arr.shape)}
    return tensors, meta

def _restore(tensors, meta):
    out = {}
    for name, (cdtype, shape, arr) in tensors.items():
        dt = np.dtype(meta[name]["dtype"])
        if dt.itemsize == 1:
            out[name] = np.ascontiguousarray(arr, dtype=np.uint8).view(dt).reshape(shape)
        elif dt.itemsize == 2:
            out[name] = np.ascontiguousarray(arr).view(np.uint16).view(dt).reshape(shape)
        else:
            out[name] = np.ascontiguousarray(arr, dtype=np.float32).view(dt).reshape(shape)
    return out

def cmd_pack(src_dir, out_path):
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".npz"))
    if not files:
        raise SystemExit(f"no .npz files in {src_dir}")
    metas = []
    def gen():
        for f in files:
            tensors, meta = _load_npz(os.path.join(src_dir, f))
            metas.append({"file": f, "tensors": meta})
            yield tensors
    archive, stats = td.pack_stream4(gen())
    head = json.dumps({"checkpoints": metas}).encode()
    with open(out_path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<Q", len(head))); fh.write(head)
        fh.write(archive)
    raw = sum(os.path.getsize(os.path.join(src_dir, f)) for f in files)
    print(f"packed {len(files)} checkpoints: {os.path.getsize(out_path)/1e6:.2f} MB "
          f"(npz files total {raw/1e6:.2f} MB)")
    print("modes:", stats["mode_counts"])

def _read_archive(path):
    data = open(path, "rb").read()
    assert data[:8] == MAGIC, "not a tensordelta CLI archive"
    (hlen,) = struct.unpack_from("<Q", data, 8)
    head = json.loads(data[16:16 + hlen])
    return head, data[16 + hlen:]

def cmd_unpack(in_path, out_dir):
    head, archive = _read_archive(in_path)
    os.makedirs(out_dir, exist_ok=True)
    for entry, tensors in zip(head["checkpoints"], td.unpack_iter4(archive)):
        arrays = _restore(tensors, entry["tensors"])
        np.savez(os.path.join(out_dir, entry["file"]), **arrays)
    print(f"restored {len(head['checkpoints'])} checkpoints to {out_dir}")

def cmd_info(in_path):
    head, archive = _read_archive(in_path)
    total_tensors = sum(len(e["tensors"]) for e in head["checkpoints"])
    print(f"checkpoints: {len(head['checkpoints'])}  tensors per checkpoint: "
          f"{len(head['checkpoints'][0]['tensors']) if head['checkpoints'] else 0}  "
          f"archive bytes: {os.path.getsize(in_path)}")

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] == "pack":
        cmd_pack(argv[1], argv[2])
    elif len(argv) == 3 and argv[0] == "unpack":
        cmd_unpack(argv[1], argv[2])
    elif len(argv) == 2 and argv[0] == "info":
        cmd_info(argv[1])
    else:
        print(__doc__)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
