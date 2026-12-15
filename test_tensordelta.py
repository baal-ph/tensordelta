"""Round trip test: pack a small synthetic checkpoint sequence and require
byte exact restore of every tensor. Run: python3 test_tensordelta.py"""
import numpy as np
import tensordelta as td

def main():
    rng = np.random.default_rng(3)
    base_w = (rng.standard_normal((200, 300)) * 0.02).astype(np.float32)
    base_b = rng.integers(0, 65536, (400, 500)).astype(np.uint16)

    def mk(step):
        w = base_w.copy(); b = base_b.copy()
        if step:
            m = rng.random(w.shape) < 0.03
            w = w + (m * rng.standard_normal(w.shape) * 0.001).astype(np.float32)
            mb = rng.random(b.shape) < 0.02
            b = np.where(mb, (b.astype(np.int64) + rng.integers(-3, 4, b.shape)).astype(np.uint16), b)
        return {"w": ("fp32", w.shape, w), "b": ("bf16", b.shape, b),
                "mask": ("u8", (64,), rng.integers(0, 2, 64).astype(np.uint8))}

    cks = [mk(i) for i in range(4)]
    arch, stats = td.pack_stream4(iter(cks))
    restored = list(td.unpack_iter4(arch))
    assert len(restored) == len(cks)
    for orig, rest in zip(cks, restored):
        for k in orig:
            assert orig[k][0] == rest[k][0] and orig[k][1] == rest[k][1]
            assert np.array_equal(orig[k][2], rest[k][2]), f"mismatch in {k}"
    print("round trip byte exact: OK")
    print("mode counts:", stats["mode_counts"])
    print("archive bytes:", len(arch))

if __name__ == "__main__":
    main()
