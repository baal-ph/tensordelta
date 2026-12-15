# TensorDelta

**Lossless storage for sequences of neural network training checkpoints.**

A training run saves the same tensors again and again, and almost nothing
changes between saves. Generic compressors cannot see that structure.
TensorDelta can: it encodes every tensor against its predecessors in the
sequence and stores only what actually moved, at a fraction of the size of
the best generic baseline, with byte exact restore verified by hash.

## Results

| Corpus | Raw | Solid LZMA | TensorDelta | vs solid |
|---|---|---|---|---|
| Pythia 70m, 9 real checkpoints (bf16) | 1,494 MB | 1,111 MB | 808 MB | 1.375x |
| Synthetic production like run, 20 checkpoints (fp32) | 305 MB | 275 MB | 215 MB | 1.276x |

Solid LZMA is the strongest generic baseline we know of for this data
(one LZMA stream over the whole sequence, preset 6). TensorDelta beats it
on real checkpoints, not just on synthetic data, and every number above
comes with a byte exact restore check over every tensor.

## How it works

1. **Ordered float transform.** Floats and bfloat16 values are mapped to
   order preserving integers, so small numeric changes become small
   integer changes.
2. **Per tensor mode competition.** Every tensor block competes across
   encodings and keeps the smallest: first order delta, second order
   trajectory prediction (current step extrapolated from the last two),
   XOR, raw, and sparse residual modes that store only the positions and
   values that moved. In late training most weights do not move enough to
   change their stored value, and the sparse modes take full advantage.
3. **Byte plane transposition.** Residual integers are split into byte
   planes so the entropy coder sees long, regular runs.
4. **LZMA backend.** Commodity, dependency light, everywhere available.
5. **Sampled scoring.** Candidates are ranked on a stratified sample
   instead of a full compression pass each, which cuts encode time
   several fold at negligible ratio cost. A fresh base checkpoint is
   written every 12 saves so any point in the run stays reachable.

## Install and command line tool

```
pip install .
```

Point it at a folder of `.npz` checkpoint files, one file per save. File
name order is the sequence order.

```
tensordelta pack   my_run/          my_run.td
tensordelta unpack my_run.td        restored/
tensordelta info   my_run.td
```

Restore is byte exact, including each tensor's original numpy dtype.
Supported tensor element sizes are 1, 2, and 4 bytes (float32, bfloat16,
float16, int32, uint8, bool, and friends). Tensors of other element sizes
are refused with a clear error rather than silently altered, because the
lossless promise comes first.

## Library usage

```python
import tensordelta as td

# checkpoints: an iterable of dicts mapping tensor name to
# (dtype, shape, ndarray), dtype one of "fp32", "bf16", "u8"
archive_bytes, stats = td.pack_stream4(checkpoints, jobs=1)

for tensors in td.unpack_iter4(archive_bytes):
    ...  # one checkpoint dict at a time, byte exact
```

bfloat16 tensors are passed as their uint16 view. Restore yields the same
(dtype, shape, ndarray) triples that went in.

Run the self test:

```
python3 test_tensordelta.py
```

## Honest limits

Encode is slower than generic compression (minutes per large run, not
seconds); restore is fast. The win is on sequences: a single checkpoint
gains little. Gains grow as the per step movement shrinks, which is the
normal shape of real training. This is a research grade tool released for
the community, and the benchmark scripts are included so anyone can check
the numbers on their own checkpoints.

## More from BAAL STUDIOS

TensorDelta is built and released by **BAAL STUDIOS**, an independent
studio publishing books, music, games, and tools.

- **The Broken Tavern** — the flagship dark fantasy series: novels,
  comics, music, and games at [thebrokentavern.com](https://thebrokentavern.com)
- **BAAL P H on YouTube** — streams, music, and the studio catalogue:
  [youtube.com/@BAALofgaming](https://youtube.com/@BAALofgaming)
- **Books** — The Broken Tavern novels and more, available through major
  book retailers
- **Music** — the BAAL P H catalogue on the major streaming platforms

## License

MIT. See LICENSE.
