# EviRestore Version B excerpts

- `prefix.py` decodes already-generated tokens for a prefix-conditioned
  evidence query. The retrieval engine itself is not included.
- `alignment.py` maps region-level evidence to cached visual slots.
- `evidence.py` shows score normalization, local evidence summaries,
  visual agreement, and a residual norm bound.
- `residual.py` shows an isolated direction-and-magnitude residual operation.

These fragments do not form the complete restoration network or online
decoder. They contain no retrieval index, training procedure, or generation
protocol.
