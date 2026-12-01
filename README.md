# CalliMind selected code excerpts

This directory presents selected implementation fragments for the three
modules described in CalliMind. The code is organized by module and operation
so each excerpt can be inspected in context. This is a partial release, not a
runnable CalliMind system or a reproducibility package.

```text
modules/
  calliflow/
    geometry.py          region and directed-pair features
    relations.py         pair geometry and local relation proposals
    attention.py         one geometry-biased attention layer
  evirestore_version_b/
    prefix.py            generated-prefix evidence query
    alignment.py         region-to-visual-slot evidence mapping
    evidence.py          local evidence summaries and residual limits
    residual.py          directional latent residual operation
  glyphanchor/
    localization.py      candidate-to-slot localization
    agreement.py         visual agreement and belief calibration
    support.py           candidate support statistics
vision/                   attention, resampling, and visual operations
image/                    image loading, transforms, tiling, and padding
color/                    RGB frequency and rectangular masking
layout/                   coordinate conversion and box merging
geometry/                 box and interval operations
callimuse数据集samples/      15 visual samples
```

Each folder contains a short README describing the operations it contains.

This snapshot does not contain the detector, full CalliMind architecture,
learned candidate selection policy, retrieval index, training or evaluation
code, experiment protocol, configuration, annotations, dataset splits, or
model weights. The sample images are visual examples only.
