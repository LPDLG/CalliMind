# GlyphAnchor excerpts

- `localization.py` combines candidate-to-slot attention with visual token
  evidence over available slots.
- `agreement.py` summarizes agreement between localization and recognition
  and calibrates uncertain visual belief.
- `support.py` reports attention concentration and candidate visual support.

These are intermediate visual-evidence operations. The learned controller,
final candidate arbitration, and language-decoder integration are omitted.
