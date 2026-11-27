# Data pipeline

1. **Audit** (`dataset audit`): counts, class names, image sizes, license block, compared with documented values.
2. **Parse**: classes mapped by name (aliases `person->human`, `bike->bicycle`); invalid boxes counted by reason.
3. **Crop**: square region = box side x (1 + 2*margin), shifted into the image, bilinear resize to `crop.size`.
4. **Split**: frames grouped by source video (first 14 digits of the file name); exhaustive search over the 8 groups
   for the split closest to 60/10/30 by crop count with every class in every split. Frames are 200 ms apart, so a
   random split would leak near-duplicates.
5. **Write + manifest**: arrays, per-sample metadata, SHA-256 of every file, config hash, content fingerprint.
6. **Verify**: `dataset verify` re-hashes; tampering is detected (tested).

Known weaknesses: no background class exists in the annotations (none is invented); with 8 videos the split is
coarse; the real annotation schema and the grouping regex are NOT VALIDATED until real files are supplied.
