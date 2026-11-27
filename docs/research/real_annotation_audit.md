# Real annotation audit (measured on the user-supplied file)

Input: `annotations.json` supplied by the user, 26,238,060 bytes, SHA-256
`3bc6bf049e3430f450ac7bf6933695fe7abc4ce491c31a28c48351c8c86f1ceb`. Produced by `dataset audit`; raw output in
`real_annotation_audit.json`. **Only the annotation file was available. The 2.2 GB frames were not**, so everything
that needs pixels (crops, images-vs-annotation size checks, training, any metric) is still NOT MEASURED.

## Measured facts

| Item | Measured |
|---|---|
| Top-level keys | `info`, `licenses`, `categories`, `annotations` |
| `info` | description "AUAIR 2019 Dataset", version 1.0, contributor Ilker Bozcan, created 2019/10/01 |
| Categories (file order) | Human, Car, Truck, Van, Motorbike, Bicycle, Bus, Trailer (mapped by name) |
| Frames | 32,823 (matches the documented count) |
| Box instances in file | **132,031** (documented: 132,034; a third-party report also gave 132,031; difference of 3 unexplained) |
| Invalid boxes | 54 with non-positive width/height (rejected and counted); 3 frames have no valid box |
| Frame keys | `image_name`, `image_width:` (stray colon, handled), `image_height`, `platform`, `time` (dict), `longtitude` (sic), `latitude`, `altitude`, `linear_x/y/z`, `angle_phi/theta/psi`, `bbox` |
| Box keys | `top`, `left`, `height`, `width`, `class` |
| Image size | 1920 x 1080 in the first frame; all frames carry a size |
| Altitude | 2,806 to 30,625 (values consistent with millimetres, i.e. about 2.8 to 30.6 m) |
| Box shorter side | p1 = 11 px, p5 = 18 px, median = 65 px (at 1920x1080) |
| Duplicate image names | 0 |

Instances per class (valid boxes): car 102,581; van 9,992; truck 9,540; human 5,152; trailer 2,537; bicycle 1,128;
bus 729; motorbike 318. The data is heavily imbalanced (car is about 78 percent), so macro-F1 and class weighting stay justified.

## License (resolved from the file itself)

The file's `licenses` block lists **CC BY-NC-SA 2.0** and **CC BY-NC 2.0** (non-commercial). The dataset web pages say
CC-BY. The file is the stricter statement: treat the data as **non-commercial** and keep attribution. Use for a
portfolio or research project is plausible; use inside a commercial product is not covered. Not legal advice.

## Grouping rule (corrected)

File names look like `frame_20190829091111_x_0001973.jpg`. The original rule `^(\d{14})` matched nothing (0 groups).
The rule is now `^(?:frame_)?(\d{14})`, which yields **8 groups** with 0 unmatched frames, one per video:

| Video id | Frames | human | car | truck | van | motorbike | bicycle | bus | trailer |
|---|---|---|---|---|---|---|---|---|---|
| 20190829091111 | 2,592 | 2,085 | 4,034 | 7 | 141 | 1 | 22 | 0 | 10 |
| 20190905091750 | 5,734 | 425 | 12,347 | 1,861 | 1,808 | 22 | 25 | 110 | 276 |
| 20190905103112 | 6,840 | 201 | 18,889 | 2,514 | 1,921 | 27 | 37 | 152 | 513 |
| 20190905111947 | 771 | 21 | 2,523 | 483 | 215 | 0 | 1 | 5 | 48 |
| 20190905112522 | 5,358 | 170 | 14,337 | 1,481 | 1,217 | 30 | 23 | 235 | 255 |
| 20190905142119 | 2,962 | 480 | 14,055 | 992 | 1,306 | 34 | 301 | 31 | 336 |
| 20190905143505 | 1,580 | 267 | 6,744 | 259 | 574 | 4 | 94 | 61 | 150 |
| 20190906150731 | 6,986 | 1,509 | 29,690 | 1,948 | 2,813 | 201 | 625 | 135 | 950 |

(Counts are from the raw file, before the 8 px minimum-box filter; "video id" is the timestamp in the file name,
assumed to identify one video: that assumption is consistent with 8 videos in the paper but not otherwise verified.)

## Split feasibility (computed from annotation counts only, minimum box side 8 px)

`group_split` finds a valid class-covering 60/10/30 assignment (seed 42): train = 20190905091750, 20190905103112,
20190906150731; val = 20190829091111, 20190905143505; test = 20190905111947, 20190905112522, 20190905142119.
Crops: train 78,688 / val 14,393 / test 38,363 (59.9 / 10.9 / 29.2 percent).

**Weaknesses this exposes:** validation has only **5 motorbike** and 61 bus crops, so validation F1 for those classes,
and therefore early stopping on macro-F1, will be very noisy. Motorbike is also thin in test (64). Consider reporting
per-class recall with counts and treating motorbike/bicycle results as indicative only.

## Engineering note

About 132k crops at 96x96x3 uint8 is roughly 3.6 GB of arrays. This fits on a normal workstation but not on a small
CI runner; use a smaller `dataset.crop.size` or memory-mapped loading there.

## Still NOT VALIDATED

Image files vs annotation sizes, crop quality, any training/benchmark result, the video-identity assumption above.
