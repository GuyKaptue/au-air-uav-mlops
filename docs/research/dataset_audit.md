# AU-AIR Dataset Audit (Phase 0)

Status of this audit: **DOCUMENT-LEVEL ONLY.** No AU-AIR file (images or annotation JSON) was available in the
build environment, so nothing below has been checked against real data. Every item is tagged:

- **VERIFIED-DOC**: confirmed from a primary or near-primary document fetched during this session.
- **SECONDARY**: reported by a third-party page; treat as a hypothesis to be confirmed against the real JSON.
- **NOT VERIFIED**: could not be confirmed; the code must not rely on it silently.

The machine-readable audit of the real file is produced by `python -m uav_mlops.cli dataset audit` once the
data is in place (see `docs/operations/dataset_placement.md`). Until then every data-derived number is `NOT MEASURED`.

## 1. Identity and publication

| Item | Value | Status |
|---|---|---|
| Title | AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low Altitude Traffic Surveillance | VERIFIED-DOC (arXiv abs 2001.11737, OpenAlex DOI record) |
| Authors | Ilker Bozcan, Erdal Kayacan (Aarhus University) | VERIFIED-DOC |
| Venue | 2020 IEEE International Conference on Robotics and Automation (ICRA), pp. 8504-8510 | VERIFIED-DOC (OpenAlex record). The arXiv page itself lists no venue. |
| DOI | 10.1109/ICRA40945.2020.9196845 | VERIFIED-DOC |
| Dataset page | https://bozcani.github.io/auairdataset (states the dataset/API is "still under development") | VERIFIED-DOC |
| Official API repo | github.com/bozcani/auairdataset | **NOT VERIFIED**: clone requires credentials; page fetch failed in this session |

## 2. Content as documented

| Item | Value | Status |
|---|---|---|
| Labelled frames | 32,823 | VERIFIED-DOC (dataset page and paper HTML) |
| Object instances | 132,034 (paper/page) | VERIFIED-DOC. A third-party importer reports 132,031 boxes in the released file: **discrepancy, resolve with real data** |
| Classes | 8: person/human, car, bus, van, truck, bike/bicycle, motorbike, trailer | VERIFIED-DOC. The paper uses "person"/"Human" and "bike"/"Bicycle" inconsistently |
| Video | 8 clips, ~2 h, 1920x1080, 30 fps, Parrot Bebop 2; frames extracted at 5 per second | VERIFIED-DOC (paper HTML) |
| Location | One intersection in Aarhus, Denmark | VERIFIED-DOC |
| Altitude | 10-30 m (Section III) vs 5-30 m (Introduction): internal paper inconsistency | VERIFIED-DOC |
| Camera angle | 45-90 degrees | VERIFIED-DOC |
| Download sizes | frames ~2.2 GB, annotations ~3.9 MB | VERIFIED-DOC (dataset page); exact file names not stated |
| Labelling | Amazon Mechanical Turk, 3 workers per frame, merged at IoU > 0.75 | VERIFIED-DOC |
| Paper's own splits | Two conflicting descriptions: 30,000 train/val + 2,823 test (Section I) vs 60/10/30 % (Section IV) | VERIFIED-DOC. This project defines its own split. |

## 3. Telemetry (semantics documented; key names not)

Paper table (VERIFIED-DOC): `d` date (MMDDYYYY-HHMMSS), `t` timestamp (ms), `la` latitude, `lo` longitude,
`a` altitude (**millimetres**), roll/pitch/yaw `phi, theta, psi` (rad, IMU), `Vx, Vy, Vz` (m/s, body frame).
Sensor data was logged every 20 ms; frames are 200 ms apart.

The **JSON key names** for these fields are NOT VERIFIED. The parser therefore stores every non-structural
frame key verbatim as telemetry and reports which keys exist; it never assumes a telemetry key name.
Telemetry is **not** used as model input in this project (see `engineering_decisions.md`, D-10).

## 4. Annotation schema (SECONDARY, from one third-party importer PR)

Reported, not confirmed: top-level keys `info`, `licenses`, `categories`, `annotations`; per frame an image name
with a `YYYYMMDDHHMMSS` prefix identifying the source video; boxes as `{top, left, height, width, class}` in pixels,
top-left origin, `class` an index into `categories`; the frame width key possibly spelled `"image_width:"`
(with a trailing colon); the annotation download possibly a ZIP archive; 54 non-positive-size boxes.

Risks this creates and how the code responds:

| Risk | Response in code |
|---|---|
| Class index order differs between the file's `categories` and API docs | Map classes **by name** via `categories`, never by index; unknown names stop the run |
| Key spelling variants (`image_width:`) | Parser accepts a documented alias list and the audit records which alias was used |
| Annotation file may be a ZIP | Loader detects ZIP and reads the JSON member |
| Non-positive / non-finite boxes | Rejected with counted reasons, never silently dropped |
| Frame-to-video grouping not an explicit field | Group derived from a configurable filename regex; run fails if frames cannot be grouped |

## 5. License and attribution: UNRESOLVED

| Source | Statement | Status |
|---|---|---|
| Dataset page | "CC-BY" with credit to authors | VERIFIED-DOC |
| Project blueprint / earlier notes | "CC BY 4.0" | Not independently confirmed; version number not on the page |
| Third-party importer | `licenses` block inside the annotation JSON lists CC BY-NC-SA 2.0 and CC BY-NC 2.0 | SECONDARY |
| Paper | No license stated | VERIFIED-DOC |

Consequence: the license cannot be asserted as "CC BY 4.0" in this repository. The README states the conflict. Required
actions for anyone using the data: cite the ICRA 2020 paper, keep attribution, **inspect the `licenses` block of the
downloaded JSON**, and treat commercial use as unresolved. This repo is a non-commercial portfolio project and
redistributes no AU-AIR pixels.

## 6. Limitations and biases (from the documentation)

- One location, one UAV/camera, 8 videos: very low scene diversity; frames 200 ms apart are near-duplicates.
- Strong class imbalance (documented: car dominant; motorbike and bicycle rare).
- Boxes are small relative to a 1920x1080 frame at 10-30 m altitude; median box size is **NOT MEASURED**.
- Crowd-sourced labels merged heuristically: label noise is expected.
- Daylight/European traffic only; no night, snow or non-European vehicles.

## 7. Is classification of box crops supported by the annotations?

Yes in principle: every box has a class and a pixel rectangle, so object crops with class labels can be derived
without inventing anything. There is **no background annotation**, so no background class is created (Rule 3.1).
The original task is detection; the crop-classifier is a deliberate simplification (decision D-01).

## 8. Open items requiring the real files

1. True JSON key names, nesting and telemetry keys.
2. Actual frame/box counts and the 132,034 vs 132,031 discrepancy.
3. `categories` order and spellings.
4. License block contents.
5. Whether the 8 videos are identifiable from every frame name (grouping) and per-video class coverage, which decides
   whether a video-grouped split can contain every class in every split.
6. Box size distribution (decides crop resolution; current 96 px is provisional).
