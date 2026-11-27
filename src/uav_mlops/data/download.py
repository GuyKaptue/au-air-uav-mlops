"""Safe acquisition helpers for AU-AIR files.

The official download URLs are NOT hard-coded: the dataset page does not state exact file names and the official API
repository could not be verified (see docs/research/dataset_audit.md). The user supplies a URL or places the files
manually (docs/operations/dataset_placement.md). This module never assumes that a download succeeded: every helper
validates what it produced.
"""

from __future__ import annotations

import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from uav_mlops.data.checksum import sha256_file
from uav_mlops.utils.logging import get_logger

log = get_logger("data.download")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
_CHUNK = 1024 * 256


class DownloadError(RuntimeError):
    """Raised when a download or extraction cannot be completed safely."""


def download_file(
    url: str,
    dest: str | Path,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
    max_attempts: int = 3,
) -> Path:
    """Download ``url`` to ``dest`` with resume (HTTP Range) and optional SHA-256 verification.

    A partial file ``<dest>.part`` is kept between attempts. The destination only appears after the full body was
    received and (if provided) its checksum matched; on mismatch the partial file is deleted.
    """
    if not url.lower().startswith(("http://", "https://")):
        raise DownloadError(f"Only http(s) URLs are supported, got: {url!r}")
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part = dest_path.with_name(dest_path.name + ".part")

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url)  # noqa: S310 - scheme validated above
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310
                status = getattr(resp, "status", 200)
                mode = "ab" if offset and status == 206 else "wb"
                if offset and status != 206:
                    log.warning("Server ignored Range request; restarting download from byte 0")
                with part.open(mode) as fh:
                    for block in iter(lambda r=resp: r.read(_CHUNK), b""):
                        fh.write(block)
            last_error = None
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            log.warning("Download attempt %d/%d failed: %s", attempt, max_attempts, exc)
    if last_error is not None:
        raise DownloadError(f"Download failed after {max_attempts} attempts: {last_error}") from last_error

    if expected_sha256 is not None:
        actual = sha256_file(part)
        if actual != expected_sha256.lower():
            part.unlink()
            raise DownloadError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
    part.replace(dest_path)
    return dest_path


def safe_extract_zip(
    archive: str | Path, out_dir: str | Path, members: Iterable[str] | None = None
) -> list[Path]:
    """Extract a ZIP archive, refusing members that would escape ``out_dir`` (zip-slip) and bad archives.

    ``members`` limits extraction to the named entries, which is how a documented subset is pulled out of a large
    archive without unpacking all of it. ``None`` extracts everything. Requesting an entry that is not in the archive
    raises rather than being skipped, so a typo cannot silently produce a smaller dataset than requested.
    """
    arc = Path(archive)
    if not zipfile.is_zipfile(arc):
        raise DownloadError(f"Not a valid ZIP archive: {arc}")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wanted = None if members is None else set(members)
    extracted: list[Path] = []
    with zipfile.ZipFile(arc) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise DownloadError(f"Corrupt member in archive {arc}: {bad}")
        if wanted is not None:
            present = {m.filename for m in zf.infolist()}
            missing = sorted(wanted - present)
            if missing:
                raise DownloadError(f"{len(missing)} requested member(s) absent from {arc}: {missing[:5]}")
        for member in zf.infolist():
            if wanted is not None and member.filename not in wanted:
                continue
            target = (out / member.filename).resolve()
            if out != target and out not in target.parents:
                raise DownloadError(f"Unsafe path in archive: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


@dataclass
class LayoutReport:
    """Result of checking that user-provided AU-AIR files are in place."""

    ok: bool
    annotations_file: str
    images_dir: str
    n_images: int = 0
    problems: list[str] = field(default_factory=list)
    expected_frames: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "annotations_file": self.annotations_file,
            "images_dir": self.images_dir,
            "n_images": self.n_images,
            "expected_frames": self.expected_frames,
            "problems": list(self.problems),
        }


def count_images(images_dir: str | Path) -> int:
    p = Path(images_dir)
    if not p.is_dir():
        return 0
    return sum(1 for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def verify_raw_layout(
    annotations_file: str | Path,
    images_dir: str | Path,
    expected_frames: int | None = None,
    tolerance_fraction: float = 0.0,
) -> LayoutReport:
    """Check that the annotation file and an image directory exist and that image counts are plausible.

    ``expected_frames`` is the documented frame count (32,823). A mismatch beyond ``tolerance_fraction`` is
    reported as a problem rather than ignored; the caller decides whether it is fatal.
    """
    ann = Path(annotations_file)
    img = Path(images_dir)
    problems: list[str] = []
    if not ann.is_file():
        problems.append(f"Annotation file not found: {ann}")
    elif ann.stat().st_size == 0:
        problems.append(f"Annotation file is empty: {ann}")
    if not img.is_dir():
        problems.append(f"Images directory not found: {img}")
    n_images = count_images(img)
    if img.is_dir() and n_images == 0:
        problems.append(f"No image files ({', '.join(IMAGE_EXTENSIONS)}) under {img}")
    if expected_frames is not None and n_images:
        allowed = int(expected_frames * tolerance_fraction)
        if abs(n_images - expected_frames) > allowed:
            problems.append(
                f"Image count {n_images} differs from the documented {expected_frames} "
                f"(tolerance {allowed}); the download may be incomplete or a different version."
            )
    return LayoutReport(
        ok=not problems,
        annotations_file=str(ann),
        images_dir=str(img),
        n_images=n_images,
        problems=problems,
        expected_frames=expected_frames,
    )
