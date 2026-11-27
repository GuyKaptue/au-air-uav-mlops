import hashlib
import http.server
import socket
import threading
import zipfile

import pytest

from uav_mlops.data.download import (
    DownloadError,
    count_images,
    download_file,
    safe_extract_zip,
    verify_raw_layout,
)

PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    seen_ranges: list = []

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        self.seen_ranges.append(rng)
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0])
            body = PAYLOAD[start:]
            self.send_response(206)
        else:
            body = PAYLOAD
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _RangeHandler.seen_ranges = []
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file.bin"
    httpd.shutdown()
    httpd.server_close()


def test_download_full_with_checksum(server, tmp_path):
    dest = download_file(server, tmp_path / "f.bin", expected_sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "f.bin.part").exists()


def test_download_resumes_partial_file(server, tmp_path):
    (tmp_path / "f.bin.part").write_bytes(PAYLOAD[:1000])
    dest = download_file(server, tmp_path / "f.bin")
    assert dest.read_bytes() == PAYLOAD
    assert "bytes=1000-" in _RangeHandler.seen_ranges


def test_download_checksum_mismatch_removes_partial(server, tmp_path):
    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        download_file(server, tmp_path / "f.bin", expected_sha256="0" * 64)
    assert not (tmp_path / "f.bin").exists()
    assert not (tmp_path / "f.bin.part").exists()


def test_download_rejects_non_http(tmp_path):
    with pytest.raises(DownloadError, match="http"):
        download_file("file:///etc/passwd", tmp_path / "x")


def test_download_connection_refused(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(DownloadError, match="failed after"):
        download_file(f"http://127.0.0.1:{port}/x", tmp_path / "x", max_attempts=2, timeout=2)


def test_safe_extract_zip_ok(tmp_path):
    arc = tmp_path / "a.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("dir/one.txt", "1")
        zf.writestr("two.txt", "2")
    files = safe_extract_zip(arc, tmp_path / "out")
    assert sorted(p.name for p in files) == ["one.txt", "two.txt"]


def test_safe_extract_zip_rejects_zip_slip(tmp_path):
    arc = tmp_path / "evil.zip"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(DownloadError, match="Unsafe path"):
        safe_extract_zip(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_zip_rejects_non_zip(tmp_path):
    f = tmp_path / "x.zip"
    f.write_text("not a zip")
    with pytest.raises(DownloadError, match="Not a valid ZIP"):
        safe_extract_zip(f, tmp_path / "out")


def test_verify_raw_layout_ok_and_problems(tmp_path):
    imgs = tmp_path / "images"
    imgs.mkdir()
    (imgs / "a.jpg").write_bytes(b"x")
    (imgs / "b.JPG").write_bytes(b"x")
    ann = tmp_path / "ann.json"
    ann.write_text("{}")
    ok = verify_raw_layout(ann, imgs, expected_frames=2)
    assert ok.ok and ok.n_images == 2

    wrong_count = verify_raw_layout(ann, imgs, expected_frames=10)
    assert not wrong_count.ok and "differs" in wrong_count.problems[0]
    tolerant = verify_raw_layout(ann, imgs, expected_frames=10, tolerance_fraction=0.9)
    assert tolerant.ok

    missing = verify_raw_layout(tmp_path / "nope.json", tmp_path / "nodir")
    assert not missing.ok and len(missing.problems) == 2
    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert "empty" in verify_raw_layout(empty, imgs).problems[0]


def test_count_images_ignores_other_files(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert count_images(tmp_path) == 1
    assert count_images(tmp_path / "missing") == 0
