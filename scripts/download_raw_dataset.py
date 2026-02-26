from __future__ import annotations

import argparse
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path
from typing import Optional


def _extract_confirm_token(html: str) -> Optional[str]:
    m = re.search(r"confirm=([0-9A-Za-z_\-]+)", html)
    if m:
        return m.group(1)
    m = re.search(r"name=\"confirm\" value=\"([^\"]+)\"", html)
    if m:
        return m.group(1)
    return None


def _filename_from_headers(headers: object) -> Optional[str]:
    cd = getattr(headers, "get", lambda *_: None)("Content-Disposition")
    if not cd:
        return None

    m = re.search(r"filename\*=UTF-8''([^;]+)", cd)
    if m:
        return urllib.parse.unquote(m.group(1).strip())

    m = re.search(r"filename=\"([^\"]+)\"", cd)
    if m:
        return m.group(1).strip()

    m = re.search(r"filename=([^;]+)", cd)
    if m:
        return m.group(1).strip().strip('"')

    return None


def _download_with_progress(opener: urllib.request.OpenerDirector, url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req) as resp:
        total_raw = resp.headers.get("Content-Length")
        total = int(total_raw) if total_raw and total_raw.isdigit() else None

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")

        downloaded = 0
        chunk_size = 1024 * 1024
        with tmp.open("wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)

                if total:
                    pct = downloaded / total * 100
                    print(f"Downloading: {pct:6.2f}% ({downloaded}/{total} bytes)")
                else:
                    print(f"Downloading: {downloaded} bytes")

        os.replace(tmp, dst)


def download_google_drive_file(file_id: str, out_dir: Path, *, filename: Optional[str] = None) -> Path:
    base_url = "https://drive.google.com/uc?export=download"
    url = f"{base_url}&id={urllib.parse.quote(file_id)}"

    cookie_jar = CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req) as resp:
        content_type = resp.headers.get("Content-Type", "")
        suggested_name = _filename_from_headers(resp.headers)
        body = resp.read()

    if suggested_name:
        final_name = suggested_name
    elif filename:
        final_name = filename
    else:
        final_name = f"{file_id}.bin"

    dst = out_dir / final_name

    looks_like_html = ("text/html" in content_type) or body[:256].lstrip().startswith(b"<")
    if looks_like_html:
        html = body.decode("utf-8", errors="replace")
        token = _extract_confirm_token(html)
        if not token:
            raise RuntimeError(
                "Google Drive did not return a direct file response, and no confirm token could be extracted. "
                "The file might be private or requires additional permissions."
            )

        url2 = f"{base_url}&id={urllib.parse.quote(file_id)}&confirm={urllib.parse.quote(token)}"
        _download_with_progress(opener, url2, dst)
        return dst

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("wb") as f:
        f.write(body)
    os.replace(tmp, dst)
    return dst


def _maybe_extract_zip(file_path: Path, out_dir: Path) -> None:
    if not zipfile.is_zipfile(file_path):
        return

    with zipfile.ZipFile(file_path, "r") as zf:
        zf.extractall(out_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file-id",
        type=str,
        default="1jAKiviWFx_U2c_Za4Ji25nK_jY9_Dwag",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "raw"),
    )
    parser.add_argument("--filename", type=str, default=None)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).expanduser().resolve()

    file_path = download_google_drive_file(args.file_id, out_dir, filename=args.filename)
    print(f"Saved to: {file_path}")

    if not args.no_extract:
        _maybe_extract_zip(file_path, out_dir)
        if zipfile.is_zipfile(file_path):
            print(f"Extracted into: {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
