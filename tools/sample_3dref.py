#!/usr/bin/env python3
"""Deterministic, label-independent sample from the official 3DRef tar.bz2 files.

Skip the first and last partial bzip blocks in each fixed byte window. Only
whole regular PLY members with valid archive headers and checksums are written.
This is an archive-order sample, not the official test split.
"""
import argparse
import bz2
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import tempfile
import zlib

BASE = "https://robotics.shanghaitech.edu.cn/static/datasets/3DRef/"
LENGTHS = {"seq2": 44579669753, "seq3": 27586031960}
WINDOW = 32 * (1 << 20)


def complete_members(buf, sequence):
    # Released tarballs contain ZIP archives per sensor. Each intact DEFLATE
    # member has an independent checksum even without a central directory.
    for m in re.finditer(rb"PK\x03\x04", buf):
        i = m.start()
        if i + 30 >= len(buf):
            continue
        _, _, flags, method, _, _, crc, compressed, size, name_len, extra = \
            struct.unpack_from("<I5H3I2H", buf, i)
        name = buf[i+30:i+30+name_len]
        parts = re.fullmatch(rb"(?:.*/)?(hesai|ouster|livox)/([0-9]+\.[0-9]+\.ply)", name)
        if not parts or method != 8 or flags & 1:
            continue
        start = i + 30 + name_len + extra
        decoder = zlib.decompressobj(-15)
        block = buf[start:start+(24 << 20)]
        content = decoder.decompress(block, 64 << 20)
        if not decoder.eof:
            continue
        used = len(block) - len(decoder.unused_data)
        if flags & 8:
            j = start + used
            if buf[j:j+4] == b"PK\x07\x08":
                j += 4
            if j + 12 > len(buf):
                continue
            crc, compressed, size = struct.unpack_from("<III", buf, j)
        if (compressed != used or len(content) != size or zlib.crc32(content) != crc or
                not content.startswith(b"ply\nformat ascii 1.0\n")):
            raise ValueError("ZIP member or checksum mismatch")
        yield parts[1].decode(), parts[2].decode(), content

    pattern = rb"raw/" + sequence.encode() + rb"/raycast/(hesai|ouster|livox)/([0-9]+\.[0-9]+\.ply)\x00"
    for m in re.finditer(pattern, buf):
        i = m.start()
        try:
            entry = tarfile.TarInfo.frombuf(buf[i:i+512], encoding="ascii", errors="strict")
        except (ValueError, tarfile.HeaderError, UnicodeDecodeError):
            continue
        if not entry.isfile() or entry.size <= 0 or i + 512 + entry.size > len(buf):
            continue
        content = buf[i+512:i+512+entry.size]
        if content.startswith(b"ply\nformat ascii 1.0\n"):
            yield m[1].decode(), m[2].decode(), content


def window(sequence, start, length, directory):
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp)
        chunk = path / "window.bz2"
        end = start + length - 1
        headers = path / "headers"
        subprocess.run(["curl", "-fsSL", "--retry", "4", "--connect-timeout", "25",
                        "--max-time", "300", "--max-filesize", str(length),
                        "-r", f"{start}-{end}", "-D", str(headers), "-o", str(chunk),
                        BASE + sequence + ".tar.bz2"], check=True)
        expected = f"bytes {start}-{end}/{LENGTHS[sequence]}"
        if chunk.stat().st_size != length or expected not in headers.read_text().lower():
            raise ValueError("Unverified server byte range")
        subprocess.run(["bzip2recover", chunk.name], cwd=path, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        blocks = sorted(path.glob("rec*window.bz2"))
        if not blocks:
            raise ValueError("No intact bzip blocks in requested range")
        raw = b"".join(bz2.decompress(p.read_bytes()) for p in blocks)
        return raw, hashlib.sha256(chunk.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sequence", required=True, choices=LENGTHS)
    p.add_argument("--root", required=True, type=Path)
    a = p.parse_args()
    out = a.root / a.sequence
    out.mkdir(exist_ok=True, parents=True)
    # Fixed 5%, 10%, ... 95% locations. No label-dependent selection.
    for k in range(1, 20):
        start = LENGTHS[a.sequence] * k // 20
        manifest = out / f"window_{k:02d}.json"
        if manifest.exists():
            continue
        raw, digest = window(a.sequence, start, WINDOW, out)
        files = {}
        for sensor, name, content in complete_members(raw, a.sequence):
            directory = out / "raycast" / sensor
            directory.mkdir(exist_ok=True, parents=True)
            path = directory / name
            if path.exists() and path.read_bytes() != content:
                raise ValueError("Conflicting member " + str(path))
            path.write_bytes(content)
            files[sensor + "/" + name] = hashlib.sha256(content).hexdigest()
        print(a.sequence, k, len(files), sorted(set(s.split("/")[0] for s in files)), flush=True)
        manifest.write_text(json.dumps(dict(start=start, bytes=WINDOW, sha256=digest,
                                            files=files), indent=2) + "\n")


if __name__ == "__main__":
    main()
