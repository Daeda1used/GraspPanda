"""Extract selected members of a remote zip archive with HTTP range requests.

Standard library only. Each extracted member is verified against the size and CRC-32 that the
central directory of the archive records for it. A member that is on disk with the recorded size
is skipped.

    python3 remotezip.py list <url>                       # name, size, compressed size, offset, CRC-32
    python3 remotezip.py extract <url> <outdir> <regex>   # members whose name matches <regex>
"""

import os
import re
import struct
import sys
import time
import urllib.request
import zlib

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}


def http_range(url, start, end, tries=8):
    for i in range(tries):
        try:
            headers = {**UA, "Range": f"bytes={start}-{end}"}
            r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
            if r.status != 206:
                raise OSError(f"status {r.status}, expected 206: {r.read(300)[:120]!r}")
            return r
        except Exception as exc:
            print(
                f"  range {start}-{end} failed ({exc}); retry {i + 1}", file=sys.stderr, flush=True
            )
            time.sleep(min(300, 15 * (i + 1)))
    raise OSError(f"giving up on range {start}-{end}")


def fetch(url, a, b):
    return http_range(url, a, b).read()


def central_directory(url):
    r = http_range(url, 0, 0)
    size = int(r.headers["Content-Range"].split("/")[1])
    r.read()
    tail = fetch(url, max(0, size - (1 << 20)), size - 1)
    e = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[e : e + 22])
    loc = tail.rfind(b"PK\x06\x07", 0, e)
    if loc >= 0 and (cd_off == 0xFFFFFFFF or n_total == 0xFFFF or cd_size == 0xFFFFFFFF):
        z = struct.unpack("<IIQI", tail[loc : loc + 20])[2]
        *_, n_total, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", fetch(url, z, z + 55))
    cd = fetch(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd):
        h = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p : p + 46])
        method, crc, csize, usize = h[4], h[7], h[8], h[9]
        nlen, xlen, comment_len, off = h[10], h[11], h[12], h[16]
        name = cd[p + 46 : p + 46 + nlen].decode("utf8", "replace")
        extra, q = cd[p + 46 + nlen : p + 46 + nlen + xlen], 0
        while q + 4 <= len(extra):
            tag, ln = struct.unpack("<HH", extra[q : q + 4])
            if tag == 1:  # ZIP64 extended information: values of the fields set to 0xFFFFFFFF
                v = list(struct.unpack("<" + "Q" * (ln // 8), extra[q + 4 : q + 4 + 8 * (ln // 8)]))
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = v[k]
                    k += 1
                if csize == 0xFFFFFFFF:
                    csize = v[k]
                    k += 1
                if off == 0xFFFFFFFF:
                    off = v[k]
                    k += 1
            q += 4 + ln
        out.append(
            {"name": name, "method": method, "crc": crc, "csize": csize, "usize": usize, "off": off}
        )
        p += 46 + nlen + xlen + comment_len
    out.sort(key=lambda m: m["off"])
    for i in range(len(out) - 1):  # where each member's bytes end: the next member's offset
        out[i]["next"] = out[i + 1]["off"]
    out[-1]["next"] = cd_off
    return out


class Stream:
    def __init__(self, r):
        self.r, self.pos = r, 0

    def read(self, n):
        b = bytearray()
        while len(b) < n:
            c = self.r.read(min(n - len(b), 1 << 22))
            if not c:
                raise OSError("short read")
            b += c
        self.pos += n
        return bytes(b)

    def skip(self, n):
        while n > 0:
            k = min(n, 1 << 22)
            self.read(k)
            n -= k


def have(outdir, m):
    p = os.path.join(outdir, m["name"])
    return os.path.exists(p) and os.path.getsize(p) == m["usize"]


def extract(url, outdir, pattern, max_gap=8 << 20, max_run=40 << 20):
    rx = re.compile(pattern)
    ms = central_directory(url)
    want = [m for m in ms if rx.search(m["name"]) and not m["name"].endswith("/")]
    todo = [m for m in want if not have(outdir, m)]
    gb = sum(m["csize"] for m in want) / 1e9
    print(
        f"{len(ms)} members, {len(want)} selected ({gb:.2f} GB), {len(todo)} to fetch", flush=True
    )
    # Neighboring members are fetched with one request (a run) when the gap between them is small.
    runs, cur = [], []
    for m in todo:
        if cur and (m["off"] - cur[-1]["next"] > max_gap or m["next"] - cur[0]["off"] > max_run):
            runs.append(cur)
            cur = []
        cur.append(m)
    if cur:
        runs.append(cur)
    for i, run in enumerate(runs):
        for attempt in range(7):
            run = [m for m in run if not have(outdir, m)]
            if not run:
                break
            try:
                start = run[0]["off"]
                s = Stream(http_range(url, start, run[-1]["next"] - 1))
                for m in run:
                    s.skip(m["off"] - (start + s.pos))
                    sig, *_, nlen, xlen = struct.unpack("<IHHHHHIIIHH", s.read(30))
                    if sig != 0x04034B50:
                        raise OSError("bad local header " + m["name"])
                    s.read(nlen + xlen)
                    data = s.read(m["csize"])
                    if m["method"] == 8:
                        data = zlib.decompress(data, -15)
                    elif m["method"] != 0:
                        raise OSError("unsupported method")
                    if zlib.crc32(data) & 0xFFFFFFFF != m["crc"] or len(data) != m["usize"]:
                        raise OSError("CRC/size mismatch " + m["name"])
                    p = os.path.join(outdir, m["name"])
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p + ".part", "wb") as f:
                        f.write(data)
                    os.replace(p + ".part", p)
                break
            except Exception as exc:
                print(
                    f"  run {i} failed ({exc}); attempt {attempt + 1}", file=sys.stderr, flush=True
                )
                if attempt == 6:
                    raise
                time.sleep(60 * (attempt + 1))
        if i % 50 == 0:
            print(f"  run {i + 1}/{len(runs)}", flush=True)
    print("EXTRACT-OK", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":  # name, size, compressed size, offset and CRC-32 of every member
        for m in central_directory(sys.argv[2]):
            print(f"{m['name']}\t{m['usize']}\t{m['csize']}\t{m['off']}\t{m['crc']:08x}")
    else:
        extract(sys.argv[2], sys.argv[3], sys.argv[4])
