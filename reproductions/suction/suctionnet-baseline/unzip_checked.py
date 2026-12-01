"""Extract a zip archive into a folder and check every member against the archive.

    python unzip_checked.py <archive.zip> <folder>

A member counts as present when the file under <folder> has the size and CRC-32 that the
archive records (a folder member: when the folder exists). Members that are missing, short or
corrupt are extracted, then every member is checked again. Exits with status 1 if any member is
still missing, short or corrupt. A second run on a complete folder extracts nothing.
"""

import os
import sys
import zipfile
import zlib


def crc32(path):
    crc = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1 << 24)
            if not block:
                return crc
            crc = zlib.crc32(block, crc)


def bad_members(z, out):
    """Members of the archive that are not present under `out` as the archive records them."""
    bad = []
    for i in z.infolist():
        f = os.path.join(out, i.filename)
        if i.is_dir():
            if not os.path.isdir(f):
                bad.append(i)
        elif not os.path.isfile(f) or os.path.getsize(f) != i.file_size or crc32(f) != i.CRC:
            bad.append(i)
    return bad


def main():
    archive, out = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(archive)
    todo = bad_members(z, out)
    for i in todo:
        if i.filename.startswith("/") or ".." in i.filename.split("/"):
            sys.exit(f"{archive}: member {i.filename} would be written outside {out}")
        z.extract(i, out)
    left = bad_members(z, out) if todo else []
    files = sum(not i.is_dir() for i in z.infolist())
    print(
        f"{archive}: {len(z.infolist())} members ({files} files), extracted now: {len(todo)}, "
        f"missing, short or corrupt after the check: {len(left)}"
    )
    sys.exit(1 if left else 0)


if __name__ == "__main__":
    main()
