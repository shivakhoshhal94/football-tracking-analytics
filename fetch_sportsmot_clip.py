"""Extract one football sequence from the authors' uncompressed validation TAR."""

import argparse
import configparser
import io
import re
import tarfile
from pathlib import Path, PurePosixPath

import requests

SEQUENCE = "v_ITo3sCnpw_k_c010"
ARCHIVE = "https://huggingface.co/datasets/MCG-NJU/SportsMOT/resolve/main/dataset/val.tar"
ARCHIVE_ETAG = "a0c651e8787f827b2cb187c8401feb947b5c77a59aa454f272c3dff7ccf87263"


class ArchiveRange(io.RawIOBase):
    def __init__(self, http, start):
        self.http = http
        self.position = start
        self.limit = start + 350 * 1024**2
        self.buffer = b""
        self.downloaded = 0

    def read(self, size):
        while len(self.buffer) < size:
            end = min(self.position + 8 * 1024**2, self.limit) - 1
            if end < self.position:
                raise ValueError("Reached the download cap before finding the complete sequence")
            with self.http.get(ARCHIVE, headers={"Range": f"bytes={self.position}-{end}"},
                               stream=True, timeout=(15, 90)) as response:
                expected = f"bytes {self.position}-{end}/6592876544"
                if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                        or response.headers.get("ETag", "").strip('"') != ARCHIVE_ETAG):
                    raise ValueError(f"Unexpected archive or byte range: HTTP {response.status_code}, {response.headers.get('Content-Range')}")
                block = response.content
            if len(block) != end - self.position + 1:
                raise ValueError("Incomplete HTTP byte range")
            self.buffer += block
            self.position = end + 1
            self.downloaded += len(block)
        result, self.buffer = self.buffer[:size], self.buffer[size:]
        return result


def fetch(destination, start_mib, sequence=SEQUENCE):
    destination.mkdir(parents=True, exist_ok=False)
    needed = {"seqinfo.ini", "gt/gt.txt"}
    frames = set()
    with requests.Session() as http:
        stream = ArchiveRange(http, start_mib * 1024**2)
        probe = stream.read(1024**2)
        for offset in range(0, len(probe), 512):
            try:
                header = tarfile.TarInfo.frombuf(probe[offset:offset + 512], "utf-8", "strict")
            except (tarfile.HeaderError, UnicodeError):
                continue
            if header.isfile() and re.fullmatch(r"val/v_[\w-]+/img1/\d+\.jpg", header.name):
                stream.buffer = probe[offset:] + stream.buffer
                break
        else:
            raise ValueError("No image TAR header found at the start of the selected range")
        count = None
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for entry in archive:
                path = PurePosixPath(entry.name)
                if not entry.isfile() or path.parts[:2] != ("val", sequence):
                    continue
                relative = "/".join(path.parts[2:])
                frame = re.fullmatch(r"img1/(\d{6})\.jpg", relative)
                if relative not in needed and not frame:
                    continue
                output = destination / relative
                output.parent.mkdir(exist_ok=True)
                output.write_bytes(archive.extractfile(entry).read())
                if frame:
                    frames.add(int(frame[1]))
                else:
                    needed.remove(relative)
                    if relative == "seqinfo.ini":
                        info = configparser.ConfigParser()
                        info.read(output)
                        count = info["Sequence"].getint("seqLength")
                if not needed and count is not None and frames == set(range(1, count + 1)):
                    print(f"{sequence}: {count} frames, {stream.downloaded / 1024**2:.0f} MiB transferred")
                    return
    raise ValueError("Incomplete SportsMOT sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--start-mib", type=int, required=True)
    parser.add_argument("--sequence", default=SEQUENCE)
    args = parser.parse_args()
    fetch(args.destination, args.start_mib, args.sequence)
