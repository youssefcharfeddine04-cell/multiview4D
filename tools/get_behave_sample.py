"""
Download ONE BEHAVE sequence (4 colour videos + timestamps) and the calibration files,
without downloading the whole dataset. Python standard library only: works on Windows,
macOS and Linux with any Python 3.8+.

    python tools/get_behave_sample.py --accept-licence                      (first sequence found)
    python tools/get_behave_sample.py --accept-licence --seq boxsmall       (first one whose name contains "boxsmall")
    python tools/get_behave_sample.py --list                                (only list the sequences of that day)

Writes:
    data/behave/calibs/...                         (calibs.zip, ~small)
    data/behave/video/<seq>.<k>.color.mp4          (k = 0..3)
    data/behave/video/<seq>.<k>.time.json

How: the colour videos of one recording day are in one tar file (date01_color.tar, 5.5 GB).
A tar file can be read as a stream, so this reads it from the start and stops as soon as the
4 videos of the chosen sequence have gone by: usually far less than 5.5 GB, at worst all of it.

BEHAVE licence (read it: https://virtualhumans.mpi-inf.mpg.de/behave/license.html): non-commercial
research only, do not share the data with others (each person downloads it), blur every face in
images you publish or show, cite the BEHAVE paper (Bhatnagar et al., CVPR 2022).
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://datasets.d2.mpi-inf.mpg.de/cvpr22behave/"


class Counted(io.RawIOBase):
    """A download stream that prints how much has been read."""
    def __init__(self, resp, label):
        self.resp, self.label, self.n, self.t0, self.last = resp, label, 0, time.time(), 0
        self.total = int(resp.headers.get("Content-Length") or 0)

    def readable(self):
        return True

    def readinto(self, b):
        data = self.resp.read(len(b))
        b[:len(data)] = data
        self.n += len(data)
        if self.n - self.last > 50 * 2**20 or not data:
            self.last = self.n
            total = f" / {self.total / 2**30:.1f} GB" if self.total else ""
            rate = self.n / max(time.time() - self.t0, 1e-6) / 2**20
            print(f"\r  {self.label}: {self.n / 2**30:.2f} GB{total} ({rate:.1f} MB/s)", end="", flush=True)
        return len(data)


def open_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "MultiView4D-sample-downloader"})
    return urllib.request.urlopen(req, timeout=60)


def get_calibs(out: Path) -> Path:
    dest = out / "calibs"
    if (dest / "intrinsics").exists():
        print(f"calibs already in {dest}")
        return dest
    print("downloading calibs.zip ...")
    with open_url(BASE + "calibs.zip") as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(out / "_calibs_tmp")
    found = next(p.parent for p in (out / "_calibs_tmp").rglob("intrinsics") if p.is_dir())
    found.rename(dest)
    print(f"  -> {dest}")
    return dest


def stream_tar(url, label, want):
    """Iterate over (member, file object) of a remote tar file while want(member) asks for more.
    want(name) -> True to extract, None to stop."""
    with open_url(url) as r:
        stream = io.BufferedReader(Counted(r, label), buffer_size=4 * 2**20)
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                w = want(Path(m.name).name)
                if w is None:
                    break
                if w:
                    yield m, tar.extractfile(m)
    print()


def already_downloaded(out: Path, seq_filter: str = "") -> str | None:
    """Name of a sequence whose 4 videos and timestamps are already in out/video, if any."""
    vids = sorted((Path(out) / "video").glob("*.0.color.mp4"))
    for v in vids:
        seq = v.name.split(".")[0]
        if seq_filter.lower() in seq.lower() and all(
                (Path(out) / "video" / f"{seq}.{k}.{ext}").exists() for k in range(4) for ext in ("color.mp4", "time.json")) \
                and (Path(out) / "calibs" / "intrinsics").exists():
            return seq
    return None


def fetch(date: str = "01", seq: str = "", out="data/behave", accept_licence: bool = False,
          list_only: bool = False) -> str | None:
    """Download calibs + one sequence (see the module docstring). Returns the sequence name."""
    a = argparse.Namespace(date=date, seq=seq, out=out, list=list_only, accept_licence=accept_licence)
    out = Path(a.out)
    have = already_downloaded(out, a.seq)
    if have and not a.list:
        print(f"already downloaded: {have}")
        return have
    (out / "video").mkdir(parents=True, exist_ok=True)

    # 1. timestamps of that day (small): list the sequences, keep the chosen one's 4 files
    pat = re.compile(r"^(Date\d\d_Sub\d\d_[^.]+)\.(\d)\.time\.json$")
    times, seqs = {}, []
    print(f"reading date{a.date}_time.tar ...")
    def want_time(name):
        m = pat.match(name)
        if m and m.group(1) not in seqs:
            seqs.append(m.group(1))
        return bool(m)
    for m, f in stream_tar(BASE + f"video/date{a.date}_time.tar", "time", want_time):
        times[Path(m.name).name] = f.read()
    if a.list:
        print("\n".join(seqs))
        return None
    if not a.accept_licence:
        sys.exit("Read the BEHAVE licence (https://virtualhumans.mpi-inf.mpg.de/behave/license.html), "
                 "then run again with --accept-licence")
    cands = [s for s in seqs if a.seq.lower() in s.lower()]
    if not cands:
        sys.exit(f"no sequence matches '{a.seq}'. Sequences of date{a.date}:\n" + "\n".join(seqs))
    for k in range(4):
        name = f"{cands[0]}.{k}.time.json"
        (out / "video" / name).write_bytes(times[name])

    get_calibs(out)

    # 2. stream the colour videos until the 4 videos of one candidate sequence are saved
    got: dict[str, set] = {}
    chosen = {"seq": None}
    def want_video(name):
        if chosen["seq"] and len(got.get(chosen["seq"], ())) == 4:
            return None                                            # done: stop reading
        m = re.match(r"^(Date\d\d_Sub\d\d_[^.]+)\.(\d)\.color\.mp4$", name)
        if not m or m.group(1) not in cands:
            return False
        if chosen["seq"] is None:
            chosen["seq"] = m.group(1)
        return m.group(1) == chosen["seq"]
    print(f"reading date{a.date}_color.tar until one sequence's 4 videos are found ...")
    for m, f in stream_tar(BASE + f"video/date{a.date}_color.tar", "colour", want_video):
        name = Path(m.name).name
        with open(out / "video" / name, "wb") as dst:
            while True:
                chunk = f.read(8 * 2**20)
                if not chunk:
                    break
                dst.write(chunk)
        got.setdefault(chosen["seq"], set()).add(name)
        print(f"\n  saved {name}")
    seq = chosen["seq"]
    if seq is None or len(got.get(seq, ())) < 4:
        sys.exit("could not find the 4 videos of a matching sequence")
    if seq != cands[0]:                                            # timestamps of the sequence actually found
        for k in range(4):
            name = f"{seq}.{k}.time.json"
            (out / "video" / name).write_bytes(times[name])
    print(f"\ndone: sequence {seq}")
    return seq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="01", help="recording day 01..07 (01 has the smallest colour file, 5.5 GB)")
    ap.add_argument("--seq", default="", help="part of the sequence name to pick (e.g. boxsmall); default: first found")
    ap.add_argument("--out", default="data/behave")
    ap.add_argument("--list", action="store_true", help="only list the sequences of that day (reads the small time file)")
    ap.add_argument("--accept-licence", action="store_true", help="you have read and accept the BEHAVE licence")
    a = ap.parse_args()
    seq = fetch(a.date, a.seq, a.out, a.accept_licence, a.list)
    if seq:
        print(f"next:\n  python -m cli.mv4d import-behave --videos {Path(a.out) / 'video'} "
              f"--calibs {Path(a.out) / 'calibs'} --seq {seq} --out captures/behave01")


if __name__ == "__main__":
    main()
