#!/usr/bin/env python3
"""
ibex_fetch.py - pull IBEX public data from NASA SPDF (no account needed).

Commands
--------
  # 1. Raw data release (yrs 1-11, one 32 GB zip). List its contents WITHOUT
  #    downloading it (HTTP range requests, standard library only):
  python3 ibex_fetch.py raw-list > raw_contents.txt

  # 2. Extract only the members you want (glob patterns, matched on full path):
  #    Layout: Raw_Data_Release_1/<YYYY[A|B]>/<o0NNN[a|b]>/<o0NNN[a|b]>.<kind>
  #    kinds: lode-1..8, lohb-1..8, hide-*, hihb-*, attdba/attd2a, ibex_state_GSE, star-spin-nep
  python3 ibex_fetch.py raw-get --lo --years 2009A --dry-run
  python3 ibex_fetch.py raw-get --lo --years 2009A 2009B --dest data/raw

  # 3. Or just download the whole 32 GB zip (resumable, uses curl):
  python3 ibex_fetch.py raw-full --dest data/raw

  # 4. Mirror a processed release directory (e.g. release17 = Lo full cycle maps):
  python3 ibex_fetch.py mirror release17 --dest data
  python3 ibex_fetch.py mirror orbits --dest data

Data stays local; keep data/ out of git (see .gitignore).
"""
import argparse
import fnmatch
import html.parser
import io
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile

BASE = "https://spdf.gsfc.nasa.gov/pub/data/ibex/"
# Lo events + histograms + what's needed to put them on the sky / in context
LO_SET = ["*.lode-*", "*.lohb-*", "*.ibex_state_GSE.txt", "*.attdba", "*.attd2a",
          "*.star-spin-nep.txt", "*/README.pdf", "*/inertial_pointing"]
HI_SET = ["*.hide-*", "*.hihb-*", "*.ibex_state_GSE.txt", "*.attdba", "*.attd2a",
          "*.star-spin-nep.txt", "*/README.pdf", "*/inertial_pointing"]
RAW_ZIP = BASE + "raw_data_releases/ibex_raw-data-release_20220519-yr01-11_v01.zip"


# ---------------------------------------------------------------- raw zip
def _retry(fn, tries=8, wait=10):
    """Retry on network errors (timeouts, resets) with growing waits: 10, 20, 40 s ... capped at 5 min."""
    for k in range(tries):
        try:
            return fn()
        except OSError as e:          # URLError, TimeoutError, ConnectionResetError are all OSError
            if k == tries - 1:
                raise
            d = min(wait * 2 ** k, 300)
            print(f"  network error ({e}); retry {k+1}/{tries-1} in {d}s", file=sys.stderr, flush=True)
            time.sleep(d)


class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, so the stdlib zipfile
    module can read the zip index and individual members without downloading
    the whole archive."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        r = _retry(lambda: urllib.request.urlopen(req, timeout=60))
        with r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        def get():
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        data = _retry(get)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _remote():
    raw = io.BufferedReader(_HTTPRangeFile(RAW_ZIP), buffer_size=4 * 1024 * 1024)
    return zipfile.ZipFile(raw)


def _orbit_ok(name, lo, hi):
    """Keep a member if any 3-digit orbit-like token in its name is within [lo, hi].
    Members with no orbit token (docs, attitude tables, etc.) are kept."""
    if lo is None:
        return True
    toks = [int(t) for t in re.findall(r"(?<!\d)(\d{3,4})[ab]?(?!\d)", os.path.basename(name))]
    return not toks or any(lo <= t <= hi for t in toks)


def raw_list(args):
    with _remote() as z:
        for i in z.infolist():
            print(f"{i.file_size:>14d}  {i.filename}")


def raw_get(args):
    lo = hi = None
    if args.orbits:
        lo, hi = (int(x) for x in args.orbits.split("-"))
    with _remote() as z:
        include = list(args.include or [])
        if args.lo:
            include += LO_SET
        if getattr(args, "hi", False):
            include += HI_SET
        years = set(args.years or [])
        members = [i for i in z.infolist()
                   if not i.is_dir()
                   and (not include or any(fnmatch.fnmatch(i.filename, p) for p in include))
                   and (not years or len(i.filename.split("/")) < 4 or i.filename.split("/")[1] in years)
                   and _orbit_ok(i.filename, lo, hi)]
        total = sum(i.file_size for i in members)
        comp = sum(i.compress_size for i in members)
        print(f"{len(members)} files, {comp/1e9:.2f} GB to download, "
              f"{total/1e9:.2f} GB on disk", file=sys.stderr)
        if args.dry_run:
            for i in members:
                print(i.filename)
            return
        for n, i in enumerate(members, 1):
            out = os.path.join(args.dest, i.filename)
            if os.path.exists(out) and os.path.getsize(out) == i.file_size:
                continue
            print(f"[{n}/{len(members)}] {i.filename}", file=sys.stderr)
            z.extract(i, args.dest)


def raw_full(args):
    os.makedirs(args.dest, exist_ok=True)
    out = os.path.join(args.dest, os.path.basename(RAW_ZIP))
    subprocess.run(["curl", "-L", "-C", "-", "--retry", "10", "-o", out, RAW_ZIP], check=True)


# ---------------------------------------------------------------- mirror
class _Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href", "")
            if href and not href.startswith(("?", "/", "#", "http", "..")):
                self.links.append(href)


def _crawl(url, dest, depth=0):
    with urllib.request.urlopen(url, timeout=60) as r:
        p = _Links()
        p.feed(r.read().decode("utf-8", "replace"))
    for href in p.links:
        full = urllib.parse.urljoin(url, href)
        local = os.path.join(dest, urllib.parse.unquote(href))
        if href.endswith("/"):
            _crawl(full, local, depth + 1)
        else:
            os.makedirs(dest, exist_ok=True)
            if os.path.exists(local):
                continue
            print(full, file=sys.stderr)
            tmp = local + ".part"
            urllib.request.urlretrieve(full, tmp)
            os.replace(tmp, local)


def mirror(args):
    sub = args.path.strip("/") + "/"
    _crawl(BASE + sub, os.path.join(args.dest, sub))


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sp.add_parser("raw-list").set_defaults(fn=raw_list)

    g = sp.add_parser("raw-get")
    g.add_argument("--include", nargs="*", help="glob patterns on member path, e.g. '*lode*'")
    g.add_argument("--lo", action="store_true", help="IBEX-Lo files + state/attitude/star sensor")
    g.add_argument("--hi", action="store_true", help="IBEX-Hi files + state/attitude/star sensor")
    g.add_argument("--years", nargs="*", help="half-year folders, e.g. 2009A 2009B")
    g.add_argument("--orbits", help="orbit range, e.g. 11-60 (filename heuristic)")
    g.add_argument("--dest", default="data/raw")
    g.add_argument("--dry-run", action="store_true")
    g.set_defaults(fn=raw_get)

    f = sp.add_parser("raw-full")
    f.add_argument("--dest", default="data/raw")
    f.set_defaults(fn=raw_full)

    m = sp.add_parser("mirror")
    m.add_argument("path", help="subdir under /pub/data/ibex/, e.g. release17, orbits")
    m.add_argument("--dest", default="data")
    m.set_defaults(fn=mirror)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
