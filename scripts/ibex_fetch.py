#!/usr/bin/env python3
"""
ibex_fetch.py - pull IBEX public data from NASA SPDF (no account needed).

Commands
--------
  # 1. Raw data release (yrs 1-11, one 32 GB zip). List its contents WITHOUT
  #    downloading it (uses HTTP range requests; needs `pip install remotezip`):
  python3 ibex_fetch.py raw-list > raw_contents.txt

  # 2. Extract only the members you want (glob patterns, matched on full path):
  python3 ibex_fetch.py raw-get --include '*lode*' '*lohb*' --orbits 11-60 --dest data/raw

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
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request

BASE = "https://spdf.gsfc.nasa.gov/pub/data/ibex/"
RAW_ZIP = BASE + "raw_data_releases/ibex_raw-data-release_20220519-yr01-11_v01.zip"


# ---------------------------------------------------------------- raw zip
def _remote():
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("needs: python3 -m pip install remotezip   (or use `raw-full` to get the whole zip)")
    return RemoteZip(RAW_ZIP)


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
        members = [i for i in z.infolist()
                   if not i.is_dir()
                   and (not args.include or any(fnmatch.fnmatch(i.filename, p) for p in args.include))
                   and _orbit_ok(i.filename, lo, hi)]
        total = sum(i.file_size for i in members)
        print(f"{len(members)} files, {total/1e9:.2f} GB uncompressed", file=sys.stderr)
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
