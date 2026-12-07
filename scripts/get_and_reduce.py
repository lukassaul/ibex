#!/usr/bin/env python3
"""Download IBEX-Lo (default) or IBEX-Hi (--hi) raw data half-year by half-year and reduce each to data/reduced/<lo|hi>_<half>.npz.

  python3 scripts/get_and_reduce.py --sample          # 2011A 2013A 2015A 2017A 2019A
  python3 scripts/get_and_reduce.py 2011A 2011B        # specific half-years
  python3 scripts/get_and_reduce.py --all              # 2011A ... 2019B (2009-2010 assumed done)
  add --clean to delete each half-year's raw files after its .npz is written (saves ~5 GB each)
  add --yes to skip the confirmation prompt

Already-reduced half-years are skipped unless --redo. Downloads are resumable.
"""
import argparse, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RAW = os.path.join(REPO, "data", "raw")
ROOT = os.path.join(RAW, "Raw_Data_Release_1")
OUT = os.path.join(REPO, "data", "reduced")
ALL = [f"{y}{h}" for y in range(2011, 2020) for h in "AB"]
SAMPLE = ["2011A", "2013A", "2015A", "2017A", "2019A"]


def run(args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=REPO)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("halves", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--clean", action="store_true", help="delete raw files of a half-year after reducing it")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--hi", action="store_true", help="process IBEX-Hi instead of Lo (-> hi_<half>.npz)")
    a = ap.parse_args()
    halves = a.halves or (ALL if a.all else SAMPLE if a.sample else [])
    sensor = "hi" if a.hi else "lo"
    if not halves:
        ap.error("give half-years, --sample or --all")
    todo = [h for h in halves if a.redo or not os.path.exists(os.path.join(OUT, f"{sensor}_{h}.npz"))]
    print("to process:", " ".join(todo) or "(nothing)")
    if not todo:
        return
    if not a.yes:
        print("checking sizes (reads the remote zip index)...", flush=True)
        subprocess.run([sys.executable, "scripts/ibex_fetch.py", "raw-get", f"--{sensor}", "--years", *todo, "--dry-run"],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        if input("Proceed? [y/N] ").strip().lower() != "y":
            return
    failed = []
    for h in todo:
        print(f"\n=== {h} ===", flush=True)
        for attempt in range(3):
            try:
                run([sys.executable, "scripts/ibex_fetch.py", "raw-get", f"--{sensor}", "--years", h, "--dest", "data/raw"])
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    print(f"!! {h}: download failed 3 times, skipping; re-run later to resume", flush=True)
                    failed.append(h)
                    break
                print(f"!! {h}: download failed, restarting in 60 s (resumes where it stopped)", flush=True)
                time.sleep(60)
        if h in failed:
            continue
        run([sys.executable, f"scripts/reduce_{sensor}.py", h, "--root", ROOT, "--out", OUT])
        npz = os.path.join(OUT, f"{sensor}_{h}.npz")
        if a.clean and os.path.exists(npz) and os.path.getsize(npz) > 0:
            d = os.path.join(ROOT, h)
            if os.path.isdir(d) and os.path.abspath(d).startswith(os.path.abspath(ROOT) + os.sep):
                shutil.rmtree(d)
                print(f"removed raw {d}")
    print("\ndone. reduced files:", ", ".join(sorted(os.listdir(OUT))))
    if failed:
        print("failed (re-run to resume):", " ".join(failed))


if __name__ == "__main__":
    main()
