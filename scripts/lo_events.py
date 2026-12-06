"""Load IBEX-Lo raw direct-event files (lode-n) into a numpy structured array.

File columns (Raw Data Release 1 README):
  MET(s,GPS) RA Dec ch ty count selnbits phase locX locY locZ (RE, J2000)
ch: hex, high digit species (2=H, 4=O), low digit ESA step 1-8
ty: hex, high digit sensor (4=Lo DE), low digit TOF-validity flag 0-F
    0 = golden triple (all TOFs valid), 6/D = good doubles, E/F = useless
No raw TOF values are included in the public files.
"""
import glob
import numpy as np

DTYPE = [("met", "f8"), ("ra", "f4"), ("dec", "f4"), ("species", "u1"), ("esa", "u1"),
         ("tof_flag", "u1"), ("phase", "f4"), ("x", "f4"), ("y", "f4"), ("z", "f4"),
         ("orbit", "U6")]
GOLDEN = {0x0}
GOOD = {0x0, 0x6, 0xD}           # README "$" (most likely) classes
SPECIES = {2: "H", 4: "O"}


def read_lode(path):
    orbit = path.rsplit("/", 1)[-1].split(".")[0]
    out = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            c = line.split()
            ch, ty = int(c[3], 16), int(c[4], 16)
            out.append((float(c[0]), float(c[1]), float(c[2]), ch >> 4, ch & 0xF,
                        ty & 0xF, float(c[7]), float(c[8]), float(c[9]), float(c[10]), orbit))
    return np.array(out, dtype=DTYPE)


def read_many(pattern):
    """e.g. read_many('data/raw/Raw_Data_Release_1/2009A/*/*.lode-2.txt')"""
    parts = [read_lode(p) for p in sorted(glob.glob(pattern))]
    return np.concatenate(parts) if parts else np.empty(0, dtype=DTYPE)
