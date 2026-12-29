"""Fetch the two public stacks and the authors' source table (about 375 MB, CC0).

May D. et al., eLife 2023, doi:10.7554/eLife.83444; data: doi:10.5281/zenodo.7650454
"""
import time
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/7650454/files/{}/content"
FILES = {"Fig4B_K10rtta_doxy.tif": 91_226_546, "Fig1H_Cdkn1b_wt_day1.tif": 282_803_249,
         "Figure_2.xlsx": 21_100}
DATA = Path(__file__).resolve().parents[1] / "data"


def fetch(name, size, tries=20):
    """Download with resume: Zenodo throttles and drops long transfers."""
    out, part = DATA / name, DATA / (name + ".part")
    if out.exists() and out.stat().st_size == size:
        return print("have", name)
    for _ in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            req = urllib.request.Request(URL.format(name), headers={"Range": f"bytes={have}-"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r, \
                        open(part, "ab" if r.status == 206 else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            except OSError as err:
                print("  retrying:", err)
                time.sleep(10)
        if part.exists() and part.stat().st_size == size:
            part.rename(out)
            return print("ok  ", name)
    raise SystemExit(f"Could not download {name}.")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for item in FILES.items():
        fetch(*item)
