"""Rebuild the name-level split from SSA's national archive."""
import csv
import hashlib
import io
import random
import string
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.ssa.gov/oact/babynames/names.zip"
SHA2024 = "0088c78eebc105500acef58872bc3c73a4c41d6eaa92cb2a163d959e8c2a3e84"


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
            raw = archive.read("yob2024.txt")
    if hashlib.sha256(raw).hexdigest() != SHA2024:
        raise ValueError("SSA revised the 2024 file. Review it before updating its hash.")
    names = sorted({row[0].strip().lower() for row in csv.reader(raw.decode("ascii").splitlines())})
    if any(not name or set(name) - set(string.ascii_lowercase) for name in names):
        raise ValueError("Unexpected name outside the a-z alphabet")
    random.Random(2024).shuffle(names)
    cut = round(len(names) * 0.10)
    Path("data").mkdir(exist_ok=True)
    for label, subset in [("train", names[cut:]), ("heldout", names[:cut])]:
        Path(f"data/{label}.txt").write_text("\n".join(subset) + "\n", encoding="ascii")
        print(label, len(subset))


if __name__ == "__main__":
    main()
