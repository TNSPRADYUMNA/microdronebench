"""Download the versioned Kaggle EuroSAT RGB dataset without redistributing images."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

DATASET = "lmnhnht125/eurosat"
VERSION = 1
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber={VERSION}"
EXPECTED_SHA256 = "ae26c96220519003f8439b8a897d31397813a1f4b9847c8ae773743c171e5b17"
CLASSES = {"AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"}


def safe_extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as z:
        if sum(m.file_size for m in z.infolist()) > 2_000_000_000:
            raise ValueError("Archive exceeds the 2 GB extraction limit")
        for member in z.infolist():
            resolved = (target / member.filename).resolve()
            if not resolved.is_relative_to(target) or "\\" in member.filename:
                raise ValueError("Unsafe archive member")
        z.extractall(target)


def find_root(target):
    for directory in [target, *sorted(target.rglob("*"))]:
        if directory.is_dir() and CLASSES.issubset({p.name for p in directory.iterdir() if p.is_dir()}):
            return directory
    raise ValueError("Expected ten EuroSAT class folders not found")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data/eurosat")
    p.add_argument("--archive", help="Use a manually downloaded ZIP instead of a network download")
    args = p.parse_args()
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    archive = Path(args.archive) if args.archive else target / "download.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        request = urllib.request.Request(URL, headers={"User-Agent": "VisionBenchmark/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response, temporary.open("wb") as f:
                total = 0
                while block := response.read(1024*1024):
                    total += len(block)
                    if total > 300_000_000:
                        raise ValueError("Download exceeds expected RGB dataset size")
                    f.write(block)
            if not zipfile.is_zipfile(temporary):
                raise ValueError("Kaggle did not return a ZIP. Download version 1 manually and pass --archive.")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    if h.hexdigest() != EXPECTED_SHA256:
        raise ValueError("Archive checksum differs from verified Kaggle version 1; do not silently substitute data")
    safe_extract(archive, target)
    root = find_root(target)
    metadata = {"dataset": DATASET, "version": VERSION, "source": f"https://www.kaggle.com/datasets/{DATASET}",
                "archive_sha256": h.hexdigest(), "upstream": "https://github.com/phelber/EuroSAT",
                "license": "MIT; retain upstream attribution", "task": "10-class satellite land-cover classification",
                "scope": "Satellite imagery, not drone-captured footage or navigation ground truth", "images_root": root.as_posix()}
    (target / "source.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Dataset ready. Use --images \"{root}\"")


if __name__ == "__main__":
    main()
