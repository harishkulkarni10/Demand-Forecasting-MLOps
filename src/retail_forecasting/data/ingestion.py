from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

REQUIRED_FILES = {"calendar.csv", "sell_prices.csv", "sales_train_validation.csv"}
ZENODO_RECORD = "https://zenodo.org/records/10203108/files"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_m5(destination: Path, base_url: str = ZENODO_RECORD) -> Path:
    """Download public M5 files once and record local source checksums."""
    destination.mkdir(parents=True, exist_ok=True)
    if all((destination / name).exists() for name in REQUIRED_FILES):
        return destination
    for name in REQUIRED_FILES:
        target = destination / name
        with httpx.stream("GET", f"{base_url}/{name}?download=1", follow_redirects=True, timeout=180.0) as response:
            response.raise_for_status()
            with target.open("wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)
    (destination / "manifest.sha256").write_text(
        "\n".join(f"{sha256(destination / name)}  {name}" for name in sorted(REQUIRED_FILES)) + "\n",
        encoding="utf-8",
    )
    return destination
