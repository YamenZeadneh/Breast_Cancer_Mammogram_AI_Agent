"""Download official TCIA CBIS-DDSM annotation CSVs (not DICOM images)."""
import csv
import io
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent / "local" / "CBIS_DDSM"
BASE = "https://www.cancerimagingarchive.net/wp-content/uploads/"
NAMES = (
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
)
REQUIRED = {"patient_id", "pathology", "image file path"}


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        url = BASE + name
        try:
            with urlopen(Request(url, headers={"User-Agent": "Python dataset downloader"}), timeout=60) as response:
                content = response.read()
            reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
            if not REQUIRED.issubset(reader.fieldnames or []) or next(reader, None) is None:
                raise ValueError("Unexpected CSV schema or empty file")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download {name}; use the official collection page "
                "https://www.cancerimagingarchive.net/collection/cbis-ddsm/"
            ) from exc
        (ROOT / name).write_bytes(content)
        print(f"Downloaded {name}")


if __name__ == "__main__":
    download()
