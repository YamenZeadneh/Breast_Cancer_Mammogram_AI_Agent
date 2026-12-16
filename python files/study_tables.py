"""Read local CBIS-DDSM tables indexed by image ID."""
import csv


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "ID" not in fields or len(fields)!=len(set(fields)):
            raise ValueError(f"Invalid or duplicate headers in {path.name}")
        rows = {}
        for row in reader:
            key = row["ID"]
            if not key or key in rows or None in row or None in row.values():
                raise ValueError(f"Malformed row or duplicate ID in {path.name}, line {reader.line_num}")
            rows[key] = row
        return rows
