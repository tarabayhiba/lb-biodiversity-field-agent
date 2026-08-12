"""Pull Lebanon bird occurrence counts from GBIF and the species list from eBird.

Used to finalize the classifier's species shortlist (Stage 0 of the build task
list in CLAUDE.md) — run this before picking which species to train on.

GBIF needs no API key. eBird needs a free key from https://ebird.org/api/keygen,
set as the EBIRD_API_KEY environment variable.

Usage:
    python scripts/fetch_species_counts.py [--gbif-only] [--ebird-only]
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import requests

GBIF_OCCURRENCE_SEARCH = "https://api.gbif.org/v1/occurrence/search"
AVES_TAXON_KEY = 212  # GBIF's backbone taxon key for class Aves
COUNTRY_CODE = "LB"

EBIRD_SPECIES_LIST = "https://api.ebird.org/v2/product/spplist/{region}"
EBIRD_TAXONOMY = "https://api.ebird.org/v2/ref/taxonomy/ebird"
EBIRD_REGION = "LB"

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch_gbif_counts() -> list[dict]:
    """Facet-count Aves occurrences in Lebanon by species, via GBIF's occurrence search."""
    params = {
        "country": COUNTRY_CODE,
        "taxonKey": AVES_TAXON_KEY,
        "facet": "speciesKey",
        "facetLimit": 1200,  # comfortably above Lebanon's expected bird species count
        "limit": 0,  # we only need the facet counts, not individual records
    }
    resp = requests.get(GBIF_OCCURRENCE_SEARCH, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    counts_facet = next(
        (f for f in data.get("facets", []) if f["field"] == "SPECIES_KEY"), None
    )
    if not counts_facet:
        return []

    rows = []
    for entry in counts_facet["counts"]:
        species_key = entry["name"]
        count = entry["count"]
        name = _gbif_species_name(species_key)
        rows.append({"source": "gbif", "species_key": species_key, "scientific_name": name, "record_count": count})
        time.sleep(0.1)  # be polite to the species-lookup endpoint
    rows.sort(key=lambda r: r["record_count"], reverse=True)
    return rows


def _gbif_species_name(species_key: str) -> str:
    try:
        resp = requests.get(f"https://api.gbif.org/v1/species/{species_key}", timeout=10)
        resp.raise_for_status()
        return resp.json().get("scientificName", "unknown")
    except requests.RequestException:
        return "unknown"


def fetch_ebird_species_list() -> list[dict]:
    """Species ever reported in Lebanon per eBird, resolved to common + scientific names."""
    api_key = os.environ.get("EBIRD_API_KEY")
    if not api_key:
        print("EBIRD_API_KEY not set — skipping eBird pull. Get a free key at "
              "https://ebird.org/api/keygen and export EBIRD_API_KEY.", file=sys.stderr)
        return []

    headers = {"X-eBirdApiToken": api_key}
    resp = requests.get(EBIRD_SPECIES_LIST.format(region=EBIRD_REGION), headers=headers, timeout=30)
    resp.raise_for_status()
    species_codes = resp.json()  # list of eBird species codes, e.g. ["ostric2", ...]

    taxonomy_resp = requests.get(EBIRD_TAXONOMY, headers=headers, params={"fmt": "json"}, timeout=30)
    taxonomy_resp.raise_for_status()
    taxonomy_by_code = {t["speciesCode"]: t for t in taxonomy_resp.json()}

    rows = []
    for code in species_codes:
        tax = taxonomy_by_code.get(code, {})
        rows.append({
            "source": "ebird",
            "species_code": code,
            "common_name": tax.get("comName", "unknown"),
            "scientific_name": tax.get("sciName", "unknown"),
        })
    return rows


def write_csv(rows: list[dict], filename: str) -> None:
    if not rows:
        print(f"No rows to write for {filename} — skipping.")
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gbif-only", action="store_true")
    parser.add_argument("--ebird-only", action="store_true")
    args = parser.parse_args()

    if not args.ebird_only:
        print("Fetching GBIF species counts for Lebanon (class Aves)...")
        gbif_rows = fetch_gbif_counts()
        write_csv(gbif_rows, "gbif_lebanon_species_counts.csv")
        if gbif_rows:
            print("Top 10 by record count:")
            for row in gbif_rows[:10]:
                print(f"  {row['record_count']:>6}  {row['scientific_name']}")

    if not args.gbif_only:
        print("\nFetching eBird species list for Lebanon...")
        ebird_rows = fetch_ebird_species_list()
        write_csv(ebird_rows, "ebird_lebanon_species_list.csv")


if __name__ == "__main__":
    main()
