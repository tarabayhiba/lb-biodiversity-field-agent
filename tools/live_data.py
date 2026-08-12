"""Live regional occurrence data — Architecture component 4 (`tools/live_data.py`).

Wraps GBIF occurrence search and eBird's recent-observations endpoint behind a
single call signature so the orchestrating agent (Stage 2) can treat both APIs
as one tool and doesn't need to know which source answered.

Conventions reused from `scripts/fetch_species_counts.py`:
- No API key needed for GBIF.
- eBird needs a free key from https://ebird.org/api/keygen, set as the
  EBIRD_API_KEY environment variable — if it's missing, eBird is skipped
  (not an error) and the result notes the omission.
- `region` is an ISO-3166 country code string, e.g. "LB" for Lebanon. This is
  the one region format both APIs already speak natively: GBIF's
  occurrence/search takes a `country` param, and eBird's recent-observations
  endpoints take a `regionCode` that accepts the same country codes (eBird
  also supports subnational codes like "LB-BA" for Beirut governorate, so
  passing one of those works too, just untested here). Lat/lon + radius was
  the other option ARCHITECTURE.md's interface note allows, but a country
  code needs no extra geocoding step and is enough for a project scoped to
  "Lebanon's migratory corridor" as a whole.
- `species=None` means "general sighting density for the region" — GBIF is
  scoped to class Aves (taxonKey 212, same constant as fetch_species_counts.py)
  and eBird returns all recently reported species. A `species` value (a
  scientific name, e.g. "Ciconia nigra") filters both to that species.
- GBIF queries add `hasCoordinate=true`, since this tool is for sighting
  density/mapping, not raw record counts — so `counts["gbif"]` here will be
  lower than the un-filtered per-species totals in
  `data/raw/gbif_lebanon_species_counts.csv` (that script has no coordinate
  filter). This is a deliberate scope difference between the two tools, not
  a discrepancy to reconcile.

Usage:
    python tools/live_data.py [--region LB] [--species "Ciconia nigra"]
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from typing import Optional

import requests

GBIF_OCCURRENCE_SEARCH = "https://api.gbif.org/v1/occurrence/search"
AVES_TAXON_KEY = 212  # GBIF's backbone taxon key for class Aves — matches fetch_species_counts.py

EBIRD_RECENT_OBS = "https://api.ebird.org/v2/data/obs/{region}/recent"
EBIRD_RECENT_SPECIES_OBS = "https://api.ebird.org/v2/data/obs/{region}/recent/{species_code}"
EBIRD_TAXONOMY = "https://api.ebird.org/v2/ref/taxonomy/ebird"

GBIF_SAMPLE_LIMIT = 300  # GBIF's per-page cap on occurrence/search
EBIRD_BACK_DAYS = 30  # eBird's max lookback window for "recent" endpoints
EBIRD_MAX_RESULTS = 300

DEFAULT_REGION = "LB"


@dataclass
class OccurrenceRecord:
    """One sighting, normalized to a common shape regardless of source API."""

    source: str  # "gbif" or "ebird"
    scientific_name: Optional[str]
    common_name: Optional[str]
    count: int
    date: Optional[str]  # "YYYY-MM-DD"
    lat: Optional[float]
    lon: Optional[float]
    locality: Optional[str]


def get_occurrence_data(region: str = DEFAULT_REGION, species: Optional[str] = None) -> dict:
    """Current sighting density for `region` (ISO country code), optionally filtered to `species`.

    Returns a dict with a consistent shape whether the data came from GBIF,
    eBird, or both:
        {
            "region": str,
            "species": str | None,
            "sources_used": [str, ...],
            "warnings": [str, ...],
            "counts": {"gbif": int | None, "ebird": int | None, "total": int},
            "date_range": {"earliest": str | None, "latest": str | None},
            "records": [OccurrenceRecord-shaped dict, ...],
        }

    `counts["gbif"]` is GBIF's true total match count (not capped by the
    sample size below); `counts["ebird"]` is the number of eBird records
    returned (eBird's recent-observations endpoints don't expose a separate
    total). `records` is a bounded sample (GBIF_SAMPLE_LIMIT / eBird's
    back-window) for density/mapping purposes, not an exhaustive record set.
    """
    warnings: list[str] = []
    sources_used: list[str] = []

    gbif_records, gbif_total = _fetch_gbif(region, species)
    sources_used.append("gbif")

    ebird_records: list[OccurrenceRecord] = []
    api_key = os.environ.get("EBIRD_API_KEY")
    if not api_key:
        warnings.append(
            "EBIRD_API_KEY not set — skipping eBird, returning GBIF-only results. "
            "Get a free key at https://ebird.org/api/keygen and export EBIRD_API_KEY."
        )
    else:
        try:
            ebird_records = _fetch_ebird(region, species, api_key)
            sources_used.append("ebird")
        except requests.RequestException as exc:
            warnings.append(f"eBird request failed ({exc}) — returning GBIF-only results.")

    all_records = gbif_records + ebird_records
    dates = sorted(r.date for r in all_records if r.date)

    return {
        "region": region,
        "species": species,
        "sources_used": sources_used,
        "warnings": warnings,
        "counts": {
            "gbif": gbif_total,
            "ebird": len(ebird_records) if "ebird" in sources_used else None,
            "total": len(all_records),
        },
        "date_range": {
            "earliest": dates[0] if dates else None,
            "latest": dates[-1] if dates else None,
        },
        "records": [asdict(r) for r in all_records],
    }


def _fetch_gbif(region: str, species: Optional[str]) -> tuple[list[OccurrenceRecord], int]:
    """Query GBIF occurrence/search, scoped to Aves unless a species narrows it further."""
    params = {
        "country": region,
        "limit": GBIF_SAMPLE_LIMIT,
        "hasCoordinate": "true",
    }
    if species:
        params["scientificName"] = species
    else:
        params["taxonKey"] = AVES_TAXON_KEY

    resp = requests.get(GBIF_OCCURRENCE_SEARCH, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    records = [
        OccurrenceRecord(
            source="gbif",
            scientific_name=r.get("species") or r.get("scientificName"),
            common_name=r.get("vernacularName"),
            count=r.get("individualCount") or 1,
            date=r.get("eventDate", "")[:10] or None,
            lat=r.get("decimalLatitude"),
            lon=r.get("decimalLongitude"),
            locality=r.get("locality") or r.get("stateProvince"),
        )
        for r in data.get("results", [])
    ]
    return records, data.get("count", len(records))


def _fetch_ebird(region: str, species: Optional[str], api_key: str) -> list[OccurrenceRecord]:
    """Query eBird's recent-observations endpoint, region-wide or for one species."""
    headers = {"X-eBirdApiToken": api_key}

    if species:
        species_code = _ebird_species_code(species, headers)
        if species_code is None:
            return []  # scientific name not found in eBird's taxonomy — nothing to query
        url = EBIRD_RECENT_SPECIES_OBS.format(region=region, species_code=species_code)
        params = {"back": EBIRD_BACK_DAYS}
    else:
        url = EBIRD_RECENT_OBS.format(region=region)
        params = {"back": EBIRD_BACK_DAYS, "maxResults": EBIRD_MAX_RESULTS}

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()

    return [
        OccurrenceRecord(
            source="ebird",
            scientific_name=obs.get("sciName"),
            common_name=obs.get("comName"),
            count=obs.get("howMany") or 1,
            date=(obs.get("obsDt") or "")[:10] or None,
            lat=obs.get("lat"),
            lon=obs.get("lng"),
            locality=obs.get("locName"),
        )
        for obs in resp.json()
    ]


def _ebird_species_code(scientific_name: str, headers: dict) -> Optional[str]:
    """Resolve a scientific name to eBird's 6-letter species code via its taxonomy.

    eBird's recent-observations-by-species endpoint takes its own species
    code, not a scientific name, so this fetches the full taxonomy (same
    endpoint fetch_species_counts.py already uses) and looks up by sciName.
    """
    resp = requests.get(EBIRD_TAXONOMY, headers=headers, params={"fmt": "json"}, timeout=30)
    resp.raise_for_status()
    for entry in resp.json():
        if entry.get("sciName", "").lower() == scientific_name.lower():
            return entry.get("speciesCode")
    return None


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=DEFAULT_REGION, help="ISO country code, e.g. LB")
    parser.add_argument("--species", default=None, help='Scientific name, e.g. "Ciconia nigra"')
    args = parser.parse_args()

    result = get_occurrence_data(region=args.region, species=args.species)

    for w in result["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    print(f"region={result['region']} species={result['species']}")
    print(f"sources_used={result['sources_used']}")
    print(f"counts={result['counts']}")
    print(f"date_range={result['date_range']}")
    print(f"sample records ({len(result['records'])} total):")
    for rec in result["records"][:5]:
        print(" ", json.dumps(rec))
