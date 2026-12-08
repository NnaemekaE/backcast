"""The 30-company public universe.

Selection rules:
- US operating companies that filed 10-K, 10-Q and 8-K reports in each of 2023, 2024 and 2025
  (checked against the submissions JSON by `make data`).
- Spread across sectors that buy enterprise software at scale. Enterprise software vendors
  themselves are left out on purpose, so no seller of the same kind of product appears as an
  account.
- At least two sectors with four or more companies, so a downstream grader can draw eight
  companies from two sectors.

The CIK and ticker are inputs. Name, SIC code and SIC description come from the SEC at build
time. Pseudonymized labels are used on rendered pages; the real filer appears only through
sec.gov evidence links.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    sector_bucket: str


SECTOR_LABELS: dict[str, str] = {
    "semiconductors": "Semiconductors",
    "industrial_machinery": "Industrial machinery and manufacturing",
    "pharma_medtech": "Pharmaceuticals and medical technology",
    "consumer_staples": "Consumer packaged goods",
    "retail": "Retail",
    "telecom_media": "Telecom and media",
    "transport_logistics": "Transport and logistics",
    "insurance": "Property and casualty insurance",
}

UNIVERSE: tuple[Company, ...] = (
    Company(50863, "INTC", "semiconductors"),
    Company(723125, "MU", "semiconductors"),
    Company(97476, "TXN", "semiconductors"),
    Company(6281, "ADI", "semiconductors"),
    Company(2488, "AMD", "semiconductors"),
    Company(18230, "CAT", "industrial_machinery"),
    Company(315189, "DE", "industrial_machinery"),
    Company(773840, "HON", "industrial_machinery"),
    Company(66740, "MMM", "industrial_machinery"),
    Company(32604, "EMR", "industrial_machinery"),
    Company(78003, "PFE", "pharma_medtech"),
    Company(310158, "MRK", "pharma_medtech"),
    Company(200406, "JNJ", "pharma_medtech"),
    Company(1800, "ABT", "pharma_medtech"),
    Company(80424, "PG", "consumer_staples"),
    Company(21344, "KO", "consumer_staples"),
    Company(77476, "PEP", "consumer_staples"),
    Company(21665, "CL", "consumer_staples"),
    Company(27419, "TGT", "retail"),
    Company(354950, "HD", "retail"),
    Company(60667, "LOW", "retail"),
    Company(732712, "VZ", "telecom_media"),
    Company(732717, "T", "telecom_media"),
    Company(1166691, "CMCSA", "telecom_media"),
    Company(1090727, "UPS", "transport_logistics"),
    Company(1048911, "FDX", "transport_logistics"),
    Company(100885, "UNP", "transport_logistics"),
    Company(80661, "PGR", "insurance"),
    Company(86312, "TRV", "insurance"),
    Company(899051, "ALL", "insurance"),
)

UNIVERSE_COLUMNS = [
    "cik",
    "ticker",
    "name",
    "sic",
    "sic_description",
    "sector_bucket",
    "selection_reason",
]
