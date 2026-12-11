"""
Central configuration for the ML-BACEN project.

WHY a single config module?
---------------------------
Every "magic number" (series code, date range, DB path) lives here, once.
The ingestion, feature, model and report code all import from here. That is
what makes the pipeline *reproducible*: there is exactly one definition of
"what data this project uses", and changing it changes the whole pipeline
consistently.

All series codes below were VERIFIED live against the BACEN SGS API, and the
labels came from the official open-data (CKAN) catalog — not from memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
# Project root = two levels up from this file (src/mlbacen/config.py -> root)
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DB_PATH = ROOT / "data" / "bacen.duckdb"

# ── Date range for ingestion ─────────────────────────────────────────────
# Default-rate series (21082 family) start in Mar/2011. We ask from 2011 so
# every series has a common, fully-populated window.
START_DATE = "2011-03-01"   # ISO; converted to dd/mm/yyyy for the SGS API


@dataclass(frozen=True)
class Series:
    """One SGS time series we ingest."""
    code: int        # BACEN SGS numeric code
    key: str         # short machine-friendly name (becomes a column / id)
    label: str       # human-readable label (for reports / charts)
    kind: str        # 'target' (what we predict) or 'macro' (a driver/feature)


# ── TARGETS: default rate (%) by credit modality ─────────────────────────
# A deliberately varied panel: aggregates + volatile PF + stable PF + PJ.
# "Inadimplência" here = share of the portfolio overdue > 90 days, monthly %.
TARGETS: list[Series] = [
    Series(21082, "total",        "Crédito - Total",                       "target"),
    Series(21112, "pf_total",     "PF - Total",                            "target"),
    Series(21086, "pj_total",     "PJ - Total",                            "target"),
    Series(21113, "pf_cheque_esp","PF - Cheque especial",                  "target"),
    Series(21114, "pf_pessoal_nc","PF - Crédito pessoal não consignado",   "target"),
    Series(21118, "pf_consig_inss","PF - Consignado INSS",                 "target"),
    Series(21121, "pf_veiculos",  "PF - Aquisição de veículos",            "target"),
    Series(21093, "pj_cap_giro",  "PJ - Capital de giro total",            "target"),
    Series(21095, "pj_cheque_esp","PJ - Cheque especial",                  "target"),
    Series(21106, "pj_cartao",    "PJ - Cartão de crédito total",          "target"),
]

# ── MACRO drivers (features) from SGS ────────────────────────────────────
# NOTE on frequency: Selic meta (432) is a DAILY series; we resample it to
# monthly in the feature step. IPCA (433, 13522) are already monthly.
MACRO_SGS: list[Series] = [
    Series(432,   "selic_meta",   "Selic meta (% a.a.)",                   "macro"),
    Series(433,   "ipca_mes",     "IPCA (% a.m.)",                         "macro"),
    Series(13522, "ipca_12m",     "IPCA acumulado 12m (%)",                "macro"),
]

# ── MACRO driver from IBGE (second data source) ──────────────────────────
# Unemployment (taxa de desocupação, PNAD Contínua), IBGE SIDRA table 6381,
# variable 4099. Monthly (rolling-quarter). Pulled from IBGE to satisfy the
# "two independent public sources" requirement. SGS series 24369 mirrors it
# and is used only as a cross-check.
IBGE_UNEMPLOYMENT = {
    "table": 6381,
    "variable": 4099,
    "key": "desemprego",
    "label": "Taxa de desocupação PNADC (%)",
}

ALL_SGS: list[Series] = TARGETS + MACRO_SGS


def sgs_key(code: int) -> str:
    """Look up the machine key for an SGS code."""
    for s in ALL_SGS:
        if s.code == code:
            return s.key
    raise KeyError(code)
