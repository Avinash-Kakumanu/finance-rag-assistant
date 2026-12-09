"""Offline loader and structural smoke checks for synthetic real-world fixtures."""

import csv
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
KITE_HEADERS = [
    "Instrument",
    "Qty.",
    "Avg. cost",
    "LTP",
    "Cur. val",
    "P&L",
    "Net chg.",
    "Day chg.",
]
HOLDING_HEADERS = [
    "asset_type",
    "identifier",
    "category_or_sector",
    "units",
    "buy_price_or_rate",
    "buy_date",
    "current_value",
]


def _read_kite_csv(path: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != KITE_HEADERS:
            raise AssertionError(f"Unexpected Kite headers in {path.name}")
        rows = list(reader)
    summary_rows = [row for row in rows if row["Instrument"] == "Total"]
    holdings = [row for row in rows if row["Instrument"] != "Total"]
    if len(summary_rows) != 1:
        raise AssertionError(f"Expected one trailing Total row in {path.name}")
    if not holdings or not all(row["Net chg."].endswith("%") for row in holdings):
        raise AssertionError(f"Expected signed percentage fields in {path.name}")
    current_total = sum(
        float(row["Cur. val"].replace(",", "")) for row in holdings
    )
    summary_total = float(summary_rows[0]["Cur. val"].replace(",", ""))
    if current_total != summary_total:
        raise AssertionError(f"Holdings do not reconcile to the Total row in {path.name}")
    return holdings, summary_rows[0]


def _read_cams_csv(path: Path) -> tuple[list[dict[str, str]], list[list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    expected_preamble = [
        ["Statement Type", "Consolidated Valuation"],
        ["Investor Name", "Rohan Sharma"],
        ["PAN", "ABCDE1234F"],
        ["Valuation Date", "15-Nov-2026"],
    ]
    if rows[:4] != expected_preamble or rows[4] != []:
        raise AssertionError(f"Unexpected CAMS metadata preamble in {path.name}")
    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0] == "AMC Name"),
        None,
    )
    if header_index is None:
        raise AssertionError(f"No CAMS valuation header in {path.name}")
    header = rows[header_index]
    data_rows = rows[header_index + 1 :]
    records = [dict(zip(header, row)) for row in data_rows if row and row[0] != "TOTAL"]
    if len(records) != 5:
        raise AssertionError(f"Expected five CAMS fund rows in {path.name}")
    return records, data_rows


def _read_pdf(
    path: Path,
    markers: tuple[str, ...],
    expected_pages: int = 1,
) -> bytes:
    data = path.read_bytes()
    if not data.startswith(b"%PDF-1.") or not data.rstrip().endswith(b"%%EOF"):
        raise AssertionError(f"Invalid or incomplete PDF file: {path.name}")
    xref_match = re.search(rb"startxref\s+(\d+)\s+%%EOF", data)
    if xref_match is None:
        raise AssertionError(f"Missing PDF cross-reference table: {path.name}")
    xref_offset = int(xref_match.group(1))
    if data[xref_offset : xref_offset + 4] != b"xref":
        raise AssertionError(f"Invalid PDF cross-reference offset: {path.name}")
    xref_lines = data[xref_offset:].splitlines()
    try:
        _, object_count = xref_lines[1].split()
        object_count = int(object_count)
    except (IndexError, ValueError) as error:
        raise AssertionError(f"Malformed PDF cross-reference table: {path.name}") from error
    entries = xref_lines[3 : 2 + object_count]
    if len(entries) != object_count - 1:
        raise AssertionError(f"Incomplete PDF object index: {path.name}")
    for object_number, entry in enumerate(entries, start=1):
        object_offset = int(entry[:10])
        if not data[object_offset:].startswith(f"{object_number} 0 obj".encode("ascii")):
            raise AssertionError(f"Invalid PDF object offset in {path.name}")
    for marker in markers:
        if marker.encode("ascii") not in data:
            raise AssertionError(f"Missing PDF text marker {marker!r} in {path.name}")
    page_count = len(re.findall(rb"/Type /Page(?:\s|/)", data))
    if page_count != expected_pages:
        raise AssertionError(
            f"Expected {expected_pages} PDF pages in {path.name}, found {page_count}"
        )
    return data


def load_fixtures() -> dict[str, Any]:
    """Load fixture tables and manifest after validating their on-disk structure."""
    kite_rows, kite_summary = _read_kite_csv(
        ROOT / "csvs" / "zerodha_kite_holdings.csv"
    )
    cams_rows, _ = _read_cams_csv(ROOT / "csvs" / "cams_mf_valuation.csv")

    with (ROOT / "csvs" / "fixed_income_and_sgb.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        fixed_rows = list(csv.DictReader(stream))
    fd_rows = [row for row in fixed_rows if row["Asset Type"] == "FD"]
    if len(fd_rows) != 2 or any(float(row["Interest Rate (%)"]) >= 25 for row in fd_rows):
        raise AssertionError("Expected two low-rate FD rows for the principal guard.")
    if [int(row["Principal or Units"]) for row in fd_rows] != [250000, 150000]:
        raise AssertionError("Unexpected FD principal amounts.")

    bundle = ROOT / "multi_doc_bundle"
    bundle_equities, _ = _read_kite_csv(bundle / "bundle_equity_zerodha.csv")
    with (bundle / "bundle_debt_fd.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        debt_reader = csv.DictReader(stream)
        if debt_reader.fieldnames != HOLDING_HEADERS:
            raise AssertionError("Bundle debt CSV must use the seven HoldingItem fields.")
        bundle_debt = list(debt_reader)
    manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    if set(manifest["expected_asset_types"]) != {
        "Equity",
        "Mutual Fund",
        "FD",
        "Govt Security",
    }:
        raise AssertionError("Unexpected bundle asset-type list in manifest.")
    if len(manifest["expected_triggered_pain_points"]) != 4:
        raise AssertionError("Manifest must document all four expected pain points.")
    if (
        len(bundle_equities) + 2 + len(bundle_debt)
        != manifest["expected_combined_holdings_count"]
    ):
        raise AssertionError("Bundle holding count does not match its manifest.")
    if len(bundle_equities) != 6 or len(bundle_debt) != 3:
        raise AssertionError("Unexpected bundle equity or debt row count.")
    if {row["asset_type"] for row in bundle_debt} != {"FD", "Govt Security"}:
        raise AssertionError("Bundle must contain FD and Govt Security asset types.")

    nsdl_pdf = _read_pdf(
        ROOT / "pdfs" / "nsdl_cas_sample.pdf",
        ("CONSOLIDATED ACCOUNT STATEMENT", "DEMAT EQUITY HOLDINGS", "MUTUAL FUND"),
    )
    zerodha_pdf = _read_pdf(
        ROOT / "pdfs" / "zerodha_console_holdings.pdf",
        ("ZERODHA KITE HOLDINGS", "1,45,230.50", "Page 1 of 2", "Page 2 of 2"),
        expected_pages=2,
    )
    bundle_pdf = _read_pdf(
        bundle / "bundle_mf_cams.pdf",
        (
            "BUNDLE CAMS VALUATION",
            "PPFAS-FLEXI-001",
            "HDFC-FLEXI-002",
            "01-JUL-2026",
            "15-AUG-2026",
        ),
    )
    bundle_pdf_lines = [
        line.decode("ascii")
        for line in re.findall(rb"\(([^()]*)\)\s+Tj", bundle_pdf)
    ]
    recent_fund_rows = [
        line
        for line in bundle_pdf_lines
        if line.startswith(("01-JUL-2026", "15-AUG-2026"))
    ]
    if len(recent_fund_rows) != 2 or sum(
        "Flexi Cap" in line for line in bundle_pdf_lines
    ) < 2:
        raise AssertionError("Bundle PDF must contain two recent Flexi Cap holdings.")
    fund_current_values = [
        float(re.findall(r"\d[\d,]*\.\d{2}", line)[-1].replace(",", ""))
        for line in recent_fund_rows
    ]
    equity_values = {
        row["Instrument"]: float(row["Cur. val"].replace(",", ""))
        for row in bundle_equities
    }
    debt_value = sum(
        float(row["current_value"].replace(",", "")) for row in bundle_debt
    )
    portfolio_value = sum(equity_values.values()) + sum(fund_current_values) + debt_value
    if equity_values["HDFCBANK"] / portfolio_value <= 0.20:
        raise AssertionError("Bundle HDFCBANK holding must exceed 20% of portfolio.")
    banking_value = equity_values["HDFCBANK"] + equity_values["ICICIBANK"]
    if banking_value / portfolio_value <= 0.30:
        raise AssertionError("Bundle Banking holdings must exceed 30% of portfolio.")
    if (sum(equity_values.values()) + sum(fund_current_values)) / portfolio_value <= 0.40:
        raise AssertionError("Bundle derived Equity allocation must exceed 40%.")

    return {
        "kite_holdings": kite_rows,
        "kite_summary": kite_summary,
        "cams_funds": cams_rows,
        "fixed_income_rows": fixed_rows,
        "bundle_equities": bundle_equities,
        "bundle_debt": bundle_debt,
        "bundle_manifest": manifest,
        "pdf_bytes": {
            "nsdl_cas_sample": nsdl_pdf,
            "zerodha_console_holdings": zerodha_pdf,
            "bundle_mf_cams": bundle_pdf,
        },
    }


def main() -> None:
    fixtures = load_fixtures()
    print(
        "Fixture smoke check passed: "
        f"{len(fixtures['kite_holdings'])} Kite holdings, "
        f"{len(fixtures['cams_funds'])} CAMS funds, "
        f"{len(fixtures['fixed_income_rows'])} fixed-income rows, "
        f"{fixtures['bundle_manifest']['expected_combined_holdings_count']} bundle holdings, "
        f"{len(fixtures['pdf_bytes'])} readable PDF files."
    )


if __name__ == "__main__":
    main()
