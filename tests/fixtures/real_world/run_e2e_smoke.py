import csv
import logging
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.main import RAGSession
from src.agents.portfolio_extraction import ingest_portfolio_csv

logger = logging.getLogger(__name__)
SECTORS = {"HDFCBANK": "Banking", "ICICIBANK": "Banking", "INFY": "IT", "TCS": "IT", "RELIANCE": "Energy", "ITC": "FMCG"}


def main() -> int:
    source_path = PROJECT_ROOT / "tests/fixtures/real_world/csvs/zerodha_kite_holdings.csv"
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "holdings.csv"
            # Supply synthetic dates and sectors missing from the broker export.
            with source_path.open(encoding="utf-8-sig", newline="") as source, \
                    csv_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("asset_type", "identifier", "category_or_sector", "units", "buy_price_or_rate", "buy_date", "current_value"))
                writer.writerows(
                    ("Equity", row["Instrument"], SECTORS[row["Instrument"]], row["Qty."],
                     row["Avg. cost"].replace(",", ""), "2026-03-01", row["Cur. val"].replace(",", ""))
                    for row in csv.DictReader(source) if row["Instrument"] != "Total"
                )
            portfolio_id = ingest_portfolio_csv(csv_path)
            answer = RAGSession().ask(
                "How concentrated is my portfolio and does it match a short horizon?",
                portfolio_id=portfolio_id,
                user_profile={"horizon": "<2 yrs", "risk_comfort": "Conservative"},
            )
    except Exception:
        logger.exception("Portfolio end-to-end smoke test failed.")
        return 1

    disclaimer_present = "educational purposes only" in answer.casefold()
    print(f"portfolio_id: {portfolio_id}")
    print(f"Final answer:\n{answer}")
    print(f"Educational disclaimer present: {disclaimer_present}")
    if not disclaimer_present:
        logger.error("Final answer is missing the educational disclaimer.")
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
