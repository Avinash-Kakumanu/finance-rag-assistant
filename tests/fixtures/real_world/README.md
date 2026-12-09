# Synthetic real-world portfolio fixtures

These are fabricated examples for local extraction and portfolio-agent quality
checks. Names, PAN, folios, account references, and balances are synthetic; no
live investor statement or account data is included.

## Files

- `csvs/zerodha_kite_holdings.csv` resembles a Kite console holdings export. It
  has the exact broker headers, six NSE equity rows, no normalized `asset_type`,
  sector, or `buy_date`, signed percentage strings, Indian comma grouping, and a
  trailing `Total` row. Banking is intentionally more than 30% of the listed
  equity value.
- `csvs/cams_mf_valuation.csv` starts with four statement metadata rows and a
  blank line before the valuation table. It contains five Direct Growth funds:
  two Flexi Cap funds, one Mid Cap fund, one Liquid fund, and one Aggressive
  Hybrid fund, followed by an AMC subtotal. The two Flexi Cap rows exercise
  category-overlap diagnostics.
- `csvs/fixed_income_and_sgb.csv` resembles a bank/treasury export with two FDs,
  one Sovereign Gold Bond, and one Liquid ETF/cash-parking line. The FDs carry
  principal units of INR 250,000 and INR 150,000 and rates of 7.10% and 6.75%.
  Both rates are below 25, so the deterministic tools should treat units as
  invested principal rather than multiplying by the rate.
- `pdfs/nsdl_cas_sample.pdf` contains a CAS-style summary, demat equity table,
  and mutual-fund folio valuation table. Scheme names wrap over multiple lines;
  rows include ISINs, folios, DD-MMM-YYYY purchase dates, invested costs, and
  market values.
- `pdfs/zerodha_console_holdings.pdf` contains a two-page holdings statement
  with multi-column headings, Indian-number formatting (including
  `1,45,230.50`), and page-number footers.
- `multi_doc_bundle/` is one consolidated scenario: six Zerodha equities, two
  recent Flexi Cap funds in a CAMS-style PDF, two FDs, and one SGB. Its manifest
  records 11 expected holdings and the intended concentration, overlap,
  horizon/risk, and annualized-return edge checks.

## Expected diagnostic signals

The standalone fixtures expose missing metadata that requires extraction or
mapping rather than direct seven-column validation. The bundle is intentionally
stronger: HDFCBANK has more than 20% of full-portfolio value; the two Banking
equities together exceed 30%; two mutual funds share the Flexi Cap category;
and derived equity exposure exceeds 40% for the `<2 yrs` / `Conservative`
profile. The two bundle fund purchases are each less than 365 days old but more
than 30 days old, so their filtered slice can produce `cagr_pct: null` while
still producing a finite `xirr_pct`.

The fixture bundle uses the synthetic profile
`{"horizon": "<2 yrs", "risk_comfort": "Conservative"}`. This wording is kept
in the manifest as requested; adapters may map it to the agent's profile fields.

## Offline smoke check

From the project root, run:

```bash
python tests/fixtures/real_world/load_and_smoke_test.py
```

The script uses only the Python standard library. It checks CSV headers, row
counts, totals, dates/formatting markers, manifest consistency, and PDF
signatures/page markers without calling LlamaParse, an LLM, or a network
service. For actual end-to-end extraction, pass the broker CSV/PDF files through
the application extraction APIs with test doubles or configured extraction
credentials.
