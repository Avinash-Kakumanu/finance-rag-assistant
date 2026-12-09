import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

import csv
import json
import re
from datetime import date
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from src import config
from src.agents import portfolio_extraction as extraction
from src.agents.portfolio_extraction import PortfolioExtractionError
from src.extraction import extract_llamaparse_json as v2


def _write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def _holding_row():
    return {
        "asset_type": "Equity",
        "identifier": "ABC",
        "category_or_sector": "Banking",
        "units": "10",
        "buy_price_or_rate": "100",
        "buy_date": "2024-01-15",
        "current_value": "1250",
    }


def test_perfect_seven_column_csv_validates_without_llm(tmp_path, monkeypatch):
    csv_path = tmp_path / "holdings.csv"
    _write_csv(csv_path, extraction.REQUIRED_COLUMNS, [_holding_row()])

    def fail_if_called(prompt):
        raise AssertionError("LLM should not be called for matching CSV headers.")

    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=fail_if_called),
    )

    portfolio_id = extraction.ingest_portfolio_csv(csv_path)
    holdings = extraction.get_holdings(portfolio_id)

    assert len(portfolio_id) == 36
    assert holdings == [
        {
            "asset_type": "Equity",
            "identifier": "ABC",
            "category_or_sector": "Banking",
            "units": 10.0,
            "buy_price_or_rate": 100.0,
            "buy_date": date(2024, 1, 15).isoformat(),
            "current_value": 1250.0,
        }
    ]


def test_different_headers_are_mapped_validated_and_stored(tmp_path, monkeypatch):
    csv_path = tmp_path / "holdings.csv"
    row = {
        "type": "Equity",
        "ticker": "ABC",
        "sector": "Banking",
        "quantity": "10",
        "purchase_price": "100",
        "purchase_date": "2024-01-15",
        "value_now": "1250",
    }
    _write_csv(csv_path, list(row), [row])
    mapped_row = _holding_row()
    calls = []

    def fake_invoke(prompt):
        calls.append(prompt)
        assert json.dumps([row], ensure_ascii=False) in prompt
        return SimpleNamespace(content=json.dumps([mapped_row]))

    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=fake_invoke),
    )

    portfolio_id = extraction.ingest_portfolio_csv(csv_path)

    assert len(calls) == 1
    assert extraction.get_holdings(portfolio_id)[0]["identifier"] == "ABC"


def test_invalid_llm_output_retries_once_then_raises(tmp_path, monkeypatch):
    csv_path = tmp_path / "holdings.csv"
    _write_csv(csv_path, ["ticker"], [{"ticker": "ABC"}])
    calls = []

    def fake_invoke(prompt):
        calls.append(prompt)
        return SimpleNamespace(content='[{"asset_type": "Equity"}]')

    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=fake_invoke),
    )

    with pytest.raises(PortfolioExtractionError, match="after two attempts"):
        extraction.ingest_portfolio_csv(csv_path)

    assert len(calls) == 2
    assert "error:" in calls[1]
    assert "asset_type, identifier, category_or_sector" in calls[1]


@pytest.mark.parametrize("content", ["", "asset_type,identifier\n"])
def test_empty_csv_raises(tmp_path, content):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text(content, encoding="utf-8")

    with pytest.raises(PortfolioExtractionError, match="is empty"):
        extraction.ingest_portfolio_csv(csv_path)


def test_pdf_is_mapped_validated_and_stored(monkeypatch):
    intermediate_json = json.dumps(
        {"pages": [{"page": 1, "text": "Investment account holdings"}]}
    )
    mapped_row = _holding_row()
    extraction_calls = []
    llm_calls = []

    def fake_extract(pdf_source):
        extraction_calls.append(pdf_source)
        return intermediate_json

    def fake_invoke(prompt):
        llm_calls.append(prompt)
        assert intermediate_json in prompt
        return SimpleNamespace(content=json.dumps([mapped_row]))

    monkeypatch.setattr(extraction, "_extract_pdf_intermediate_json", fake_extract)
    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=fake_invoke),
    )

    portfolio_id = extraction.extract_pdf_to_portfolio("statement.pdf")

    assert len(portfolio_id) == 36
    assert extraction_calls == ["statement.pdf"]
    assert len(llm_calls) == 1
    assert extraction.get_holdings(portfolio_id)[0]["identifier"] == "ABC"


def test_empty_pdf_extraction_raises_without_llm(monkeypatch):
    monkeypatch.setattr(
        extraction,
        "_extract_pdf_intermediate_json",
        lambda pdf_source: json.dumps({"pages": []}),
    )
    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(
            invoke=lambda prompt: (_ for _ in ()).throw(
                AssertionError("LLM should not be called for empty extraction.")
            )
        ),
    )

    with pytest.raises(PortfolioExtractionError, match="empty or contains no relevant"):
        extraction.extract_pdf_to_portfolio("empty.pdf")


def test_pdf_parser_failure_raises_clear_exception(monkeypatch):
    def fail_extract(pdf_source):
        raise RuntimeError("Parser unavailable.")

    monkeypatch.setattr(extraction, "_extract_pdf_intermediate_json", fail_extract)

    with pytest.raises(PortfolioExtractionError, match="Unable to extract.*Parser unavailable"):
        extraction.extract_pdf_to_portfolio("failed.pdf")


def test_invalid_pdf_mapping_retries_once_then_raises(monkeypatch):
    monkeypatch.setattr(
        extraction,
        "_extract_pdf_intermediate_json",
        lambda pdf_source: json.dumps(
            {"pages": [{"page": 1, "text": "Portfolio holdings"}]}
        ),
    )
    calls = []

    def invalid_invoke(prompt):
        calls.append(prompt)
        return SimpleNamespace(content='[{"asset_type": "Equity"}]')

    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=invalid_invoke),
    )

    with pytest.raises(PortfolioExtractionError, match="after two attempts"):
        extraction.extract_pdf_to_portfolio("invalid.pdf")

    assert len(calls) == 2
    assert "error:" in calls[1]


def test_v2_pdf_upload_and_poll_extracts_markdown(tmp_path, monkeypatch):
    pdf = tmp_path / "holdings.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-key")
    result = {key: None for key in v2.RESPONSE_FIELDS}
    result.update(
        job={"status": "COMPLETED"},
        markdown={"pages": [
            {"page_number": 1, "markdown": "Holdings", "success": True},
            {"page_number": 2, "markdown": " ", "success": True},
        ]},
        items={"pages": []},
        metadata={"pages": []},
        job_metadata={},
    )
    responses = iter([
        {"id": "job-1"},
        {"job": {"status": "PENDING"}},
        result,
    ])
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return BytesIO(json.dumps(next(responses)).encode())

    monkeypatch.setattr(v2, "urlopen", fake_urlopen)
    monkeypatch.setattr(v2.time, "sleep", lambda _: None)

    assert json.loads(extraction._extract_pdf_intermediate_json(pdf)) == {
        "pages": [{"page": 1, "text": "Holdings"}]
    }
    assert requests[0].full_url.endswith("/api/v2/parse/upload")
    assert requests[0].get_method() == "POST"
    assert b"%PDF-1.4 test" in requests[0].data
    assert requests[1].full_url.endswith("/api/v2/parse/job-1?expand=markdown,items,metadata,usage,job_metadata")


def test_v2_pdf_errors_are_reported(tmp_path, monkeypatch):
    pdf = tmp_path / "holdings.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.delenv("LLAMA_CLOUD_API_KEY", raising=False)
    with pytest.raises(PortfolioExtractionError, match="LLAMA_CLOUD_API_KEY"):
        extraction._extract_pdf_intermediate_json(pdf)

    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-key")

    def fail_request(request, timeout):
        raise HTTPError(request.full_url, 403, "Forbidden", {}, BytesIO(b"API denied"))

    monkeypatch.setattr(v2, "urlopen", fail_request)
    with pytest.raises(PortfolioExtractionError, match="HTTP 403.*API denied"):
        extraction._extract_pdf_intermediate_json(pdf)

    responses = iter([
        {"id": "job-1"},
        {"job": {"status": "FAILED", "error_message": "Parsing failed"}},
    ])
    monkeypatch.setattr(
        v2, "urlopen",
        lambda request, timeout: BytesIO(json.dumps(next(responses)).encode()),
    )
    with pytest.raises(PortfolioExtractionError, match="FAILED: Parsing failed"):
        extraction._extract_pdf_intermediate_json(pdf)

    monkeypatch.setattr(
        extraction,
        "extract_pdf",
        lambda *args, **kwargs: {"markdown": {"pages": [
            {"page_number": 1, "markdown": " ", "success": True}
        ]}},
    )
    with pytest.raises(PortfolioExtractionError, match="no extractable relevant text"):
        extraction._extract_pdf_intermediate_json(pdf)

    monkeypatch.setattr(
        extraction,
        "extract_pdf",
        lambda *args, **kwargs: {"markdown": {"pages": [
            {"page_number": 2, "markdown": "", "success": False}
        ]}},
    )
    with pytest.raises(PortfolioExtractionError, match="failed to extract page 2"):
        extraction._extract_pdf_intermediate_json(pdf)


def test_canonical_csv_blank_fields_use_defaults(tmp_path):
    csv_path = tmp_path / "holdings.csv"
    row = _holding_row()
    row.update(buy_date="  ", category_or_sector="")
    _write_csv(csv_path, extraction.REQUIRED_COLUMNS, [row])
    holding = extraction.get_holdings(extraction.ingest_portfolio_csv(csv_path))[0]
    assert holding["buy_date"] is None
    assert holding["category_or_sector"] == "Unclassified"


def test_broker_csv_without_date_or_category_uses_defaults(tmp_path, monkeypatch):
    csv_path = tmp_path / "broker.csv"
    row = {"Instrument": "ABC", "Qty.": "10", "Avg. cost": "100", "Cur. val": "1250"}
    _write_csv(csv_path, list(row), [row])
    mapped_row = _holding_row()
    mapped_row["buy_date"] = "  "
    mapped_row["category_or_sector"] = None
    monkeypatch.setattr(
        extraction,
        "llm",
        SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=json.dumps([mapped_row]))),
    )
    holdings = extraction.get_holdings(extraction.ingest_portfolio_csv(csv_path))
    assert holdings[0]["buy_date"] is None
    assert holdings[0]["category_or_sector"] == "Unclassified"


def test_draft_review_and_save_round_trip(tmp_path, monkeypatch):
    csv_path = tmp_path / "broker.csv"
    _write_csv(csv_path, ["ticker", "buy_price"], [{"ticker": "ABC", "buy_price": "100"}])
    row = _holding_row()
    row.pop("buy_date")
    row.pop("category_or_sector")
    before = len(extraction._PORTFOLIOS)
    prompts = []

    def fake_invoke(prompt):
        prompts.append(prompt)
        return SimpleNamespace(content=json.dumps([row]))

    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=fake_invoke))
    draft = extraction.extract_draft_holdings(csv_path)
    assert len(extraction._PORTFOLIOS) == before
    assert draft[0]["buy_date"] is None
    assert draft[0]["category_or_sector"] == "Unclassified"
    assert "Never invent or guess buy_date" in prompts[0]
    draft[0].update(asset_type=" ", units="", current_value=None)
    portfolio_id = extraction.save_verified_holdings(draft)
    assert extraction.get_holdings(portfolio_id) == [{
        "asset_type": "Equity",
        "identifier": "ABC",
        "category_or_sector": "Unclassified",
        "units": 1.0,
        "buy_price_or_rate": 100.0,
        "buy_date": None,
        "current_value": 100.0,
    }]


def test_pdf_draft_and_invalid_verified_rows(monkeypatch):
    monkeypatch.setattr(
        extraction, "_extract_pdf_intermediate_json",
        lambda path: json.dumps({"pages": [{"page": 1, "text": "holdings"}]}),
    )
    monkeypatch.setattr(
        extraction, "llm",
        SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=json.dumps([_holding_row()]))),
    )
    assert extraction.extract_draft_holdings("statement.pdf")[0]["identifier"] == "ABC"
    with pytest.raises(PortfolioExtractionError, match="without holdings"):
        extraction.save_verified_holdings([])
    with pytest.raises(PortfolioExtractionError, match="Row 1 .*Buy price or rate"):
        extraction.save_verified_holdings([{"identifier": "ABC"}])


@pytest.mark.parametrize("suffix", [".pdf", ".csv"])
def test_draft_extraction_never_returns_empty_holdings(tmp_path, monkeypatch, suffix):
    path = tmp_path / f"statement{suffix}"
    if suffix == ".pdf":
        monkeypatch.setattr(
            extraction, "_pdf_intermediate_json", lambda _path: '{"pages": []}'
        )
        monkeypatch.setattr(extraction, "_map_rows_with_llm", lambda *_args: [])
    else:
        _write_csv(path, ["ticker"], [{"ticker": "ABC"}])
        monkeypatch.setattr(extraction, "_map_csv_holdings", lambda *_args: [])

    with pytest.raises(PortfolioExtractionError, match="No holdings could be extracted"):
        extraction.extract_draft_holdings(path)


def test_draft_extraction_surfaces_mapping_service_failure(tmp_path, monkeypatch):
    csv_path = tmp_path / "holdings.csv"
    _write_csv(csv_path, ["ticker"], [{"ticker": "ABC"}])

    def fail(_prompt):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=fail))
    with pytest.raises(PortfolioExtractionError, match="Unable to map portfolio holdings"):
        extraction.extract_draft_holdings(csv_path)


def test_draft_extraction_rejects_empty_llm_results_after_retry(monkeypatch):
    monkeypatch.setattr(
        extraction, "_pdf_intermediate_json",
        lambda _path: json.dumps({"pages": [{"text": "No positions found"}]}),
    )
    calls = []
    monkeypatch.setattr(
        extraction, "llm",
        SimpleNamespace(invoke=lambda prompt: (calls.append(prompt) or SimpleNamespace(content="[]"))),
    )
    with pytest.raises(PortfolioExtractionError, match="non-empty JSON array"):
        extraction.extract_draft_holdings("statement.pdf")
    assert len(calls) == 2


def _nsdl_fixture_intermediate():
    pdf = (
        config.PROJECT_ROOT / "tests" / "fixtures" / "real_world"
        / "pdfs" / "nsdl_cas_sample.pdf"
    )
    raw = pdf.read_bytes()
    text = "\n".join(
        match.decode("latin-1").replace(r"\(", "(").replace(r"\)", ")")
        for match in re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", raw)
    )
    return pdf, json.dumps({"pages": [{"page": 1, "text": text}]})


def test_nsdl_pdf_recovers_all_five_source_holdings_without_llm(monkeypatch):
    pdf, intermediate = _nsdl_fixture_intermediate()
    monkeypatch.setattr(extraction, "_pdf_intermediate_json", lambda _path: intermediate)

    def forbidden(_prompt):
        raise AssertionError("The complete NSDL table should not need LLM mapping.")

    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=forbidden))

    holdings = extraction.extract_draft_holdings(pdf)

    assert [holding["identifier"] for holding in holdings] == [
        "INE000A01001", "INE000A01002", "INE000A01003", "INF000000A11", "INF000000B10"
    ]
    assert [holding["asset_type"] for holding in holdings] == [
        "Equity", "Equity", "Equity", "Mutual Fund", "Mutual Fund"
    ]
    assert holdings[0]["buy_price_or_rate"] == 1300
    assert holdings[3]["units"] == 950
    assert holdings[3]["buy_price_or_rate"] == round(72000 / 950, 4)
    assert holdings[3]["buy_date"] == "2026-07-01"
    assert holdings[3]["current_value"] == 80275


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("29,000.00       36,400.00", "36,400.00"),
        ("3 demat equity positions", "4 demat equity positions"),
        ("Invested cost   Market value", "Market value   Invested cost"),
    ],
)
def test_incomplete_nsdl_table_falls_back_to_mapping_without_partial_results(
    monkeypatch, old, new
):
    pdf, intermediate = _nsdl_fixture_intermediate()
    assert old in intermediate
    intermediate = intermediate.replace(old, new)
    calls = []

    def invoke(prompt):
        calls.append(prompt)
        assert "NSDL/CDSL consolidated account statements" in prompt
        assert "wrapped across adjacent lines or table rows" in prompt
        return SimpleNamespace(content=json.dumps([_holding_row()]))

    monkeypatch.setattr(extraction, "_pdf_intermediate_json", lambda _path: intermediate)
    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=invoke))

    assert extraction.extract_draft_holdings(pdf)[0]["identifier"] == "ABC"
    assert len(calls) == 1


def test_missing_price_can_be_reviewed_then_saved(tmp_path, monkeypatch):
    csv_path = tmp_path / "broker.csv"
    _write_csv(csv_path, ["Instrument"], [{"Instrument": "SGBSEP31II-GB"}])
    response = {
        "identifier": "SGBSEP31II-GB",
        "asset_type": "govt security",
        "units": 20,
        "buy_price_or_rate": None,
        "current_value": 124000,
    }
    monkeypatch.setattr(
        extraction, "llm",
        SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=json.dumps([response]))),
    )
    draft = extraction.extract_draft_holdings(csv_path)
    assert draft[0]["buy_price_or_rate"] is None
    assert draft[0]["asset_type"] == "Govt Security"
    with pytest.raises(PortfolioExtractionError, match=r"Row 1 \(SGBSEP31II-GB\).*required"):
        extraction.save_verified_holdings(draft)
    draft[0]["buy_price_or_rate"] = 5000
    assert extraction.get_holdings(extraction.save_verified_holdings(draft))[0]["buy_price_or_rate"] == 5000


def test_underscores_dates_and_total_cost_conversion(tmp_path, monkeypatch):
    csv_path = tmp_path / "fund.csv"
    _write_csv(csv_path, ["Scheme", "Units", "Cost Value"], [
        {"Scheme": "Fund 7_000", "Units": "950", "Cost Value": "72000"}
    ])
    prompts = []
    def invoke(prompt):
        prompts.append(prompt)
        return SimpleNamespace(content='''[
            {"identifier":"Fund 7_000","asset_type":"Mutual Fund",
             "units":950,"total_cost":72_000.0,"buy_price_or_rate":72_000.0,
             "buy_date":"01-JUL-2026","current_value":80_000.0}
        ]''')
    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=invoke))
    holding = extraction.extract_draft_holdings(csv_path)[0]
    assert holding["identifier"] == "Fund 7_000"
    assert holding["buy_price_or_rate"] == round(72000 / 950, 4)
    assert holding["buy_date"] == "2026-07-01"
    assert holding["current_value"] == 80000
    assert "NEVER put total cost" in prompts[0]


def test_draft_excludes_csv_total_and_never_uses_current_value_as_cost(tmp_path, monkeypatch):
    csv_path = tmp_path / "broker.csv"
    _write_csv(csv_path, ["Instrument", "Cur. val"], [
        {"Instrument": "ABC", "Cur. val": "1000"},
        {"Instrument": "Total", "Cur. val": "1000"},
    ])
    def invoke(prompt):
        assert '"Instrument": "Total"' not in prompt
        assert "Never use current value" in prompt
        return SimpleNamespace(content='[{"identifier":"ABC","current_value":1000}]')
    monkeypatch.setattr(extraction, "llm", SimpleNamespace(invoke=invoke))
    assert extraction.extract_draft_holdings(csv_path)[0]["buy_price_or_rate"] is None


def test_treasury_export_preserves_source_rate_and_missing_purchase_prices(tmp_path, monkeypatch):
    csv_path = tmp_path / "treasury.csv"
    headers = ["Instrument", "Principal or Units", "Interest Rate (%)", "Start Date"]
    _write_csv(csv_path, headers, [
        {"Instrument": "FD-A", "Principal or Units": "250000", "Interest Rate (%)": "7.1", "Start Date": "10-12-2024"},
        {"Instrument": "SGB-A", "Principal or Units": "20", "Interest Rate (%)": "", "Start Date": "20-09-2023"},
    ])
    mapped = [
        {"identifier": "FD-A", "asset_type": "FD", "units": 1, "buy_price_or_rate": 250000},
        {"identifier": "SGB-A", "asset_type": "Govt Security", "units": 20, "buy_price_or_rate": 6200},
    ]
    monkeypatch.setattr(
        extraction, "llm",
        SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=json.dumps(mapped))),
    )
    fd, sgb = extraction.extract_draft_holdings(csv_path)
    assert (fd["units"], fd["buy_price_or_rate"], fd["buy_date"]) == (250000, 7.1, "2024-12-10")
    assert sgb["buy_price_or_rate"] is None
    assert sgb["buy_date"] == "2023-09-20"


@pytest.mark.parametrize("input_date", ["2026-07-01", "01-JUL-2026", "01-07-2026", "01/07/2026"])
def test_date_formats_are_normalized_in_both_models(input_date):
    row = _holding_row()
    row["buy_date"] = input_date
    assert extraction.DraftHoldingItem.model_validate(row).buy_date == date(2026, 7, 1)
    assert extraction.HoldingItem.model_validate(row).buy_date == date(2026, 7, 1)


def test_save_defaults_fd_principal_and_normal_price():
    rows = [
        {"identifier": "FD-A", "asset_type": "FD", "units": 250000, "buy_price_or_rate": 7.1},
        {"identifier": "ABC", "asset_type": "Equity", "units": 10, "buy_price_or_rate": 100},
    ]
    holdings = extraction.get_holdings(extraction.save_verified_holdings(rows))
    assert holdings[0]["current_value"] == 250000
    assert holdings[1]["current_value"] == 1000


@pytest.mark.parametrize("field,value", [
    ("units", 0), ("units", -1), ("units", float("nan")),
    ("buy_price_or_rate", -1), ("buy_price_or_rate", float("inf")),
    ("current_value", -1), ("current_value", float("nan")),
])
def test_final_save_rejects_nonfinite_or_invalid_values(field, value):
    row = _holding_row()
    row[field] = value
    with pytest.raises(PortfolioExtractionError, match="invalid"):
        extraction.save_verified_holdings([row])


def test_mapping_error_includes_both_attempts(monkeypatch):
    responses = iter(['not JSON', '[{"identifier": ""}]'])
    monkeypatch.setattr(
        extraction, "llm",
        SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=next(responses))),
    )
    with pytest.raises(PortfolioExtractionError) as error:
        extraction._map_rows_with_llm("[]", extraction.DraftHoldingItem)
    assert "Attempt 1:" in str(error.value)
    assert "Attempt 2:" in str(error.value)
    assert "identifier" in str(error.value)


def test_llamaparse_cli_writes_result_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    import sys

    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"PDF")
    output = tmp_path / "out"
    result = {"job": {"status": "COMPLETED", "tier": "fast", "usage": {"credits": 2}}, "items": {"pages": [{}]}}
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "test-key")
    monkeypatch.setattr(v2, "extract_pdf", lambda *args, **kwargs: result)
    monkeypatch.setattr(sys, "argv", ["extract", str(pdf), "--output-dir", str(output)])
    v2.main()
    saved = output / "sample-llamaparse.json"
    assert json.loads(saved.read_text()) == result
    assert "pages=1, credits=2" in capsys.readouterr().out
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        v2.main()


@pytest.mark.parametrize("failure", ["bad_interval", "missing_pdf", "not_pdf"])
def test_llamaparse_cli_rejects_invalid_input(tmp_path, monkeypatch, failure):
    import sys

    path = tmp_path / ("statement.txt" if failure == "not_pdf" else "statement.pdf")
    if failure != "missing_pdf":
        path.write_text("test")
    args = ["extract", str(path), "--output-dir", str(tmp_path / "out")]
    if failure == "bad_interval":
        args += ["--poll-interval", "0"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(FileNotFoundError if failure == "missing_pdf" else SystemExit):
        v2.main()


def test_llamaparse_key_file_and_response_failures(tmp_path, monkeypatch):
    from urllib.error import URLError

    monkeypatch.delenv("LLAMA_CLOUD_API_KEY", raising=False)
    env_file = tmp_path / "parser.env"
    with pytest.raises(FileNotFoundError, match="unset"):
        v2.load_api_key(env_file)
    env_file.write_text("# comment\nOTHER=ignored\nLLAMA_CLOUD_API_KEY='test-key'\n")
    assert v2.load_api_key(env_file) == "test-key"
    env_file.write_text("OTHER=value\n")
    with pytest.raises(RuntimeError, match="not found"):
        v2.load_api_key(env_file)
    monkeypatch.setattr(v2, "urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(URLError("offline")))
    with pytest.raises(RuntimeError, match="offline"):
        v2.request_json("https://example.invalid", "test-key")
    monkeypatch.setattr(v2, "urlopen", lambda *_args, **_kwargs: BytesIO(b"[]"))
    with pytest.raises(RuntimeError, match="not an object"):
        v2.request_json("https://example.invalid", "test-key")


@pytest.mark.parametrize("invalid", ["missing", "job", "object", "pages"])
def test_llamaparse_rejects_invalid_response_shapes(invalid):
    result = {key: None for key in v2.RESPONSE_FIELDS}
    result.update(job={"status": "COMPLETED"}, items={"pages": []}, markdown={"pages": []}, metadata={"pages": []}, job_metadata={})
    if invalid == "missing":
        result.pop("text")
    elif invalid == "job":
        result["job"] = {"status": "PENDING"}
    elif invalid == "object":
        result["job_metadata"] = []
    else:
        result["items"] = {"pages": None}
    with pytest.raises(RuntimeError):
        v2.validate_response_shape(result)


def test_llamaparse_poll_timeout_and_missing_job(tmp_path, monkeypatch):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"PDF")
    monkeypatch.setattr(v2, "request_json", lambda *args, **kwargs: {})
    with pytest.raises(RuntimeError, match="job id"):
        v2.extract_pdf(pdf, "test-key", tier="fast", version="latest", poll_interval=1, timeout=1)
    responses = iter([{"id": "job/1"}, {"job": {"status": "PENDING"}}])
    monkeypatch.setattr(v2, "request_json", lambda *args, **kwargs: next(responses))
    times = iter([0.0, 2.0])
    monkeypatch.setattr(v2.time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError, match="did not finish"):
        v2.extract_pdf(pdf, "test-key", tier="fast", version="latest", poll_interval=1, timeout=1)
