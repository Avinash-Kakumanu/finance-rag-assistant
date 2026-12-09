from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class FlexibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class ChunkingConfig(FlexibleModel):
    method: str
    target_tokens: int
    max_tokens: int
    token_count_method: str
    token_count_note: str
    overlap: int


class DocumentInfo(FlexibleModel):
    document_id: str
    source_pdf: str
    source_job_id: str
    source_page_count: int
    source_status: str


class SectionPathDetail(FlexibleModel):
    heading: str
    original_level: int


class ElementRef(FlexibleModel):
    page_number: int
    item_index: int
    type: str


class ChunkWarning(FlexibleModel):
    type: str
    details: str


class Chunk(FlexibleModel):
    chunk_id: str
    document_id: str
    source_pdf: str
    chunk_type: str
    content: str
    token_count_estimate: int
    page_start: int
    page_end: int
    section_path: list[str]
    section_path_details: list[SectionPathDetail]
    element_types: list[str]
    element_refs: list[ElementRef]
    warnings: list[str | ChunkWarning] = Field(default_factory=list)
    confidence_estimate: float | None = None
    language: str | None = None
    ordered: bool | None = None
    list_part: int | None = None
    list_parts: int | None = None
    table_part: int | None = None
    table_parts: int | None = None
    table_rows: list[list[str]] | None = None


class QaFlag(FlexibleModel):
    page_number: int
    item_index: int
    issue: str
    details: list[ChunkWarning] | None = None


class ChunkingResult(FlexibleModel):
    schema_version: str
    chunking: ChunkingConfig
    document: DocumentInfo
    chunk_count: int
    chunks: list[Chunk]
    qa_flags: list[QaFlag] = Field(default_factory=list)


class BaseSliceInput(BaseModel):
    asset_type_filters: Optional[
        list[Literal["Equity", "Mutual Fund", "FD", "Govt Security"]]
    ] = None
    identifier_filters: Optional[list[str]] = None
    sector_filters: Optional[list[str]] = None


class GroupableSliceInput(BaseSliceInput):
    group_by: Optional[
        Literal["asset_type", "category_or_sector", "identifier"]
    ] = None


class HoldingConcentrationInput(BaseModel):
    concentration_threshold_pct: float = 20.0


class SectorConcentrationInput(BaseModel):
    concentration_threshold_pct: float = 30.0


class AlignmentInput(BaseModel):
    horizon: Optional[Literal["<2 yrs", "2-5 yrs", "5+ yrs"]] = None
    risk_comfort: Optional[Literal["Conservative", "Moderate", "Aggressive"]] = None


class GoalPlanInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    start_mode: Literal["starter_first", "goal_first"] | None = None
    saving_mode: Literal["lump_sum", "fixed_monthly", "step_up_monthly", "combined"] | None = None
    goal_label: str | None = None
    goal_type: Literal["general", "education"] | None = None
    years: int | None = Field(default=None, gt=0)
    monthly_amount: float | None = Field(default=None, ge=0)
    lump_sum_amount: float | None = Field(default=None, ge=0)
    target_amount_today: float | None = Field(default=None, gt=0)
    existing_savings: float | None = Field(default=None, ge=0)
    include_portfolio_value: bool = False
    portfolio_id: str | None = None
    risk_comfort: Literal["Conservative", "Moderate", "Aggressive"] | None = None
    expected_return_pct: float | None = Field(default=None, gt=-100)
    inflation_pct: float | None = Field(default=None, gt=-100)
    step_up_pct: float | None = Field(default=None, ge=0)
    monthly_budget: float | None = Field(default=None, ge=0)


class GoalCompass(BaseModel):
    goal_label: str | None = None
    target_amount_today: float | None = None
    years: int
    monthly_amount: float | None = None


class TaxEducationInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    topic: Literal[
        "overview", "equity", "mutual_funds", "fd", "government_securities",
        "elss", "tax_regimes", "switch", "portfolio_tax", "itr_filing",
        "salary_tax", "crypto", "real_estate", "regime_advice",
    ] = "overview"
    example_asset: Literal["stock", "equity_fund", "debt_fund", "fd", "government_security"] | None = None
    profit_inr: float | None = Field(default=None, ge=0)
    holding_months: int | None = Field(default=None, ge=0)
    tax_system: Literal["Not sure", "New Tax System", "Old Tax System"] | None = None
    goal_years: int | None = Field(default=None, gt=0)


class MarketSnapshotInput(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=2)
    include_history: bool = True


class NewsLookupInput(BaseModel):
    topic_or_ticker: str | None = None
