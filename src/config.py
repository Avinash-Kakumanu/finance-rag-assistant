from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
EVAL_RESULTS_DIR = DATA_DIR / "eval_results"
EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.jsonl"
RETRIEVAL_METRICS_PATH = EVAL_RESULTS_DIR / "retrieval_metrics.csv"
CHUNKS_DIR = DATA_DIR / "json_chunks"
EXTRACTS_DIR = DATA_DIR / "json_extracts"
PDFS_DIR = DATA_DIR / "pdfs"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma"
SPARSE_INDEX_PATH = DATA_DIR / "splade_sparse_index.json"
TREE_RELATIONSHIPS_PATH = DATA_DIR / "tree_relationships.json"

COLLECTION_NAME = "finance_rag"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
EMBEDDING_COST_PER_1M_TOKENS: float = 0.02
EMBEDDING_TOKENIZER_ENCODING: str = "cl100k_base"
DISTANCE_METRIC = "cosine"
DEFAULT_TOP_K = 5
DENSE_TOP_K = DEFAULT_TOP_K
SPARSE_TOP_K = DEFAULT_TOP_K
HYBRID_TOP_K = DEFAULT_TOP_K
HYBRID_CANDIDATE_MULTIPLIER = 5
HYBRID_MIN_CANDIDATES = 30
PARENT_CHILD_TOP_K = DEFAULT_TOP_K
TREE_TOP_K = DEFAULT_TOP_K
TREE_MAX_DEPTH: int | None = None  # None means no limit
SPLADE_MODEL = "naver/splade-cocondenser-ensembledistil"
SPLADE_MAX_LENGTH = 512
SPLADE_BATCH_SIZE = 2
RRF_K = 60
RAG_DOCUMENT_CATEGORIES = {
    "mutual_funds_etfs": frozenset({
        "introduction-to-exchange-traded-funds-etfs",
        "introduction-to-mutual-funds-investing",
        "mutual-funds-for-advanced",
        "mutual-funds-for-beginners",
        "mutual-funds-for-intermediate",
    }),
    "markets_trading": frozenset({
        "beginners-guide-capital-markets",
        "corporate-actions-dividends-bonus-splits",
        "how-to-buy-and-sell-shares",
        "introduction-to-securities-markets",
        "pragati-basics-capital-markets-english",
        "pragati-basics-capital-markets-english-2025",
        "samriddhi-active-investing-english",
        "samriddhi-active-investing-english-2025",
    }),
    "ipo_rights": frozenset({
        "how-to-invest-in-ipo",
        "how-to-invest-in-rights-issue",
    }),
    "financial_planning": frozenset({
        "fame-fourth-edition",
        "financial-education-booklet-english",
        "financial-planning-guide-english",
        "parichay-introduction-financial-literacy-english",
        "parichay-school-students-english",
        "pratham-introduction-financial-planning-english",
    }),
    "investor_protection": frozenset({
        "depository-services",
        "kyc-trading-and-demat-account-opening",
        "safeguarding-against-securities-market-frauds",
        "sebi-complaints-redressal-system-scores",
    }),
}

llm = ChatOpenAI(model="gpt-4o-mini")

PORTFOLIO_RECURSION_LIMIT = 30
PORTFOLIO_NUMERIC_GATE_MAX_RETRIES = 2
PORTFOLIO_TRACE_MAX_MESSAGES = 6
PORTFOLIO_PROMPT_VERSION = "portfolio-v6"
PORTFOLIO_NUMERIC_FIDELITY_THRESHOLD = 1.0
PORTFOLIO_MAX_TOOL_CALLS = 10
GOAL_DEFAULT_INFLATION_PCT = 6.0
GOAL_EDUCATION_INFLATION_PCT = 10.0
GOAL_RETURN_BANDS = {"Conservative": 7.0, "Moderate": 10.0, "Aggressive": 12.0}
GOAL_SHORT_HORIZON_YEARS = 3
GOAL_MAX_TOOL_CALLS = 3
GOAL_TRACE_MAX_MESSAGES = 6
GOAL_RECURSION_LIMIT = 20
GOAL_NUMERIC_GATE_MAX_RETRIES = 2
GOAL_PROMPT_VERSION = "goal-v1"
GOAL_MAX_LEVER_YEARS = 100
TAX_EQUITY_LTCG_MONTHS = 12
TAX_EQUITY_LTCG_EXEMPTION_INR = 125000
TAX_EQUITY_LTCG_RATE_PCT = 12.5
TAX_EQUITY_STCG_RATE_PCT = 20.0
TAX_ELSS_LOCK_IN_YEARS = 3
TAX_FD_LOCK_IN_YEARS = 5
TAX_FD_TDS_GENERAL_INR = 50000
TAX_FD_TDS_SENIOR_INR = 100000
TAX_MAX_TOOL_CALLS = 3
TAX_TRACE_MAX_MESSAGES = 6
TAX_RECURSION_LIMIT = 20
TAX_NUMERIC_GATE_MAX_RETRIES = 2
TAX_PROMPT_VERSION = "tax-v1"
MARKET_CACHE_TTL_SECONDS = 600
MARKET_REQUEST_TIMEOUT_SECONDS = 8
MARKET_DEFAULT_INDICES = ("^NSEI", "^BSESN")
MARKET_MAX_TOOL_CALLS = 3
MARKET_TRACE_MAX_MESSAGES = 6
MARKET_RECURSION_LIMIT = 20
MARKET_NUMERIC_GATE_MAX_RETRIES = 2
MARKET_PROMPT_VERSION = "market-v1"
MARKET_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
MARKET_YAHOO_SUMMARY_URL = "https://query1.finance.yahoo.com/v10/finance/quoteSummary/{ticker}"
MARKET_YAHOO_COOKIE_URL = "https://fc.yahoo.com"
MARKET_YAHOO_CRUMB_URL = "https://query1.finance.yahoo.com/v1/test/getcrumb"
MARKET_ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
MARKET_UI_SNAPSHOT_PATH = EVAL_RESULTS_DIR / "ui_snapshots" / "market_overview.png"
NEWS_WHITELIST_FEEDS = {
    "LiveMint": "https://www.livemint.com/rss/markets",
    "Economic Times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Moneycontrol": "https://www.moneycontrol.com/rss/marketreports.xml",
}
NEWS_WHITELIST_HOSTS = frozenset({
    "www.livemint.com", "economictimes.indiatimes.com", "www.moneycontrol.com",
})
NEWS_CACHE_TTL_SECONDS = 1200
NEWS_REQUEST_TIMEOUT_SECONDS = 5
NEWS_MAX_ITEMS = 5
NEWS_MAX_TOOL_CALLS = 3
NEWS_TRACE_MAX_MESSAGES = 6
NEWS_RECURSION_LIMIT = 20
NEWS_GATE_MAX_RETRIES = 2
NEWS_PROMPT_VERSION = "news-v1"
TAX_DISCLAIMER = (
    "This is educational information, not tax or CA advice and not for tax filing."
)
SINGLE_HOLDING_THRESHOLD_PCT = 20.0
SECTOR_THRESHOLD_PCT = 30.0
CAGR_MIN_DAYS = 365
XIRR_MIN_DAYS = 30
HORIZON_EQUITY_CEILING_PCT = 40.0
RISK_CEILINGS = {
    "Conservative": 40.0,
    "Moderate": 70.0,
    "Aggressive": 90.0,
}

GOLDEN_EVAL_PATH = DATA_DIR / "golden_eval.jsonl"
E2E_PER_CASE_METRICS_PATH = EVAL_RESULTS_DIR / "e2e_metrics_per_case.csv"
E2E_SUMMARY_METRICS_PATH = EVAL_RESULTS_DIR / "e2e_metrics_summary.csv"
LANGSMITH_EVAL_PROJECT_SUFFIX = "-eval"
LANGSMITH_PROD_SAMPLE_RATE = 0.20
E2E_CORE_PASS_RATE_THRESHOLD = 0.90
E2E_CACHE_HIT_RATE_THRESHOLD = 0.50
ACCEPTANCE_LATENCY_MAX_MS = 40000
ACCEPTANCE_5_TURN_MAX_COST_USD = 0.02
ACCEPTANCE_10_TURN_MAX_COST_USD = 0.05
ACCEPTANCE_20_TURN_MAX_COST_USD = 0.08
MODEL_INPUT_COST_PER_1M_USD = 0.15
MODEL_OUTPUT_COST_PER_1M_USD = 0.60
ORCHESTRATOR_PROMPT_VERSION = "orchestrator-v6"
ROUTING_ACCURACY_THRESHOLD = 0.95
QA_PROMPT_VERSION = "qa-v7"
QA_FAITHFULNESS_THRESHOLD = 0.80
QA_RELEVANCY_THRESHOLD = 0.70
QA_CITATION_COMPLIANCE_THRESHOLD = 1.0
SYNTHESIZER_PROMPT_VERSION = "synthesizer-v5"
SYNTHESIZER_NUMERIC_FIDELITY_THRESHOLD = 1.0
EXTRACTION_PROMPT_VERSION = "extraction-v1"
EXTRACTION_ROW_ACCURACY_THRESHOLD = 1.0
EXTRACTION_MAX_ATTEMPTS = 2
EXTRACTION_PRICE_MATCH_TOLERANCE = 0.01
MAX_QUERY_CHARS = 5000
EDUCATIONAL_DISCLAIMER = (
    "Disclaimer: This analysis is for educational purposes only and is not investment advice."
)
SAFE_FALLBACK = (
    "I cannot help with that request. Please rephrase it without personal identifiers. "
    f"{EDUCATIONAL_DISCLAIMER}"
)
GUARDRAIL_SAFE_FALLBACK = SAFE_FALLBACK
