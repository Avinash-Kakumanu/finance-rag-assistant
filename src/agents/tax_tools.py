import json
from typing import Literal

from langchain_core.tools import tool

from src import config
from src.schemas import TaxEducationInput


@tool(args_schema=TaxEducationInput)
def lookup_tax_education(
    topic: Literal[
        "overview", "equity", "mutual_funds", "fd", "government_securities",
        "elss", "tax_regimes", "switch", "portfolio_tax", "itr_filing",
        "salary_tax", "crypto", "real_estate", "regime_advice",
    ] = "overview",
    example_asset: Literal["stock", "equity_fund", "debt_fund", "fd", "government_security"] | None = None,
    profit_inr: float | None = None,
    holding_months: int | None = None,
    tax_system: Literal["Not sure", "New Tax System", "Old Tax System"] | None = None,
    goal_years: int | None = None,
) -> str:
    """Look up Indian investment tax concepts and illustrative equity-gain calculations."""
    inputs = TaxEducationInput.model_validate(locals())
    excluded = {"portfolio_tax", "itr_filing", "salary_tax", "crypto", "real_estate", "regime_advice"}
    if inputs.topic in excluded:
        return json.dumps({
            "status": "not_covered",
            "reason": (
                "I cannot calculate an actual portfolio tax bill, prepare tax filings, "
                "calculate salary tax, advise on crypto or real estate, or choose a tax regime. "
                "I can explain investment tax concepts or a hypothetical example instead."
            ),
        })

    equity = {
        "long_term_after_months": config.TAX_EQUITY_LTCG_MONTHS,
        "long_term_rate_pct": config.TAX_EQUITY_LTCG_RATE_PCT,
        "annual_aggregate_exemption_inr": config.TAX_EQUITY_LTCG_EXEMPTION_INR,
        "short_term_rate_pct": config.TAX_EQUITY_STCG_RATE_PCT,
        "conditions": (
            "Illustrates eligible listed equity and equity-oriented funds with applicable "
            "securities transaction tax; rates are for transfers on or after 23 July 2024. "
            "The annual long-term exemption is shared across eligible gains, not per sale. "
            "Cess, surcharge, loss offsets and other individual adjustments are excluded."
        ),
        "effective_day": 23,
        "effective_month": 7,
        "effective_year": 2024,
    }
    mutual_funds = {
        "equity": "Eligible equity-oriented fund gains follow the listed-equity illustration.",
        "debt": (
            "Some specified debt funds are taxed as short-term gains at the applicable slab "
            "regardless of holding period. Classification and acquisition date matter; "
            "older units and other fund types can follow different rules."
        ),
    }
    fd = {
        "tds_general_inr": config.TAX_FD_TDS_GENERAL_INR,
        "tds_senior_inr": config.TAX_FD_TDS_SENIOR_INR,
        "tax_saver_lock_in_years": config.TAX_FD_LOCK_IN_YEARS,
        "note": (
            "Bank fixed-deposit interest is generally taxable at the applicable income-tax "
            "slab. The TDS thresholds concern aggregate interest for the financial year, "
            "not a tax-free allowance; tax may still be due below them. Eligibility and "
            "exceptions apply. Tax-saver deposits have a withdrawal lock-in."
        ),
    }
    elss = {
        "lock_in_years": config.TAX_ELSS_LOCK_IN_YEARS,
        "note": (
            "Each ELSS instalment has its own lock-in from its investment date. "
            "A lock-in is not a tax exemption; eligible equity gains are taxed separately."
        ),
    }
    regimes = {
        "old": "Eligible ELSS and tax-saver FD investments may qualify for the deduction, subject to conditions and the shared limit.",
        "new": "The eligible-investment deduction is generally unavailable under the new tax system; lock-ins still apply.",
        "note": "The deduction was known as section 80C under the earlier Act; section 123 applies under the Income-tax Act, 2025.",
        "current_section": 123,
        "current_act_year": 2025,
    }
    table = {
        "equity": equity,
        "mutual_funds": mutual_funds,
        "fd": fd,
        "elss": elss,
        "tax_regimes": regimes,
        "government_securities": {
            "note": (
                "Government-security interest is generally taxable; treatment of sale gains "
                "depends on the instrument, listing and holding period. Do not assume one rate."
            ),
        },
        "switch": {
            "note": (
                "A switch between mutual-fund schemes normally redeems or sells the original "
                "units and buys new units; the redemption can trigger capital-gains tax. "
                "Lock-ins and the circumstances of the transaction still matter."
            ),
        },
    }
    topics = {
        "overview": list(table),
        "equity": ["equity"],
        "mutual_funds": ["equity", "mutual_funds"],
        "fd": ["fd", "tax_regimes"],
        "government_securities": ["government_securities"],
        "elss": ["elss", "fd", "tax_regimes", "equity"],
        "tax_regimes": ["elss", "fd", "tax_regimes"],
        "switch": ["switch", "equity", "mutual_funds"],
    }
    result = {
        "status": "ok",
        "topic": inputs.topic,
        "rules": {name: table[name] for name in topics[inputs.topic]},
        "tax_system": inputs.tax_system,
        "disclaimer": config.TAX_DISCLAIMER,
    }
    if inputs.goal_years is not None and inputs.topic in {"overview", "elss", "fd", "tax_regimes"}:
        result["goal_lock_in"] = {
            "goal_years": inputs.goal_years,
            "elss_clash": inputs.goal_years < config.TAX_ELSS_LOCK_IN_YEARS,
            "tax_saver_fd_clash": inputs.goal_years < config.TAX_FD_LOCK_IN_YEARS,
            "note": "A lock-in extending beyond a goal deadline can restrict access to savings.",
        }
    if inputs.profit_inr is not None or inputs.holding_months is not None or inputs.example_asset is not None:
        missing = [
            name for name in ("example_asset", "profit_inr", "holding_months")
            if getattr(inputs, name) is None
        ]
        if missing:
            result.update(status="needs_input", missing_fields=missing)
        elif inputs.example_asset not in {"stock", "equity_fund"}:
            result["example"] = {
                "status": "not_calculated",
                "reason": "The applicable slab or instrument-specific rules are not known; no tax amount is calculated.",
            }
        else:
            long_term = inputs.holding_months > config.TAX_EQUITY_LTCG_MONTHS
            rate = config.TAX_EQUITY_LTCG_RATE_PCT if long_term else config.TAX_EQUITY_STCG_RATE_PCT
            exemption = config.TAX_EQUITY_LTCG_EXEMPTION_INR if long_term else 0
            taxable = max(0.0, inputs.profit_inr - exemption)
            result["rules"]["equity"] = equity
            result["example"] = {
                "asset": inputs.example_asset,
                "profit_inr": inputs.profit_inr,
                "holding_months": inputs.holding_months,
                "holding_category": "long_term" if long_term else "short_term",
                "assumed_unused_exemption_inr": exemption,
                "taxable_gain_inr": round(taxable, 2),
                "rate_pct": rate,
                "illustrative_base_tax_inr": round(taxable * rate / 100, 2),
                "assumptions": (
                    "Hypothetical base tax only, assuming the full annual long-term exemption "
                    "is unused where applicable; excludes cess, surcharge, other gains, losses "
                    "and individual adjustments. Not an actual tax bill or filing calculation."
                ),
            }
    return json.dumps(result, ensure_ascii=False, allow_nan=False)
