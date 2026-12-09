import pytest
from pydantic import ValidationError

from src.schemas import (
    AlignmentInput,
    BaseSliceInput,
    GroupableSliceInput,
    HoldingConcentrationInput,
    SectorConcentrationInput,
)


def test_schemas_accept_valid_data():
    base_slice = BaseSliceInput(
        asset_type_filters=["Equity", "Mutual Fund"],
        identifier_filters=["ABC", "FUND-1"],
        sector_filters=["Banking"],
    )
    groupable_slice = GroupableSliceInput(
        asset_type_filters=["FD"],
        group_by="identifier",
    )
    holding_concentration = HoldingConcentrationInput(
        concentration_threshold_pct=25.0
    )
    sector_concentration = SectorConcentrationInput(
        concentration_threshold_pct=35.0
    )
    alignment = AlignmentInput(horizon="2-5 yrs", risk_comfort="Moderate")

    assert base_slice.asset_type_filters == ["Equity", "Mutual Fund"]
    assert base_slice.identifier_filters == ["ABC", "FUND-1"]
    assert base_slice.sector_filters == ["Banking"]
    assert groupable_slice.group_by == "identifier"
    assert holding_concentration.concentration_threshold_pct == 25.0
    assert sector_concentration.concentration_threshold_pct == 35.0
    assert alignment.horizon == "2-5 yrs"
    assert alignment.risk_comfort == "Moderate"


def test_schemas_use_expected_defaults():
    assert BaseSliceInput().model_dump() == {
        "asset_type_filters": None,
        "identifier_filters": None,
        "sector_filters": None,
    }
    assert GroupableSliceInput().group_by is None
    assert HoldingConcentrationInput().concentration_threshold_pct == 20.0
    assert SectorConcentrationInput().concentration_threshold_pct == 30.0
    assert AlignmentInput().model_dump() == {
        "horizon": None,
        "risk_comfort": None,
    }


def test_schemas_reject_invalid_types_and_literals():
    invalid_inputs = (
        (BaseSliceInput, {"asset_type_filters": "Equity"}),
        (BaseSliceInput, {"identifier_filters": [123]}),
        (BaseSliceInput, {"asset_type_filters": ["Crypto"]}),
        (GroupableSliceInput, {"group_by": []}),
        (HoldingConcentrationInput, {"concentration_threshold_pct": []}),
        (SectorConcentrationInput, {"concentration_threshold_pct": []}),
        (AlignmentInput, {"horizon": 2}),
        (AlignmentInput, {"risk_comfort": "Low"}),
    )

    for model, values in invalid_inputs:
        with pytest.raises(ValidationError):
            model(**values)
