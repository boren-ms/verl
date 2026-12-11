"""The acoustic judge must accept common financial transcript display forms."""

import pytest

from recipe.phimm.agentic.ctc_text import spoken_ctc_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$5.2 million", "FIVE POINT TWO MILLION DOLLARS"),
        ("12.5%", "TWELVE POINT FIVE PERCENT"),
        ("2024", "TWENTY TWENTY FOUR"),
        ("Q1 2024", "FIRST QUARTER TWENTY TWENTY FOUR"),
        ("3Q 2025", "THIRD QUARTER TWENTY TWENTY FIVE"),
        ("21st", "TWENTY FIRST"),
        ("$1,234.50", "ONE THOUSAND TWO HUNDRED AND THIRTY FOUR POINT FIVE ZERO DOLLARS"),
        ("-2.0%", "MINUS TWO POINT ZERO PERCENT"),
        ("We’re up 5% — yes!", "WE'RE UP FIVE PERCENT YES"),
    ],
)
def test_financial_display_forms(text, expected):
    assert spoken_ctc_text(text) == expected
