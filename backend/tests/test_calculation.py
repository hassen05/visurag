"""Tests for safe deterministic arithmetic verification (AST allowlist & structured ops)."""

from __future__ import annotations

import pytest

from visurag.application.calculation import CalculationService
from visurag.domain.calculation import CALCULATION_DISCLAIMER
from visurag.domain.errors import ValidationError


def test_structured_operations_and_traces() -> None:
    svc = CalculationService()

    sum_res = svc.verify(operation="sum", values=[120, 185, 210, 140])
    assert sum_res.result == 655.0
    assert sum_res.trace
    assert sum_res.disclaimer == CALCULATION_DISCLAIMER

    diff_res = svc.verify(operation="difference", values=[210, 120])
    assert diff_res.result == 90.0

    prod_res = svc.verify(operation="product", values=[4, 2.5, 10])
    assert prod_res.result == 100.0

    ratio_res = svc.verify(operation="ratio", values=[10, 4], precision=2)
    assert ratio_res.result == 2.5

    pct_res = svc.verify(operation="percentage_change", values=[120, 180], precision=2)
    assert pct_res.result == 50.0

    avg_res = svc.verify(operation="average", values=[10, 20, 30])
    assert avg_res.result == 20.0

    assert svc.verify(operation="min", values=[9, 3, 7]).result == 3.0
    assert svc.verify(operation="max", values=[9, 3, 7]).result == 9.0


def test_safe_expression_with_variables_and_allowed_functions() -> None:
    svc = CalculationService()

    res = svc.verify(
        expression="((q3 - q1) / q1) * 100",
        variables={"q1": 120.0, "q3": 210.0},
        precision=2,
    )
    assert res.result == 75.0
    assert res.formula == "((q3 - q1) / q1) * 100"
    assert res.inputs == {"q1": 120.0, "q3": 210.0}
    assert len(res.trace) >= 3

    fn_res = svc.verify(expression="round(abs(-3.456) + max(1, 4, 2), 2)")
    assert fn_res.result == 7.46


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('id')",
        "eval('1 + 1')",
        "open('/etc/passwd').read()",
        "(1).__class__.__base__",
        "[x for x in range(10)]",
        "(lambda x: x)(1)",
        "2 ** 100000",
        "10 / 0",
        "unknown_var + 1",
        "'string' + 'concat'",
        "abs(1, 2)",
    ],
)
def test_unsafe_or_invalid_expressions_are_rejected(malicious_expr: str) -> None:
    svc = CalculationService()
    with pytest.raises(ValidationError):
        svc.verify(expression=malicious_expr)


def test_calculation_argument_validation() -> None:
    svc = CalculationService()

    with pytest.raises(ValidationError):
        svc.verify()
    with pytest.raises(ValidationError):
        svc.verify(expression="1 + 1", operation="sum", values=[1, 1])
    with pytest.raises(ValidationError):
        svc.verify(operation="percentage_change", values=[0, 10])
    with pytest.raises(ValidationError):
        svc.verify(operation="ratio", values=[10, 0])
    with pytest.raises(ValidationError):
        svc.verify(expression="x + 1", variables={"_bad": 1.0})
