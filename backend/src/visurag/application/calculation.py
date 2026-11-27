"""Application service for deterministic arithmetic verification (shared by MCP & REST)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from visurag.domain.calculation import (
    CalculationResult,
    StructuredOperation,
    evaluate_safe_expression,
    evaluate_structured_operation,
)
from visurag.domain.errors import ValidationError


class CalculationService:
    """Verifies arithmetic expressions or structured operations safely without eval/exec."""

    def verify(
        self,
        *,
        expression: str | None = None,
        variables: Mapping[str, float] | None = None,
        operation: StructuredOperation | None = None,
        values: Sequence[float] | None = None,
        precision: int | None = None,
    ) -> CalculationResult:
        has_expr = expression is not None and bool(expression.strip())
        has_op = operation is not None

        if has_expr and has_op:
            raise ValidationError(
                "Provide either 'expression' or 'operation', not both at the same time."
            )
        if not has_expr and not has_op:
            raise ValidationError(
                "Provide either an arithmetic 'expression' or a structured "
                "'operation' with 'values'."
            )

        if has_expr:
            assert expression is not None
            return evaluate_safe_expression(
                expression,
                variables=variables,
                precision=precision,
            )

        assert operation is not None
        if values is None:
            raise ValidationError("'values' is required when using a structured 'operation'.")
        return evaluate_structured_operation(
            operation,
            values,
            precision=precision,
        )
