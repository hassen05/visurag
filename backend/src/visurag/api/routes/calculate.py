"""Safe arithmetic verification REST endpoint (/api/v1/calculate) sharing CalculationService."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from visurag.application.calculation import CalculationService
from visurag.domain.calculation import StructuredOperation

router = APIRouter(prefix="/api/v1", tags=["calculate"])


class CalculateRequest(BaseModel):
    expression: str | None = None
    variables: dict[str, float] | None = None
    operation: StructuredOperation | None = None
    values: list[float] | None = None
    precision: int | None = None


class CalculateResponse(BaseModel):
    result: float
    formula: str
    inputs: dict[str, float] | list[float]
    trace: list[str]
    disclaimer: str


@router.post("/calculate", response_model=CalculateResponse)
def verify_calculation(request: Request, body: CalculateRequest) -> CalculateResponse:
    """Verify deterministic arithmetic without eval/exec/shell execution."""
    service: CalculationService = request.app.state.calculation_service
    outcome = service.verify(
        expression=body.expression,
        variables=body.variables,
        operation=body.operation,
        values=body.values,
        precision=body.precision,
    )
    return CalculateResponse(
        result=outcome.result,
        formula=outcome.formula,
        inputs=outcome.inputs,
        trace=outcome.trace,
        disclaimer=outcome.disclaimer,
    )
