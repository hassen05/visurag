"""Safe deterministic arithmetic verification (no eval, exec, or arbitrary code)."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from visurag.domain.errors import ValidationError

StructuredOperation = Literal[
    "sum",
    "difference",
    "product",
    "ratio",
    "percentage_change",
    "average",
    "min",
    "max",
]

CALCULATION_DISCLAIMER = (
    "Arithmetic verification validates calculations on the supplied numeric values only; "
    "it does not verify that those values were accurately extracted from a chart or document."
)

_MAX_EXPRESSION_LENGTH = 256
_MAX_AST_NODES = 64
_MAX_AST_DEPTH = 12
_MAX_ABS_EXPONENT = 20.0
_MAX_POWER_BASE = 1e6

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_abs(args: list[float]) -> float:
    if len(args) != 1:
        raise ValidationError("abs() expects exactly 1 numeric argument.")
    return abs(args[0])


def _safe_round(args: list[float]) -> float:
    if len(args) == 1:
        return float(round(args[0]))
    if len(args) == 2:
        digits = int(args[1])
        if digits < -10 or digits > 12:
            raise ValidationError("round() digits must be between -10 and 12.")
        return float(round(args[0], digits))
    raise ValidationError("round() expects 1 or 2 numeric arguments.")


def _safe_min(args: list[float]) -> float:
    if not args:
        raise ValidationError("min() expects at least 1 numeric argument.")
    return min(args)


def _safe_max(args: list[float]) -> float:
    if not args:
        raise ValidationError("max() expects at least 1 numeric argument.")
    return max(args)


def _safe_sum(args: list[float]) -> float:
    if not args:
        raise ValidationError("sum() expects at least 1 numeric argument.")
    return float(sum(args))


_ALLOWED_FUNCTIONS: dict[str, Callable[[list[float]], float]] = {
    "abs": _safe_abs,
    "round": _safe_round,
    "min": _safe_min,
    "max": _safe_max,
    "sum": _safe_sum,
}


@dataclass(frozen=True)
class CalculationResult:
    """Verified arithmetic result with explicit formula, inputs, trace, and disclaimer."""

    result: float
    formula: str
    inputs: dict[str, float] | list[float]
    trace: list[str]
    disclaimer: str = CALCULATION_DISCLAIMER


def _validate_finite(value: float, label: str = "Value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be a finite number.")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValidationError(f"{label} must be a finite number (NaN/Inf not allowed).")
    return as_float


def _check_ast_limits(tree: ast.AST) -> None:
    node_count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValidationError("Expression is too complex.")
        if depth > _MAX_AST_DEPTH:
            raise ValidationError("Expression nesting depth exceeds allowed limit.")
        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1)

    walk(tree, 0)


def _eval_node(node: ast.AST, variables: Mapping[str, float], trace: list[str]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables, trace)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValidationError("Only numeric literals are allowed in arithmetic expressions.")
        return _validate_finite(float(node.value), "Literal")

    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise ValidationError("Identifiers starting with '_' are not allowed.")
        if node.id not in variables:
            raise ValidationError(f"Unknown variable '{node.id}'.")
        return variables[node.id]

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValidationError("Unsupported unary operator.")
        operand = _eval_node(node.operand, variables, trace)
        value = _validate_finite(op_fn(operand), "Intermediate result")
        return value

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        op_fn = _BINARY_OPS.get(op_type)
        if op_fn is None:
            raise ValidationError("Unsupported binary operator (allowed: +, -, *, /, **).")
        left = _eval_node(node.left, variables, trace)
        right = _eval_node(node.right, variables, trace)

        if op_type is ast.Div and right == 0.0:
            raise ValidationError("Division by zero is not allowed.")
        if op_type is ast.Pow:
            if abs(right) > _MAX_ABS_EXPONENT or abs(left) > _MAX_POWER_BASE:
                raise ValidationError("Exponentiation operands exceed safe bounds.")
            if left < 0.0 and not right.is_integer():
                raise ValidationError("Fractional exponent of a negative base is not supported.")

        value = _validate_finite(op_fn(left, right), "Intermediate result")
        symbol = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.Pow: "**",
        }[op_type]
        trace.append(f"{left:g} {symbol} {right:g} = {value:g}")
        return value

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValidationError("Only direct calls to approved math functions are allowed.")
        func_name = node.func.id
        fn = _ALLOWED_FUNCTIONS.get(func_name)
        if fn is None:
            allowed = ", ".join(sorted(_ALLOWED_FUNCTIONS))
            raise ValidationError(f"Function '{func_name}' is not allowed (allowed: {allowed}).")
        args = [_eval_node(arg, variables, trace) for arg in node.args]
        value = _validate_finite(fn(args), f"{func_name}() result")
        arg_str = ", ".join(f"{a:g}" for a in args)
        trace.append(f"{func_name}({arg_str}) = {value:g}")
        return value

    raise ValidationError(f"Disallowed syntax element '{type(node).__name__}' in expression.")


def evaluate_safe_expression(
    expression: str,
    *,
    variables: Mapping[str, float] | None = None,
    precision: int | None = None,
) -> CalculationResult:
    """Safely evaluate a constrained arithmetic expression using an AST allowlist."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValidationError("Expression must not be empty.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise ValidationError(
            f"Expression length exceeds maximum of {_MAX_EXPRESSION_LENGTH} characters."
        )

    clean_vars: dict[str, float] = {}
    if variables:
        for name, raw_val in variables.items():
            if not name.isidentifier() or name.startswith("_") or name in _ALLOWED_FUNCTIONS:
                raise ValidationError(f"Invalid variable name '{name}'.")
            clean_vars[name] = _validate_finite(raw_val, f"Variable '{name}'")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValidationError("Invalid arithmetic expression syntax.") from exc

    _check_ast_limits(parsed)
    trace: list[str] = []
    if clean_vars:
        assignments = ", ".join(f"{k}={v:g}" for k, v in sorted(clean_vars.items()))
        trace.append(f"Inputs: {assignments}")

    result = _eval_node(parsed, clean_vars, trace)
    if precision is not None:
        if precision < 0 or precision > 12:
            raise ValidationError("precision must be between 0 and 12.")
        rounded = round(result, precision)
        if rounded != result:
            trace.append(f"round({result:g}, {precision}) = {rounded:g}")
        result = rounded

    return CalculationResult(
        result=result,
        formula=cleaned,
        inputs=clean_vars,
        trace=trace,
    )


def evaluate_structured_operation(
    operation: StructuredOperation,
    values: Sequence[float],
    *,
    precision: int | None = None,
) -> CalculationResult:
    """Execute an approved structured numeric operation with an explicit calculation trace."""
    if not values:
        raise ValidationError("values must contain at least one number.")
    nums = [_validate_finite(v, f"values[{idx}]") for idx, v in enumerate(values)]

    if operation == "sum":
        result = float(sum(nums))
        formula = " + ".join(f"{n:g}" for n in nums)
    elif operation == "difference":
        if len(nums) != 2:
            raise ValidationError("'difference' requires exactly 2 values [a, b] (a - b).")
        result = nums[0] - nums[1]
        formula = f"{nums[0]:g} - {nums[1]:g}"
    elif operation == "product":
        result = 1.0
        for n in nums:
            result *= n
        formula = " * ".join(f"{n:g}" for n in nums)
    elif operation == "ratio":
        if len(nums) != 2:
            raise ValidationError("'ratio' requires exactly 2 values [numerator, denominator].")
        if nums[1] == 0.0:
            raise ValidationError("Division by zero in 'ratio' operation.")
        result = nums[0] / nums[1]
        formula = f"{nums[0]:g} / {nums[1]:g}"
    elif operation == "percentage_change":
        if len(nums) != 2:
            raise ValidationError("'percentage_change' requires exactly 2 values [old, new].")
        if nums[0] == 0.0:
            raise ValidationError(
                "Cannot compute percentage_change when the baseline (old) value is 0."
            )
        result = ((nums[1] - nums[0]) / nums[0]) * 100.0
        formula = f"(({nums[1]:g} - {nums[0]:g}) / {nums[0]:g}) * 100"
    elif operation == "average":
        result = float(sum(nums)) / len(nums)
        formula = f"sum({', '.join(f'{n:g}' for n in nums)}) / {len(nums)}"
    elif operation == "min":
        result = min(nums)
        formula = f"min({', '.join(f'{n:g}' for n in nums)})"
    elif operation == "max":
        result = max(nums)
        formula = f"max({', '.join(f'{n:g}' for n in nums)})"
    else:
        raise ValidationError(f"Unsupported operation '{operation}'.")

    result = _validate_finite(result, "Result")
    trace = [f"{formula} = {result:g}"]

    if precision is not None:
        if precision < 0 or precision > 12:
            raise ValidationError("precision must be between 0 and 12.")
        rounded = round(result, precision)
        if rounded != result:
            trace.append(f"round({result:g}, {precision}) = {rounded:g}")
        result = rounded

    return CalculationResult(
        result=result,
        formula=formula,
        inputs=nums,
        trace=trace,
    )
