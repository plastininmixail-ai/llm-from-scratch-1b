"""
Инструмент calculator (А2).

Основа: safe_eval из inference/code_agent_v3.py (AST-whitelist).
Переносим ЛОГИКУ, не регулярки. Никакого выбора инструмента по тексту -
выбор делает модель.
"""
import ast
import math
import operator
from typing import Any, Dict

from .registry import ToolResult

# Разрешённые операторы
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Разрешённые имена
_ALLOWED_NAMES = {
    "pi": math.pi, "e": math.e, "tau": math.tau,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
    "log2": math.log2, "exp": math.exp, "sin": math.sin,
    "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "abs": abs, "round": round, "pow": pow, "min": min, "max": max,
    "sum": sum, "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial, "gcd": math.gcd,
    "degrees": math.degrees, "radians": math.radians,
    "hypot": math.hypot, "fabs": math.fabs, "trunc": math.trunc,
    "prod": math.prod, "comb": math.comb, "perm": math.perm,
}

# Лимит степени, чтобы не было 2**1000000 (DoS)
_MAX_POW_EXPONENT = 1024


class _Evaluator(ast.NodeVisitor):
    def __init__(self):
        self._names = {}

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float, complex)):
            return node.value
        if isinstance(node.value, bool):
            raise ValueError("bool не поддерживается")
        raise ValueError(f"недопустимая константа: {node.value!r}")

    def visit_BinOp(self, node):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"запрещённая операция: {type(node.op).__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if op is operator.pow:
            if isinstance(right, (int, float)) and abs(right) > _MAX_POW_EXPONENT:
                raise ValueError(
                    f"показатель степени слишком велик (>{_MAX_POW_EXPONENT})")
            if isinstance(left, (int, float)) and abs(left) > 1e6:
                raise ValueError("основание степени слишком велико")
        if op is operator.truediv and right == 0:
            raise ZeroDivisionError("деление на ноль")
        return op(left, right)

    def visit_UnaryOp(self, node):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"запрещённая операция: {type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_Name(self, node):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        raise ValueError(f"недопустимое имя: {node.id}")

    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name):
            raise ValueError("допустимы только вызовы разрешённых функций")
        fname = node.func.id
        if fname not in _ALLOWED_NAMES:
            raise ValueError(f"недопустимая функция: {fname}")
        args = [self.visit(a) for a in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}
        fn = _ALLOWED_NAMES[fname]
        if fname in ("factorial", "comb", "perm"):
            for a in args:
                if not isinstance(a, int) or a < 0 or a > 10000:
                    raise ValueError("аргумент должен быть целым 0..10000")
        return fn(*args, **kwargs)

    def visit_List(self, node):
        return [self.visit(e) for e in node.elts]

    def visit_Tuple(self, node):
        return tuple(self.visit(e) for e in node.elts)

    def visit_Compare(self, node):
        ops = {ast.Eq: operator.eq, ast.NotEq: operator.ne,
               ast.Lt: operator.lt, ast.LtE: operator.le,
               ast.Gt: operator.gt, ast.GtE: operator.ge}
        left = self.visit(node.left)
        for cmp_op, right_node in zip(node.ops, node.comparators):
            fn = ops.get(type(cmp_op))
            if fn is None:
                raise ValueError("запрещённое сравнение")
            right = self.visit(right_node)
            if not fn(left, right):
                return False
            left = right
        return True

    def visit_IfExp(self, node):
        return self.visit(node.body) if self.visit(node.test) \
            else self.visit(node.orelse)

    def generic_visit(self, node):
        raise ValueError(f"запрещённая конструкция: {type(node).__name__}")


def safe_eval(expression: str) -> float:
    """
    Безопасное вычисление арифметического выражения.
    Бросает исключение при любой неподдерживаемой конструкции.
    """
    if not isinstance(expression, str):
        raise TypeError("expression должен быть строкой")
    expr = expression.strip()
    if not expr:
        raise ValueError("пустое выражение")
    if len(expr) > 500:
        raise ValueError("выражение слишком длинное (лимит 500 символов)")
    tree = ast.parse(expr, mode="eval")
    return _Evaluator().visit(tree)


CALCULATOR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "expression": {
            "type": "string",
            # Подробное правило про радианы живёт ЗДЕСЬ, в описании
            # параметра, а не в описании инструмента: у Qwen3 8B длинное
            # описание ИНСТРУМЕНТА с примерами вызовов ломает native
            # function calling (модель пишет вызов инструмента текстом).
            # В описании параметра native calling не ломается.
            "description": (
                "Арифметическое выражение для вычисления. "
                "Допустимы: числа, + - * / // % **, скобки, "
                "функции sqrt, log, log10, log2, exp, sin, cos, tan, "
                "asin, acos, atan, atan2, abs, round, floor, ceil, "
                "factorial, gcd, min, max, sum, prod, comb, perm, "
                "hypot, trunc, fabs, pow, "
                "а также константы и функции перевода углов: "
                "pi, e, tau, radians, degrees.\n"
                "ЕДИНИЦА УГЛА ПО УМОЛЧАНИЮ: если в вопросе единица угла "
                "НЕ указана, считай, что это ГРАДУСЫ (в бытовой речи "
                "«тангенс 15» означает тангенс 15 градусов). Тогда "
                "используй radians(): tan(radians(15)), cos(radians(50)), "
                "sin(radians(90)). Радианы - ТОЛЬКО если в вопросе прямо "
                "сказано «радиан»/«в радианах» или угол записан через pi "
                "(cos(pi/3), sin(pi/6)).\n"
                "ВАЖНО ПРО ТРИГОНОМЕТРИЮ: sin/cos/tan принимают "
                "АРГУМЕНТ В РАДИАНАХ (как в Python math), поэтому градусы "
                "всегда переводи через radians(). "
                "Примеры: косинус 60 градусов -> cos(radians(60)); "
                "синус 30 градусов -> sin(radians(30)); "
                "тангенс 45 градусов -> tan(radians(45)).\n"
                "ОБРАТНЫЕ функции asin/acos/atan возвращают результат "
                "ТОЖЕ В РАДИАНАХ. Если ответ нужен в градусах, "
                "переведи через degrees(): "
                "градусы = degrees(asin(0.5)).\n"
                "Если угол дан в радианах, используй его напрямую: cos(1) "
                "= косинус одного радиана."),
        },
    },
    "required": ["expression"],
    "additionalProperties": False,
}


def calculator(expression: str) -> ToolResult:
    """Вычислить арифметическое выражение."""
    try:
        value = safe_eval(expression)
    except ZeroDivisionError as e:
        return ToolResult(ok=False, error=str(e))
    except Exception as e:
        return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return ToolResult(ok=True, result=str(value))
