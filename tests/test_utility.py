import pytest

from jarvis.tools.utility import CalcError, convert, format_number, safe_eval


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("2+3*4", 14),
        ("(2+3)*4", 20),
        ("2^10", 1024),
        ("10/4", 2.5),
        ("-3+5", 2),
        ("sqrt(16)", 4),
        ("round(pi, 2)", 3.14),
        ("15/100*240", 36),
        ("7 % 3", 1),
        ("6×7", 42),
    ],
)
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "attack",
    [
        "__import__('os').system('echo pwned')",
        "().__class__.__bases__",
        "open('x')",
        "9**9**9",
        "factorial(10000)",
        "lambda: 1",
        "1/0",
        "x + 1",
    ],
)
def test_safe_eval_rejects_code_and_bombs(attack):
    with pytest.raises(CalcError):
        safe_eval(attack)


def test_convert():
    assert convert(10, "km", "mi") == pytest.approx(6.2137, rel=1e-3)
    assert convert(100, "c", "f") == pytest.approx(212)
    assert convert(32, "fahrenheit", "celsius") == pytest.approx(0)
    assert convert(1, "gb", "mb") == pytest.approx(1000)
    with pytest.raises(ValueError):
        convert(1, "kg", "km")
    with pytest.raises(ValueError):
        convert(1, "parsec", "km")


def test_format_number():
    assert format_number(4.0) == "4"
    assert format_number(1 / 3) == "0.3333333333"


async def test_calculate_tool(registry, ctx):
    res = await registry.get("calculate").run({"expression": "2**8"}, ctx)
    assert res.ok and res.data["value"] == 256
    bad = await registry.get("calculate").run({"expression": "import os"}, ctx)
    assert not bad.ok


async def test_get_time_tool(registry, ctx):
    assert (await registry.get("get_time").run({"timezone": "Asia/Kolkata"}, ctx)).ok
    assert not (await registry.get("get_time").run({"timezone": "Mars/Base"}, ctx)).ok
