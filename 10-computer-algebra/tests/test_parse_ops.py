import pytest

from cas import ops
from cas.expr import Fn, Num, Sym, symbols
from cas.parse import ParseError, parse

x, y = symbols("x y")


def test_parse():
    assert parse("3x^2 - 2x + 1") == 3 * x**2 - 2 * x + 1
    assert parse("(x+1)(x-1)") == (x + 1) * (x - 1)
    assert parse("-x^2") == -(x**2)
    assert parse("2^3^2") == 512
    assert parse("xy") == x * y
    assert parse("e^(2x)") == Fn("exp", 2 * x)
    assert parse("0.25x") == x / 4
    for bad in ["x+", "(x", "x $ 2", ""]:
        with pytest.raises(ParseError):
            parse(bad)


def balanced(tex):
    d = 0
    for ch in tex:
        d += ch == "{"
        d -= ch == "}"
        if d < 0:
            return False
    return d == 0 and tex.count(r"\left") == tex.count(r"\right")


@pytest.mark.parametrize("call", [
    lambda: ops.simplify("2x+3x-x^2*x^-1+(x y)^2/x"),
    lambda: ops.derivative("sin(x^2)/x"),
    lambda: ops.factorize("x^6-1"),
    lambda: ops.gcd("x^4-1", "x^3+x^2+x+1"),
    lambda: ops.partial_fractions("(2x+3)/((x-1)^2(x^2+1))"),
    lambda: ops.antiderivative("(x^4+1)/(x^3-x)"),
    lambda: ops.antiderivative("1/(x^3+x+1)"),
    lambda: ops.solve("x^4+x+1=0"),
    lambda: ops.series("exp(sin(x))", "x", "0", 6),
    lambda: ops.system("x^2+y^2=4; xy=1"),
])
def test_ops_produce_balanced_latex(call):
    r = call()
    for tex in [r["input"], r["result"]] + [s["tex"] for s in r["steps"]]:
        assert balanced(tex), tex
    assert r["steps"]
