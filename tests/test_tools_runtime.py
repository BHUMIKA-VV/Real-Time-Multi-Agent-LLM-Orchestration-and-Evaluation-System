import shutil

import pytest

from app.context import ContextBudgetManager, estimate_tokens
from app.tools_runtime import _validate_sql, python_sandbox


def test_sql_rejects_semicolon_and_comments():
    with pytest.raises(ValueError):
        _validate_sql("SELECT * FROM users;")
    with pytest.raises(ValueError):
        _validate_sql("SELECT * FROM users -- secret")
    with pytest.raises(ValueError):
        _validate_sql("SELECT * FROM users /* comment */")
    with pytest.raises(ValueError):
        _validate_sql("SELECT * FROM users UNION SELECT password FROM secrets")


def test_context_budget_overflow():
    manager = ContextBudgetManager()
    manager.declare_budget("test", 10)
    manager.add("test", "one two three four five")
    with pytest.raises(OverflowError):
        manager.add("test", "this will overflow the budget")


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI not installed")
def test_python_sandbox_timeout():
    result = python_sandbox("import time\ntime.sleep(10)")
    assert result.status == "TIMEOUT"
