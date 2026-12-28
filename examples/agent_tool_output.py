"""Experimental: compress a coding agent's tool output before it goes back into the agent's context.

Tool outputs are kept in whole lines, with their indentation. This use has not been tested on held-out
repositories or end to end yet.

    python examples/agent_tool_output.py
"""
from tamis import compress

LOG = "\n".join(
    [f"tests/test_parser.py::test_case_{i} PASSED" for i in range(1, 40)]
    + ["tests/test_parser.py::test_dates FAILED",
       "",
       "=================================== FAILURES ===================================",
       "__________________________________ test_dates __________________________________",
       "    def test_dates():",
       ">       assert parse_date('2026-02-30') is None",
       "E       ValueError: day is out of range for month",
       "",
       "src/parser.py:88: in parse_date",
       "    return datetime.date(year, month, day)",
       "=========================== short test summary info ============================",
       "FAILED tests/test_parser.py::test_dates - ValueError: day is out of range for month",
       "1 failed, 39 passed in 2.31s"]
)

task = "Fix the failing test in parser.py"
out = compress(task, [{"text": LOG, "tool": "bash"}], ratio=4)
print(out)
print(f"\n({out.full_tokens} -> {out.kept_tokens} tokens)")
