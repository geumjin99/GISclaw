"""The ReAct loop on its own: parsing, repetition, history, input data, observations.

Each case is a reply shape or situation that once cost real runs rounds or
results. No server and no network: a scripted engine drives GISReActAgent.
"""
import os

import pytest

from src.agent.llm_engine import OpenAIEngine
from src.agent.react_agent import GISReActAgent, _parse_action
from src.agent.sandbox import ExecutionResult, PythonSandbox, _split_warnings
from conftest import GEOJSON


class Scripted:
    """Replies in order; records every user message it was sent."""

    supports_segmented_user = False

    def __init__(self, plan):
        self.plan = list(plan)
        self.seen = []

    def generate(self, prompt="", system_prompt=None, user_message=None, **kw):
        self.seen.append(user_message or "")
        text = self.plan.pop(0) if self.plan else \
            'Thought: done\nAction: finish\nArgs: {"summary": "Finished."}'
        return {"text": text}


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "pts.geojson").write_text(GEOJSON)
    return d


def run(plan, data_dir, tmp_path, **kw):
    eng = Scripted(plan)
    agent = GISReActAgent(eng, timeout=30, max_rounds=kw.pop("max_rounds", 12),
                          verbose=False, **kw)
    res = agent.run("test task", str(data_dir), str(tmp_path / "work"))
    return res, eng


# ---- parsing ---------------------------------------------------------------

def test_markdown_labels_parse():
    _, action, args = _parse_action(
        '**Thought:** load\n**Action:** execute\n**Args:** {"code": "print(1)"}')
    assert action == "execute" and args == {"code": "print(1)"}


def test_action_does_not_run_into_next_line():
    # An empty Action line used to be read as a tool called "Args".
    assert _parse_action('Thought: x\nAction:\nArgs: {"code": "print(1)"}')[1] == ""
    assert _parse_action("Thought: (empty response from model)\nAction: \nArgs: {}")[1] == ""


def test_multiline_json_args():
    _, action, args = _parse_action(
        'Thought: x\nAction: execute\nArgs: {\n  "code": "import os\\nprint(1)"\n}')
    assert action == "execute" and args["code"] == "import os\nprint(1)"


def test_broken_execute_is_a_format_error_and_runs_nothing(data_dir, tmp_path):
    marker = tmp_path / "work" / "ran.txt"
    plan = [
        # Unterminated JSON: nothing of it may be executed.
        'Thought: x\nAction: execute\nArgs: {"code": "open(\'ran.txt\', \'w\').write(\'x\')',
        'Thought: done\nAction: finish\nArgs: {"summary": "ok"}',
    ]
    res, eng = run(plan, data_dir, tmp_path)
    assert not marker.exists()
    assert "Format error" in eng.seen[1] and "Nothing was run" in eng.seen[1]


# ---- repetition ------------------------------------------------------------

def test_repeated_failing_code_is_not_called_a_success(data_dir, tmp_path):
    bad = 'Thought: x\nAction: execute\nArgs: {"code": "import os\\nprint(undefined_name)"}'
    res, eng = run([bad, bad], data_dir, tmp_path)
    reply_to_repeat = eng.seen[2]
    assert "CODE DUPLICATE" in reply_to_repeat
    assert "FAILED" in reply_to_repeat
    assert "already ran successfully" not in reply_to_repeat


def test_snippets_sharing_their_first_lines_are_different(data_dir, tmp_path):
    head = "import os\\nimport numpy as np\\nimport pandas as pd\\nimport geopandas as gpd\\nx = 1\\n"
    plan = [f'Thought: s{i}\nAction: execute\nArgs: {{"code": "{head}print({i})"}}' for i in range(5)]
    res, eng = run(plan, data_dir, tmp_path)
    assert not any("System interrupt" in m for m in eng.seen)


# ---- history ---------------------------------------------------------------

def test_data_loading_round_survives_truncation(data_dir, tmp_path):
    plan = [
        "Thought: look\nAction: list_files\nArgs: {}",
        'Thought: load\nAction: load_vector\nArgs: {"path": "dataset/pts.geojson", "var_name": "pts"}',
    ]
    # Long, distinct rounds that push the transcript past the budget.
    plan += [f'Thought: step {i}\nAction: execute\nArgs: {{"code": "print(\'{i}\' * 900)"}}'
             for i in range(12)]
    res, eng = run(plan, data_dir, tmp_path, max_rounds=16, context_chars=12000)
    last = eng.seen[-1]
    assert "earlier steps omitted" in last
    assert "Columns:" in last and "pts" in last        # the load_vector observation is still there
    assert len(last) < 12000 + 2000


# ---- input data ------------------------------------------------------------

def test_writing_into_dataset_is_reported(data_dir, tmp_path):
    plan = [
        'Thought: x\nAction: execute\nArgs: {"code": "open(\'dataset/extra.csv\', \'w\').write(\'a\\\\n\')"}',
        'Thought: done\nAction: finish\nArgs: {"summary": "ok"}',
    ]
    res, eng = run(plan, data_dir, tmp_path)
    assert "changed the input data" in eng.seen[1]
    assert res.input_changes == ["added: extra.csv"]


def test_untouched_dataset_reports_nothing(data_dir, tmp_path):
    plan = ['Thought: x\nAction: execute\nArgs: {"code": "open(\'pred_results/a.csv\', \'w\').write(\'a\\\\n\')"}',
            'Thought: x\nAction: execute\nArgs: {"code": "import os\\nprint(os.listdir(\'dataset\'))"}']
    res, eng = run(plan, data_dir, tmp_path)
    assert "pts.geojson" in eng.seen[2]            # the steps really ran
    assert res.input_changes == []
    assert "changed the input data" not in "".join(eng.seen)


def test_gdal_sidecar_is_not_a_data_change(data_dir, tmp_path):
    plan = ['Thought: x\nAction: execute\nArgs: {"code": "open(\'dataset/pts.geojson.aux.xml\', \'w\').write(\'x\')"}']
    res, eng = run(plan, data_dir, tmp_path)
    assert res.input_changes == []


def test_code_comment_labels_are_left_alone():
    reply = ('**Action:** execute\n**Args:** {"code": "# Thought: keep this comment\\nx = 1"}')
    _, action, args = _parse_action(reply)
    assert action == "execute" and args["code"].startswith("# Thought:")
    fenced = 'Thought: x\nAction: execute\nArgs:\n```python\n# Args: comment\nprint(1)\n```'
    assert _parse_action(fenced)[2]["code"].startswith("# Args: comment")


def test_action_after_thought_on_one_line():
    assert _parse_action('Thought: list them. Action: list_files\nArgs: {}')[1] == "list_files"


# ---- observations ----------------------------------------------------------

def test_vector_preview_has_no_coordinates(data_dir, tmp_path):
    plan = ['Thought: load\nAction: load_vector\nArgs: {"path": "dataset/pts.geojson", "var_name": "pts"}']
    res, eng = run(plan, data_dir, tmp_path)
    obs = eng.seen[1]
    assert "POINT" not in obs
    assert "Geometry types:" in obs and "Point" in obs


def test_warnings_are_shown_separately(tmp_path):
    # In a subprocess: pytest records warnings itself, which the app does not.
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from src.agent.sandbox import PythonSandbox\n"
        "sb = PythonSandbox(work_dir=sys.argv[2], timeout=30)\n"
        "r = sb.execute(\"import warnings\\nwarnings.warn('area in a geographic CRS')\\n"
        "warnings.warn('old', DeprecationWarning)\\nopen('f.txt', 'w').write('x')\\nprint('done')\")\n"
        "print('SUCCESS' if r.success else 'FAIL')\n"
        "print(r.to_observation())\n")
    out = subprocess.run([sys.executable, "-c", script, root, str(tmp_path)],
                         capture_output=True, text=True, timeout=120).stdout
    assert "SUCCESS" in out and "✅ Execution successful" in out
    assert "Warnings:" in out and "UserWarning: area in a geographic CRS" in out
    assert "DeprecationWarning" not in out and "ResourceWarning" not in out
    assert "stderr:" not in out


def test_split_warnings_keeps_real_errors():
    err = ("/x/y.py:3: UserWarning: one\n  warnings.warn('one')\n"
           "/x/y.py:3: UserWarning: one\n  warnings.warn('one')\n"
           "Traceback (most recent call last):\nValueError: boom")
    warns, rest = _split_warnings(err)
    assert warns == ["UserWarning: one"]
    assert "ValueError: boom" in rest and "warnings.warn" not in rest


def test_stdout_budget_and_error_tail():
    r = ExecutionResult(stdout="a" * 3000, stderr="x" * 1000 + "REAL ERROR", success=False)
    obs = r.to_observation()
    assert "a" * 2500 in obs and "(truncated)" in obs
    assert obs.rstrip().endswith("REAL ERROR")


# ---- manual stop trimming --------------------------------------------------

class _Msg:
    def __init__(self, text):
        self.content = text
        self.tool_calls = None


class _Resp:
    def __init__(self, text):
        self.choices = [type("C", (), {"message": _Msg(text), "finish_reason": "stop"})()]
        self.usage = None


def test_manual_stop_only_at_line_start():
    eng = OpenAIEngine(model="gpt-5.4", api_key="test")
    text = ('Thought: print the word\nAction: execute\n'
            'Args: {"code": "print(\'Observation: ok\')"}\nObservation: invented')
    completions = type("Comp", (), {"create": staticmethod(lambda **kw: _Resp(text))})()
    eng.client = type("Cl", (), {"chat": type("Ch", (), {"completions": completions})()})()
    out = eng.generate(prompt="", system_prompt="s", user_message="u",
                       stop=["Observation:"])["text"]
    assert "print('Observation: ok')" in out
    assert "invented" not in out
