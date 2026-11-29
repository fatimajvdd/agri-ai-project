"""Smoke test: runs every page's render() against a fake Streamlit so that coding errors in the UI are caught
without a browser. (Real rendering still needs `streamlit run app.py`.)"""
import contextlib
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd


class Dummy:
    def __getattr__(self, n):
        return Dummy()
    def __call__(self, *a, **k):
        return Dummy()
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def __iter__(self):
        return iter([])


class Col(Dummy):
    """A column/tab: widget calls are delegated to the fake module so return values behave like real widgets."""
    def __init__(self, st):
        object.__setattr__(self, "_st", st)

    def __getattr__(self, n):
        return getattr(self._st, n)


class FakeSt(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {}
        self.press = set()
        self.calls = []
        self.errors = []

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append(name)
            if name in ("error", "exception"):
                self.errors.append(a)
            return Dummy()
        return f

    def cache_resource(self, *a, **k):
        import functools
        deco = functools.lru_cache(maxsize=None)
        return deco(a[0]) if a and callable(a[0]) else deco
    cache_data = cache_resource

    def columns(self, spec, **k):
        return [Col(self) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def tabs(self, labels):
        return [Col(self) for _ in labels]

    def selectbox(self, label, options=(), index=0, **k):
        options = list(options)
        return options[index] if options else None

    def multiselect(self, label, options=(), default=None, **k):
        return list(default or [])

    def number_input(self, label, min_value=None, max_value=None, value=0, step=None, **k):
        return value

    def slider(self, label, min_value=0, max_value=1, value=None, step=None, **k):
        return value if value is not None else min_value

    def checkbox(self, label, value=False, **k):
        return value

    def text_input(self, label, value="", **k):
        return value

    def data_editor(self, df, **k):
        return df

    def button(self, label, **k):
        return label in self.press

    def form_submit_button(self, label, **k):
        return label in self.press

    def form(self, *a, **k):
        return contextlib.nullcontext()

    def expander(self, *a, **k):
        return contextlib.nullcontext()

    def spinner(self, *a, **k):
        return contextlib.nullcontext()

    def stop(self):
        raise RuntimeError("st.stop called")


fake = FakeSt()
sys.modules["streamlit"] = fake
from views import dashboard, advisor, planner, insights   # noqa: E402


class TestPagesRun(unittest.TestCase):
    def setUp(self):
        fake.errors.clear(); fake.press.clear(); fake.session_state.clear()

    def test_dashboard(self):
        dashboard.render(); self.assertIn("markdown", fake.calls); self.assertEqual(fake.errors, [])

    def test_insights(self):
        insights.render(); self.assertEqual(fake.errors, [])

    def test_advisor_without_submit(self):
        advisor.render()

    def test_advisor_submit_empty_does_not_crash(self):
        fake.press.add("🩺 Get advice"); advisor.render()

    def test_planner_without_button(self):
        planner.render()

    def test_planner_generate(self):
        fake.press.add("🌱 Generate plan"); planner.render()
        plan = fake.session_state["plan"]
        self.assertTrue(plan["ok"], plan.get("errors")); self.assertEqual(fake.errors, [])

    def test_plan_figures(self):
        from integration import plan_crops
        from utils.ui import load_or_stop
        d, rb = load_or_stop()
        r = plan_crops(d, rb, "Lahore", "Rabi", 10, ["Wheat", "Potato"], {}, {"Wheat": 10, "Potato": 10})
        self.assertTrue(r["ok"], r.get("errors"))
        self.assertEqual(set(planner.plan_figures(r)), {"allocation", "production", "methods", "convergence"})
        planner.show_plan(r)
        planner.show_plan({"ok": False, "errors": ["x"], "warnings": []})


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestAdvisorExamplesAndHtml(unittest.TestCase):
    def test_example_button_runs_advice(self):
        fake.session_state.clear(); fake.errors.clear(); fake.press.clear()
        fake.press.add("🌾 Wheat yellow rust")
        advisor.render()
        self.assertEqual(fake.errors, [])
        self.assertNotIn("adv_auto", fake.session_state)       # flag consumed -> advice was produced

    def test_html_blocks_have_no_blank_lines_or_code_indent(self):
        # Markdown turns blank lines / 4-space indents into code blocks, which would show raw HTML.
        from utils import ui
        blocks = [ui.WHEAT_SCENE, ui.stat_tile("x", "a", 1, "b"), ui.nav_card("x", "t", "p")]
        for b in blocks:
            self.assertNotIn("\n", b)
        self.assertTrue(ui.WHEAT_SCENE.startswith("<svg") and ui.WHEAT_SCENE.endswith("</svg>"))
