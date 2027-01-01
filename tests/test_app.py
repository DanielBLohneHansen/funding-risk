from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_runs_and_reacts():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.metric[0].value == "97.0"
    app.slider[0].set_value(100).run()
    assert not app.exception
