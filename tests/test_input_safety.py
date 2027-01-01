from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fundrisk.blackstone.inputs import load_portfolio

HEADER = "issuer,face,cds_bp,recovery\n"


@pytest.mark.parametrize("text", [
    "", "issuer,face\nA,1\n", HEADER,
    HEADER + "A,-5,100,0.5\n", HEADER + "A,0,100,0.5\n", HEADER + "A,,100,0.5\n",
    HEADER + "A,100,inf,0.5\n", HEADER + "A,100,abc,0.5\n", HEADER + "A,100,100,1.5\n",
    HEADER + "A,100,,0.5\n", HEADER + "A,x,100,1,0.5\n", HEADER + "A,1,100,0.5\n" * 1001, HEADER + "A" * 1_000_001,
])
def test_bad_files_are_refused(tmp_path, text):
    file = tmp_path / "p.csv"
    file.write_text(text)
    with pytest.raises(ValueError):
        load_portfolio(file)


def test_binary_urls_and_folders_are_refused(tmp_path):
    file = tmp_path / "p.csv.gz"
    file.write_bytes(bytes(range(256)) * 10)
    for path in (file, tmp_path, "https://example.com/p.csv"):
        with pytest.raises(ValueError):
            load_portfolio(path)


def test_error_does_not_repeat_file_content(tmp_path):
    file = tmp_path / "p.csv"
    file.write_text(HEADER + "A,private-note,100,0.5\n")
    with pytest.raises(ValueError, match="line 2") as error:
        load_portfolio(file)
    assert "private-note" not in str(error.value)


@pytest.mark.parametrize("end", ["min", "max"])
@pytest.mark.parametrize("year", [2021, 2022])
def test_app_handles_every_slider_at_its_limit(end, year):
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=60).run()
    app.radio[0].set_value(year)
    for slider in app.slider:
        slider.set_value(getattr(slider, end))
    app.run()
    assert not app.exception
    assert not any("nan" in str(m.value) or "inf" in str(m.value) for m in app.metric)
