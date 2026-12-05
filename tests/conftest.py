import pytest
from switchboard.storage import DB_ENV_VAR


@pytest.fixture(autouse=True)
def isolated_switchboard_db(monkeypatch, tmp_path):
    """
    Safety net for every test (same pattern as Switchboard's own tests):
    point Switchboard's default call log at a temporary file, so no test
    can ever write into the real ~/.switchboard database.
    """

    monkeypatch.setenv(DB_ENV_VAR, str(tmp_path / "switchboard_test.db"))
