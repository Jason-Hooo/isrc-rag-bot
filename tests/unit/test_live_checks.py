"""live 測試的安全檢查"""

from unittest.mock import Mock, sentinel

import pytest

from tests.live_checks import REQUIRED_ENV, LiveCheckError, prepare_live_env

ENV = {**{name: f"value-{name}" for name in REQUIRED_ENV}, "E2E_GOOGLE_WORKSHEET_NAME": "test-worksheet"}


@pytest.fixture
def open_worksheet():
    return Mock(return_value=sentinel.worksheet)


@pytest.fixture
def count_points():
    return Mock(return_value=3)


def test_app_writes_to_test_worksheet(open_worksheet, count_points):
    child_env, worksheet = prepare_live_env(ENV, open_worksheet, count_points)

    assert child_env == {**{name: ENV[name] for name in REQUIRED_ENV}, "GOOGLE_WORKSHEET_NAME": "test-worksheet"}
    assert worksheet is sentinel.worksheet
    open_worksheet.assert_called_once_with(ENV, "test-worksheet")


@pytest.mark.parametrize("name", [*REQUIRED_ENV, "E2E_GOOGLE_WORKSHEET_NAME"])
def test_missing_setting_stops_before_connecting(open_worksheet, count_points, name):
    with pytest.raises(LiveCheckError, match=name):
        prepare_live_env({**ENV, name: ""}, open_worksheet, count_points)

    open_worksheet.assert_not_called()
    count_points.assert_not_called()


def test_production_worksheet_is_rejected(open_worksheet, count_points):
    env = {**ENV, "E2E_GOOGLE_WORKSHEET_NAME": ENV["GOOGLE_WORKSHEET_NAME"]}

    with pytest.raises(LiveCheckError, match="不可和"):
        prepare_live_env(env, open_worksheet, count_points)
    open_worksheet.assert_not_called()


def test_unavailable_worksheet_is_rejected(open_worksheet, count_points):
    open_worksheet.side_effect = RuntimeError("not found")

    with pytest.raises(LiveCheckError, match="test-worksheet"):
        prepare_live_env(ENV, open_worksheet, count_points)


def test_empty_collection_is_rejected(open_worksheet, count_points):
    count_points.return_value = 0

    with pytest.raises(LiveCheckError, match="觸發匯入"):
        prepare_live_env(ENV, open_worksheet, count_points)
