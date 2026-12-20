"""Google Sheets 對話紀錄"""

import datetime
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from src import sheets_logger

ENTRY = {
    "conversation_id": "conversation",
    "turn_index": 2,
    "question": "問題",
    "answer": "回答",
    "sources": ["來源一", "來源二"],
}


@pytest.fixture
def google(monkeypatch, tmp_path):
    """以假物件取代 Google 驗證與 gspread，金鑰檔預設存在。"""
    key_file = tmp_path / "credentials.json"
    key_file.write_text("{}")
    fake = SimpleNamespace(key_file=key_file, credentials=Mock(), auth=Mock(), gspread=Mock())
    fake.auth.default.return_value = (sentinel.default_credentials, "project")
    monkeypatch.setattr(sheets_logger, "_GOOGLE_APPLICATION_CREDENTIALS", str(key_file))
    monkeypatch.setattr(sheets_logger, "_SHEET_NAME", "測試紀錄")
    monkeypatch.setattr(sheets_logger, "_WORKSHEET_NAME", "測試工作表")
    monkeypatch.setattr(sheets_logger, "Credentials", fake.credentials)
    monkeypatch.setattr(sheets_logger, "google", SimpleNamespace(auth=fake.auth))
    monkeypatch.setattr(sheets_logger, "gspread", fake.gspread)
    return fake


@pytest.mark.parametrize("name", ["_SHEET_NAME", "_WORKSHEET_NAME"])
def test_missing_setting_skips_logging(google, monkeypatch, name):
    monkeypatch.setattr(sheets_logger, name, None)

    sheets_logger.log_to_sheet(**ENTRY)

    google.gspread.authorize.assert_not_called()


def test_existing_key_file_is_used(google):
    sheets_logger.log_to_sheet(**ENTRY)

    google.credentials.from_service_account_file.assert_called_once_with(
        str(google.key_file), scopes=sheets_logger._SCOPES
    )
    google.gspread.authorize.assert_called_once_with(
        google.credentials.from_service_account_file.return_value
    )


def test_missing_key_file_uses_default_credentials(google):
    google.key_file.unlink()

    sheets_logger.log_to_sheet(**ENTRY)

    google.gspread.authorize.assert_called_once_with(sentinel.default_credentials)


def test_unset_key_path_uses_default_credentials(google, monkeypatch):
    monkeypatch.setattr(sheets_logger, "_GOOGLE_APPLICATION_CREDENTIALS", None)

    sheets_logger.log_to_sheet(**ENTRY)

    google.auth.default.assert_called_once_with(scopes=sheets_logger._SCOPES)
    google.gspread.authorize.assert_called_once_with(sentinel.default_credentials)


def test_row_is_appended_in_taipei_time(google, monkeypatch):
    utc = datetime.datetime(2026, 1, 1, 20, 30, 5, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(
        sheets_logger,
        "datetime",
        SimpleNamespace(
            timezone=datetime.timezone,
            timedelta=datetime.timedelta,
            datetime=SimpleNamespace(now=lambda tz: utc.astimezone(tz)),
        ),
    )

    sheets_logger.log_to_sheet(**ENTRY)

    client = google.gspread.authorize.return_value
    client.open.assert_called_once_with("測試紀錄")
    client.open.return_value.worksheet.assert_called_once_with("測試工作表")
    client.open.return_value.worksheet.return_value.append_row.assert_called_once_with(
        ["2026-01-02 04:30:05", "conversation", 2, "問題", "回答", "來源一\n\n---\n\n來源二"]
    )


def test_authorization_failure_is_not_raised(google):
    google.gspread.authorize.side_effect = RuntimeError("boom")

    sheets_logger.log_to_sheet(**ENTRY)


def test_write_failure_is_not_raised(google):
    client = google.gspread.authorize.return_value
    client.open.side_effect = RuntimeError("boom")

    sheets_logger.log_to_sheet(**ENTRY)

    client.open.assert_called_once()
