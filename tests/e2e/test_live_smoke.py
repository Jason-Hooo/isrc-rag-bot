"""連線真實服務的 smoke test，需加上 --live 才會執行"""

import pytest
from playwright.sync_api import Page, expect

from tests.e2e.pages import ChatPage

REPLY_TIMEOUT = 120_000
NO_REPLY = "未產生任何回覆。"


def wait_for_rows(page: Page, worksheet, start: int, count: int) -> list[list[str]]:
    """等待測試用工作表新增指定筆數的紀錄，間隔 2 秒以免超過 API 配額。"""
    for _ in range(REPLY_TIMEOUT // 2_000):
        rows = worksheet.get_all_values()[start:]
        if len(rows) >= count:
            return rows
        page.wait_for_timeout(2_000)
    pytest.fail(f"測試用工作表沒有新增 {count} 筆紀錄", pytrace=False)


@pytest.mark.parametrize(
    ("topic", "questions"),
    [
        ("校園資源", ["原住民族學生有哪些獎助學金可以申請？", "那申請時需要準備哪些資料？"]),
        ("原民議題", ["可以說一個原住民族同學的小故事嗎？"]),
    ],
    ids=["resources", "issues"],
)
def test_topic_answers_with_sources(live_app, page, topic, questions):
    start = len(live_app.worksheet.get_all_values())
    chat = ChatPage(page, live_app.url)
    chat.select_topic(topic)

    for turn, question in enumerate(questions, start=1):
        chat.ask(question)
        if turn == 1:
            expect(page.get_by_text("資訊來源：")).to_be_visible(timeout=REPLY_TIMEOUT)
        rows = wait_for_rows(page, live_app.worksheet, start, turn)

        _, _, turn_index, logged_question, answer, sources = rows[turn - 1][:6]
        assert (turn_index, logged_question) == (str(turn), question)
        assert answer.strip() and answer != NO_REPLY
        if turn == 1:
            assert sources.strip()

    assert len(rows) == len(questions)
    assert len({row[1] for row in rows}) == 1
