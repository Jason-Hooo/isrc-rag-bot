"""以假的外部服務操作真正的 Chainlit 頁面"""

import pytest
from playwright.sync_api import expect

from tests.e2e.pages import THINKING, ChatPage
from tests.fakes import ISSUES_TEXT, SCHOLARSHIP_TEXT

SOURCE = "[1] 參考資料"
ERROR = "抱歉，原寶剛剛遇到了一點問題"


@pytest.fixture
def chat(page, offline_url):
    return ChatPage(page, offline_url)


def test_welcome_shows_both_topics(chat):
    expect(chat.topic_button("校園資源")).to_be_visible()
    expect(chat.topic_button("原民議題")).to_be_visible()


@pytest.mark.parametrize("topic", ["校園資源", "原民議題"])
def test_buttons_disappear_after_selecting_topic(chat, topic):
    chat.select_topic(topic)

    expect(chat.topic_button("校園資源")).to_have_count(0)
    expect(chat.topic_button("原民議題")).to_have_count(0)


@pytest.mark.parametrize(
    ("topic", "question", "answer", "source"),
    [
        ("校園資源", "獎學金有哪些？", "有一項測試用獎學金。", SCHOLARSHIP_TEXT),
        ("原民議題", "說個故事", "這是一個測試故事。", ISSUES_TEXT),
    ],
)
def test_answer_links_to_source_text(chat, topic, question, answer, source):
    chat.select_topic(topic)
    chat.ask(question)

    expect(chat.page.get_by_text(answer)).to_be_visible()
    expect(chat.page.get_by_text("資訊來源：")).to_be_visible()
    chat.page.get_by_role("link", name=SOURCE).click()
    expect(chat.page.get_by_text(source)).to_be_visible()


def test_follow_up_turns_are_logged(chat, new_logs):
    chat.select_topic("校園資源")
    chat.ask("獎學金有哪些？")
    expect(chat.page.get_by_text("資訊來源：")).to_be_visible()
    chat.ask("哈囉")
    expect(chat.page.get_by_text("你好呀！")).to_be_visible()

    for _ in range(50):
        if len(new_logs()) == 2:
            break
        chat.page.wait_for_timeout(100)
    first, second = new_logs()
    assert first["conversation_id"] == second["conversation_id"]
    assert [first["turn_index"], second["turn_index"]] == [1, 2]
    assert [first["question"], second["question"]] == ["獎學金有哪些？", "哈囉"]
    assert first["answer"].startswith("有一項測試用獎學金。")
    assert first["sources"] == [SCHOLARSHIP_TEXT]
    assert second["answer"] == "你好呀！"
    assert second["sources"] == []


def test_question_without_topic_shows_reminder(chat, new_logs):
    chat.ask("獎學金有哪些？")

    expect(chat.page.get_by_text("請先點選上方的按鈕選擇你要查詢的主題喔！")).to_be_visible()
    assert new_logs() == []


def test_greeting_has_no_sources(chat):
    chat.select_topic("校園資源")
    chat.ask("哈囉")

    expect(chat.page.get_by_text("你好呀！")).to_be_visible()
    expect(chat.page.locator("#stop-button")).to_have_count(0)
    expect(chat.page.get_by_text("資訊來源：")).to_have_count(0)


def test_service_failure_shows_error_and_allows_retry(chat, new_logs):
    chat.select_topic("校園資源")
    chat.ask("壞掉")

    expect(chat.page.get_by_text(ERROR)).to_be_visible()
    expect(chat.page.get_by_text(THINKING)).to_have_count(0)
    assert new_logs() == []

    chat.ask("哈囉")
    expect(chat.page.get_by_text("你好呀！")).to_be_visible()


def test_interrupted_answer_keeps_partial_text(chat):
    chat.select_topic("校園資源")
    chat.ask("講到一半")

    expect(chat.page.get_by_text(ERROR)).to_be_visible()
    expect(chat.page.get_by_text("這是前半段")).to_be_visible()
