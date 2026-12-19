"""Chainlit 頁面操作"""

from playwright.sync_api import Page, expect

THINKING = "原寶正在努力思考中"


class ChatPage:
    """以使用者看得到的文字操作聊天頁面"""

    def __init__(self, page: Page, url: str):
        self.page = page
        page.goto(url)
        expect(page.get_by_text("哈囉！我是原寶")).to_be_visible(timeout=30_000)

    def topic_button(self, name: str):
        return self.page.get_by_role("button", name=name, exact=True)

    def select_topic(self, name: str) -> None:
        self.topic_button(name).click()
        expect(self.page.get_by_text(f"(已選擇主題: {name})")).to_be_visible()

    def ask(self, question: str) -> None:
        self.page.locator("#chat-input").fill(question)
        self.page.locator("#chat-submit").click()
