"""Agent 工具呼叫、串流與多輪記憶"""

import asyncio

import pytest

from src.rag.topics import ISSUES, RESOURCES
from tests.fakes import (
    ISSUES_TEXT,
    SCHOLARSHIP,
    SCHOLARSHIP_TEXT,
    ScriptedLLM,
    Search,
    create_fake_service,
)

SCRIPT = {
    "獎學金有哪些？": Search("有一項測試用獎學金。", (SCHOLARSHIP,)),
    "說個故事": Search("這是一個故事。"),
    "哈囉": "你好呀！",
    "再見": "下次見！",
    "壞掉": RuntimeError("llm failed"),
}


@pytest.fixture
def llm():
    return ScriptedLLM(SCRIPT)


@pytest.fixture
def service(index, llm):
    return create_fake_service(index, llm)


async def ask(session, question):
    """讀完一輪串流，並等 Context 結束執行後才返回，以便接著問下一輪。"""
    stream, meta = session.stream_chat(question)
    tokens = [token async for token in stream if token]
    async with asyncio.timeout(5):
        while session.ctx.is_running:
            await asyncio.sleep(0)
    return tokens, [node.get_content() for node in meta["source_nodes"]]


def contents(messages):
    return [m.content for m in messages]


async def test_knowledge_question_streams_answer_with_sources(service):
    session = service.new_session("resources")
    statuses = []

    async def record(message):
        statuses.append(message)

    session.status_callback = record
    tokens, sources = await ask(session, "獎學金有哪些？")

    assert len(tokens) > 1
    assert "".join(tokens) == "有一項測試用獎學金。"
    assert sources == [SCHOLARSHIP_TEXT]
    assert statuses == [f"正在搜尋相關資訊類別：{SCHOLARSHIP}...", "成功找到相關資料！正在整理回覆..."]


async def test_greeting_does_not_search(service, llm):
    tokens, sources = await ask(service.new_session("resources"), "哈囉")

    assert "".join(tokens) == "你好呀！"
    assert sources == []
    assert len(llm.calls) == 1


async def test_each_topic_uses_its_prompt_and_documents(service, llm):
    _, sources = await ask(service.new_session("issues"), "說個故事")
    assert sources == [ISSUES_TEXT]
    assert llm.calls[-1][0].content == ISSUES.system_prompt

    await ask(service.new_session("resources"), "哈囉")
    assert llm.calls[-1][0].content == RESOURCES.system_prompt


async def test_second_turn_includes_history(service, llm):
    session = service.new_session("resources")
    await ask(session, "獎學金有哪些？")
    _, sources = await ask(session, "再見")

    history = contents(llm.calls[-1])
    assert "獎學金有哪些？" in history
    assert "有一項測試用獎學金。" in history
    assert history[-1] == "再見"
    assert sources == []


async def test_reset_clears_history(service, llm):
    session = service.new_session("resources")
    await ask(session, "哈囉")
    session.reset()
    await ask(session, "再見")

    assert contents(llm.calls[-1]) == [RESOURCES.system_prompt, "再見"]


async def test_sessions_do_not_share_history(service, llm):
    await ask(service.new_session("resources"), "哈囉")
    await ask(service.new_session("resources"), "再見")

    assert contents(llm.calls[-1]) == [RESOURCES.system_prompt, "再見"]


async def test_llm_error_is_raised(service):
    stream, _ = service.new_session("resources").stream_chat("壞掉")

    with pytest.raises(Exception, match="llm failed"):
        async for _ in stream:
            pass


async def test_session_recovers_after_llm_error(service, llm):
    session = service.new_session("resources")
    await ask(session, "哈囉")
    with pytest.raises(Exception, match="llm failed"):
        await ask(session, "壞掉")

    tokens, _ = await ask(session, "再見")

    assert "".join(tokens) == "下次見！"
    assert "哈囉" in contents(llm.calls[-1])
