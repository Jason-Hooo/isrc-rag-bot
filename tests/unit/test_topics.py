"""主題定義"""

import os.path

import pytest

from src.rag.topics import ISSUES, RESOURCES, TOPICS, get_topic


@pytest.mark.parametrize("topic", TOPICS, ids=lambda t: t.key)
def test_get_topic_returns_matching_topic(topic):
    assert get_topic(topic.key) is topic


def test_unknown_topic_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        get_topic("unknown")


def test_prompts_share_persona_but_differ_in_routing():
    shared = os.path.commonprefix([RESOURCES.system_prompt, ISSUES.system_prompt])

    assert "原寶" in shared
    assert RESOURCES.system_prompt != ISSUES.system_prompt
    for topic in TOPICS:
        assert topic.system_prompt.endswith(topic.routing_prompt)


def test_resources_tool_description_lists_every_category():
    assert len(RESOURCES.categories) == 5
    for category in RESOURCES.categories:
        assert category in RESOURCES.tool_description


def test_issues_has_no_categories():
    assert ISSUES.categories == ()
