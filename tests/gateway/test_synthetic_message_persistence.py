"""Regression tests for synthetic gateway/context messages leaking into transcripts."""

from gateway.run import _filter_persistable_agent_messages


SYSTEM_NOTE = (
    "[System note: Your previous turn was interrupted before you could "
    "process the last tool result(s). The conversation history contains "
    "tool outputs you haven't responded to yet. Please finish processing "
    "those results and summarize what was accomplished, then address the "
    "user's new message below.]\n\nWhat did I ask now?"
)

RESUME_NOTE = (
    "[System note: Your previous turn in this session was interrupted by "
    "a gateway restart. The conversation history below is intact. If it "
    "contains unfinished tool result(s), process them first and summarize "
    "what was accomplished, then address the user's new message below.]\n\nKeep going"
)

TODO_SNAPSHOT = (
    "[Your active task list was preserved across context compression]\n"
    "- [>] stop. Stop active optimizer gracefully (in_progress)"
)


class TestSyntheticMessagePersistence:
    def test_filters_gateway_control_notes_before_transcript_persistence(self):
        messages = [
            {"role": "user", "content": SYSTEM_NOTE},
            {"role": "assistant", "content": "stale task answer"},
            {"role": "user", "content": RESUME_NOTE},
            {"role": "assistant", "content": "resume answer"},
            {"role": "user", "content": TODO_SNAPSHOT},
            {"role": "assistant", "content": "todo replay answer"},
            {"role": "user", "content": "This is the actual user message"},
            {"role": "assistant", "content": "Actual answer"},
        ]

        filtered = _filter_persistable_agent_messages(messages)

        assert filtered == [
            {"role": "user", "content": "What did I ask now?"},
            {"role": "assistant", "content": "stale task answer"},
            {"role": "user", "content": "Keep going"},
            {"role": "assistant", "content": "resume answer"},
            {"role": "assistant", "content": "todo replay answer"},
            {"role": "user", "content": "This is the actual user message"},
            {"role": "assistant", "content": "Actual answer"},
        ]

    def test_keeps_real_user_messages_that_merely_mention_system_notes(self):
        messages = [
            {
                "role": "user",
                "content": "Why did you show me the phrase [System note: yesterday?",
            },
        ]

        assert _filter_persistable_agent_messages(messages) == messages
