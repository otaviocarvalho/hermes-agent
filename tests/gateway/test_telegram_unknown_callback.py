"""Tests for forwarding unknown inline keyboard callback taps to the agent.

When a callback_data family is not one of the gateway's own (model picker,
exec approval, slash confirm, update prompt), the tap is delivered to the
chat's agent as a synthetic text message ``[button] <callback_data>``
attributed to the tapper.  See TelegramAdapter._forward_unknown_callback.
"""

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Ensure the repo root is importable
# ---------------------------------------------------------------------------
_repo = str(Path(__file__).resolve().parents[2])
if _repo not in sys.path:
    sys.path.insert(0, _repo)


# ---------------------------------------------------------------------------
# Minimal Telegram mock so TelegramAdapter can be imported
# ---------------------------------------------------------------------------
def _ensure_telegram_mock():
    """Wire up the minimal mocks required to import TelegramAdapter."""
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return

    mod = MagicMock()
    mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
    mod.constants.ParseMode.MARKDOWN = "Markdown"
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.constants.ChatType.GROUP = "group"
    mod.constants.ChatType.SUPERGROUP = "supergroup"
    mod.constants.ChatType.CHANNEL = "channel"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})

    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from gateway.platforms.telegram import TelegramAdapter
from gateway.config import PlatformConfig


def _make_adapter(extra=None):
    """Create a TelegramAdapter with mocked internals."""
    config = PlatformConfig(enabled=True, token="test-token", extra=extra or {})
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _make_query(data="vig:atender:lead_1", message_from_user=MagicMock()):
    """Build a callback query mock attached to a bot message."""
    query = AsyncMock()
    query.data = data

    tapper = MagicMock()
    tapper.id = 98765
    tapper.full_name = "Adriana Test"

    bot_msg = MagicMock()
    bot_msg.from_user = message_from_user  # the message sender is the bot
    bot_msg.message_id = 4242
    bot_msg.chat = MagicMock()
    bot_msg.chat.id = -100123
    bot_msg.chat.type = "supergroup"
    bot_msg.chat.title = "Ops"
    bot_msg.message_thread_id = 252910

    query.message = bot_msg
    query.from_user = tapper
    return query


def _make_update(query):
    update = MagicMock()
    update.callback_query = query
    return update


class TestForwardUnknownCallback:
    """Test _handle_callback_query forwarding of unknown callback families."""

    @pytest.mark.asyncio
    async def test_unknown_data_forwards_to_agent(self):
        adapter = _make_adapter()
        query = _make_query(data="vig:atender:lead_49863f7e2e")

        event = MagicMock()
        event.source = MagicMock()
        adapter._build_message_event = MagicMock(return_value=event)
        adapter._enqueue_text_event = MagicMock()

        context = MagicMock()
        await adapter._handle_callback_query(_make_update(query), context)

        adapter._enqueue_text_event.assert_called_once_with(event)
        assert event.text == "[button] vig:atender:lead_49863f7e2e"
        # Attribution: the tapper, not the bot that owns the message.
        assert event.source.user_id == "98765"
        assert event.source.user_name == "Adriana Test"
        query.answer.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_known_families_do_not_forward(self):
        adapter = _make_adapter()
        adapter._enqueue_text_event = MagicMock()
        adapter._is_callback_user_authorized = MagicMock(return_value=False)

        # Model picker family is handled natively.
        query = _make_query(data="mp:1")
        await adapter._handle_callback_query(_make_update(query), MagicMock())
        adapter._enqueue_text_event.assert_not_called()

    @pytest.mark.asyncio
    async def test_kill_switch_disables_forwarding(self):
        adapter = _make_adapter(extra={"forward_unknown_callbacks": False})
        query = _make_query(data="vig:atender:lead_1")

        event = MagicMock()
        adapter._build_message_event = MagicMock(return_value=event)
        adapter._enqueue_text_event = MagicMock()

        await adapter._handle_callback_query(_make_update(query), MagicMock())

        adapter._enqueue_text_event.assert_not_called()
        query.answer.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_inaccessible_message_acks_without_forward(self):
        adapter = _make_adapter()
        # Old messages surface as inaccessible objects without from_user.
        query = _make_query(message_from_user=None)
        adapter._build_message_event = MagicMock()
        adapter._enqueue_text_event = MagicMock()

        await adapter._handle_callback_query(_make_update(query), MagicMock())

        adapter._enqueue_text_event.assert_not_called()
        adapter._build_message_event.assert_not_called()
        query.answer.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_data_is_noop(self):
        adapter = _make_adapter()
        query = AsyncMock()
        query.data = None
        adapter._enqueue_text_event = MagicMock()

        await adapter._handle_callback_query(_make_update(query), MagicMock())

        adapter._enqueue_text_event.assert_not_called()
