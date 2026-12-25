"""Async bridge between core prompt requests and the prompt modal host."""

from __future__ import annotations

import asyncio
from typing import Any

from agent_code.coding_agent import PromptRequest, RuntimeState
from agent_code.llm import ABORT_POLL_S

from ..modals.modal_host import PromptModalHost
from ..prompts import (
    format_prompt_answer,
    parse_prompt_request,
    prompt_answer,
    prompt_answer_display,
    prompt_cancel_answer,
)
from .session_presenter import SessionPresenter


class PromptCoordinator:
    """Answers core ``PromptRequest`` asks through the UI modal and records answers."""

    def __init__(
        self,
        state: RuntimeState,
        modal: PromptModalHost,
        presenter: SessionPresenter,
    ) -> None:
        self._state = state
        self._modal = modal
        self._presenter = presenter
        self._installed = False

    def install(self) -> None:
        """Install this coordinator as the core runtime's prompt asker."""
        self._state.asker = self.ask
        self._installed = True

    def uninstall(self) -> None:
        """Detach the asker when the app shuts down."""
        if self._installed:
            self._state.asker = None
            self._installed = False

    async def ask(self, request: PromptRequest) -> Any:
        """Await the user's answer to ``request``, racing the abort signal."""
        model = parse_prompt_request(request)
        abort_event = self._state.abort_event
        if abort_event.is_set():
            return prompt_cancel_answer(model)

        while self._modal.is_active:
            if abort_event.is_set():
                return prompt_cancel_answer(model)
            try:
                await asyncio.wait_for(self._modal.wait_idle(), timeout=ABORT_POLL_S)
            except asyncio.TimeoutError:
                continue

        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def _resolve(option_index: int) -> None:
            if future.done():
                return
            answer = prompt_answer(model, option_index)
            display = prompt_answer_display(model, option_index)
            future.set_result(answer)
            self._presenter.commit_item(format_prompt_answer(model, display))

        token = self._modal.begin(model, on_resolve=_resolve)
        if token is None:
            return prompt_cancel_answer(model)
        try:
            while not future.done():
                if abort_event.is_set():
                    future.cancel()
                    self._modal.cancel(token)
                    return prompt_cancel_answer(model)
                try:
                    return await asyncio.wait_for(asyncio.shield(future), timeout=ABORT_POLL_S)
                except asyncio.TimeoutError:
                    continue
            return future.result()
        except asyncio.CancelledError:
            if not future.done():
                future.cancel()
            self._modal.cancel(token)
            raise
