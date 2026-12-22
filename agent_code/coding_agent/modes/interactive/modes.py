"""Permission-mode presentation metadata shared by the prompt and status chrome."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PermissionModeView:
    """Single source of truth for how a permission mode is shown in the UI."""

    value: str
    label: str
    status_token: str
    prompt_class: str


_MODE_VIEWS: dict[str, PermissionModeView] = {
    "default": PermissionModeView(
        value="default",
        label="default",
        status_token="mode.default",
        prompt_class="mode-default",
    ),
    "plan": PermissionModeView(
        value="plan",
        label="plan",
        status_token="mode.plan",
        prompt_class="mode-plan",
    ),
    "fullAccess": PermissionModeView(
        value="fullAccess",
        label="full access",
        status_token="mode.full",
        prompt_class="mode-full",
    ),
}

_DEFAULT_MODE_VIEW = _MODE_VIEWS["default"]


def permission_mode_view(mode: str) -> PermissionModeView:
    """Return the display metadata for ``mode``, falling back to the default mode."""
    return _MODE_VIEWS.get(mode, _DEFAULT_MODE_VIEW)
