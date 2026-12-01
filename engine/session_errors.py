"""Errors shared by the session runtime and its serving interfaces."""


class SessionLimitError(RuntimeError):
    """All resident conversation slots are in use."""


class SessionBusyError(RuntimeError):
    """The requested conversation already has a turn in flight."""
