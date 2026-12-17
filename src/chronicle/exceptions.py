"""Shared exception types for Chronicle."""


class ChronicleError(RuntimeError):
    """Base class for errors Chronicle reports to the user without a traceback."""


class SessionValidationError(ChronicleError):
    """Raised when a session input bundle is invalid."""


class ModelsMissingError(ChronicleError):
    """Raised when the speech models have not been downloaded yet."""


class StageExecutionError(ChronicleError):
    """Raised when a pipeline step cannot run (bad audio, ffmpeg missing, existing output)."""
