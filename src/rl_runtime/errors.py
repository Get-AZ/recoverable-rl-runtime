from __future__ import annotations


class RuntimeSDKError(Exception):
    """Base exception for SDK and runtime errors."""


class InfraError(RuntimeSDKError):
    """Transient worker/transport failure (timeout, worker crash, connection drop).

    Retryable by runtime orchestration; must NOT be recorded as a task loss or bad policy action.
    """

    def __init__(self, message: str, *, retryable: bool = True, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.__cause__ = cause


class CheckpointError(RuntimeSDKError):
    """Corrupt payload, checksum mismatch, or incompatible checkpoint schema version.

    Fail-loud error so training/evaluation never silently resumes from corrupted or stale state.
    """


class InvalidObservationError(RuntimeSDKError):
    """Environment emitted a malformed or contract-violating observation/step output."""