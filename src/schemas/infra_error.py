"""Infrastructure tool error types — change values HERE only."""

from enum import Enum


class InfraErrorType(str, Enum):
    """Wire ``error_type`` / ``code`` for sandbox and transport failures."""

    TRANSPORT_TIMEOUT = "transport_timeout"
    SESSION_UNAVAILABLE = "session_unavailable"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    UNAVAILABLE = "unavailable"
