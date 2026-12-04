"""Protocol-specific request, response, and HTTP path registrations."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

from deepseek_recipe import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    MessagesRequest,
    MessagesResponse,
    ResponsesRequest,
    ResponsesResponse,
)


class ResponseProtocol(str, Enum):
    """The streaming response protocols supported by the conformance runner."""

    CHAT_COMPLETIONS = "chat_completions"
    RESPONSES = "responses"
    MESSAGES = "messages"


@dataclass(frozen=True)
class ProtocolSpec:
    """The Python binding classes and HTTP path for one response protocol."""

    request_type: Any
    response_type: Any
    path: str


PROTOCOL_SPECS = {
    ResponseProtocol.CHAT_COMPLETIONS: ProtocolSpec(
        ChatCompletionRequest, ChatCompletionResponse, "/v1/chat/completions"
    ),
    ResponseProtocol.RESPONSES: ProtocolSpec(
        ResponsesRequest, ResponsesResponse, "/v1/responses"
    ),
    ResponseProtocol.MESSAGES: ProtocolSpec(
        MessagesRequest, MessagesResponse, "/v1/messages"
    ),
}
