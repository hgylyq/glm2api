from __future__ import annotations

import argparse
import json
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def build_chunks(
    include_role_chunk: bool,
    include_usage_chunk: bool,
    split_content: bool,
    reasoning_first: bool,
) -> list[str]:
    chunk_id = "chatcmpl_fixture"
    content = "你好！"
    chunks: list[dict[str, object]] = []

    if include_role_chunk:
        chunks.append(
            {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "glm-5.1-think",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )

    if reasoning_first:
        chunks.append(
            {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "glm-5.1-think",
                "choices": [{"index": 0, "delta": {"reasoning_content": "先思考一下。"}, "finish_reason": None}],
            }
        )

    if split_content:
        for text in ["你", "好", "！"]:
            chunks.append(
                {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "glm-5.1-think",
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                }
            )
    else:
        delta = {"content": content}
        if not include_role_chunk:
            delta = {"role": "assistant", "content": content}
        chunks.append(
            {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "glm-5.1-think",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    chunks.append(
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "glm-5.1-think",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )

    if include_usage_chunk:
        chunks.append(
            {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "glm-5.1-think",
                "choices": [],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            }
        )

    return [f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n" for chunk in chunks] + [
        "data: [DONE]\n\n"
    ]


class MockHandler(BaseHTTPRequestHandler):
    server_version = "mock-openai/0.1"
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length:
            _ = self.rfile.read(length)

        body = self.server.render_body()  # type: ignore[attr-defined]
        use_chunked = self.server.use_chunked  # type: ignore[attr-defined]

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        if use_chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
        self.end_headers()

        if use_chunked:
            for part in body:
                payload = part.encode("utf-8")
                self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
                self.wfile.write(payload)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        else:
            for part in body:
                self.wfile.write(part.encode("utf-8"))
                self.wfile.flush()
            self.close_connection = True

    def log_message(self, format: str, *args) -> None:
        return


class MockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_class, body: list[str], use_chunked: bool) -> None:
        super().__init__(server_address, handler_class)
        self._body = body
        self.use_chunked = use_chunked

    def render_body(self) -> list[str]:
        return list(self._body)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--role-first", action="store_true")
    parser.add_argument("--no-usage", action="store_true")
    parser.add_argument("--split-content", action="store_true")
    parser.add_argument("--reasoning-first", action="store_true")
    args = parser.parse_args()

    body = build_chunks(
        include_role_chunk=args.role_first,
        include_usage_chunk=not args.no_usage,
        split_content=args.split_content,
        reasoning_first=args.reasoning_first,
    )
    server = MockServer((args.host, args.port), MockHandler, body=body, use_chunked=args.chunked)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
