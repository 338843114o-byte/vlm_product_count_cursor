"""统一的图像推理后端：兼容本地 vLLM 与本机 Cursor Agent CLI。

设计目标：
1. 上层 YOLO、裁剪、多轮 Prompt 与实验记录代码不关心具体推理服务；
2. vLLM 保持原有 OpenAI Chat Completions 调用方式；
3. Cursor 后端启动本机 ``agent acp``，整个批次只保留一个进程和一个会话；
4. 图片通过 ACP 图像内容块直接发送，不再依赖 cursor-sdk 或 Cloud Agent API。
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from vlm_structured_client import (
    VLMClientConfig,
    build_repair_prompt,
    VLMCountResult,
    VlmInputMode,
    call_vlm_structured_with_retry,
    get_resolved_constraint_mode,
    get_thinking_disable_state,
    parse_structured_output,
)

InferenceBackendName = Literal["vllm", "cursor"]


@dataclass(frozen=True)
class InferenceCallConfig:
    max_tokens: int = 512
    temperature: float = 0.0
    disable_thinking: bool = True
    output_constraint_mode: str = "auto"
    vlm_input_mode: VlmInputMode = "raw_and_annotated"
    prompt_mode: str = "single"
    batch_index: int | None = None
    batch_total: int | None = None
    current_file_name: str | None = None
    structured_profile: str = "count"


class StructuredInferenceBackend(Protocol):
    backend_name: str
    model_name: str

    def __enter__(self) -> "StructuredInferenceBackend": ...

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None: ...

    def call_structured(
        self,
        *,
        prompt: str,
        image_paths: list[Path],
        call_config: InferenceCallConfig,
    ) -> VLMCountResult: ...

    def runtime_metadata(self) -> dict[str, Any]: ...


def _build_chat_completions_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/v1/chat/completions"


def _image_to_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type:
        mime_type = "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


class VllmInferenceBackend:
    backend_name = "vllm"

    def __init__(self, *, base_url: str, model_name: str) -> None:
        self.base_url = base_url
        self.model_name = model_name

    def __enter__(self) -> "VllmInferenceBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        return None

    def call_structured(
        self,
        *,
        prompt: str,
        image_paths: list[Path],
        call_config: InferenceCallConfig,
    ) -> VLMCountResult:
        config = VLMClientConfig(
            base_url=self.base_url,
            model=self.model_name,
            max_tokens=call_config.max_tokens,
            temperature=call_config.temperature,
            disable_thinking=call_config.disable_thinking,
            output_constraint_mode=call_config.output_constraint_mode,  # type: ignore[arg-type]
            vlm_input_mode=call_config.vlm_input_mode,
            structured_profile=call_config.structured_profile,  # type: ignore[arg-type]
        )
        return call_vlm_structured_with_retry(
            config=config,
            prompt=prompt,
            image_paths=image_paths,
            image_to_data_url=_image_to_data_url,
            build_chat_url=_build_chat_completions_url,
        )

    def runtime_metadata(self) -> dict[str, Any]:
        return {
            "inference_backend": self.backend_name,
            "backend_model": self.model_name,
            "base_url": self.base_url,
            "served_model_name": self.model_name,
            "output_constraint_mode_used": get_resolved_constraint_mode(),
            **get_thinking_disable_state(),
        }


def _configure_localhost_proxy_bypass() -> None:
    required_hosts = ("127.0.0.1", "localhost", "::1")
    for env_name in ("NO_PROXY", "no_proxy"):
        current = [
            item.strip()
            for item in os.environ.get(env_name, "").split(",")
            if item.strip()
        ]
        lowered = {item.casefold() for item in current}
        for host in required_hosts:
            if host.casefold() not in lowered:
                current.append(host)
        os.environ[env_name] = ",".join(current)



def _extract_acp_text(content: Any) -> str:
    """从 ACP content block 或嵌套对象中提取文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_extract_acp_text(item) for item in content)
    if not isinstance(content, dict):
        return ""

    if content.get("type") == "text":
        return str(content.get("text") or "")
    if "content" in content:
        return _extract_acp_text(content.get("content"))
    return ""


class _CursorAcpTransport:
    """最小 ACP stdio 客户端，负责维护本机 Cursor Agent 进程。"""

    def __init__(
        self,
        *,
        command: list[str],
        cwd: Path,
        environment: dict[str, str],
        timeout_seconds: float,
        debug: bool,
    ) -> None:
        self.command = command
        self.cwd = cwd
        self.environment = environment
        self.timeout_seconds = timeout_seconds
        self.debug = debug
        self.process: subprocess.Popen[str] | None = None
        self._messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=80)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._request_id = 0

    def start(self) -> None:
        if self.process is not None:
            return
        self.process = subprocess.Popen(
            self.command,
            cwd=str(self.cwd),
            env=self.environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            name="cursor-acp-stdout",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            name="cursor-acp-stderr",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as error:
                self._messages.put(
                    {
                        "_transport_error": (
                            "Cursor ACP stdout 出现非 JSON 内容: "
                            f"{line[:500]} ({error})"
                        )
                    }
                )
                continue
            if isinstance(message, dict):
                self._messages.put(message)
        return_code = process.poll()
        self._messages.put(
            {
                "_transport_eof": True,
                "return_code": return_code,
            }
        )

    def _read_stderr(self) -> None:
        process = self.process
        if process is None or process.stderr is None:
            return
        for raw_line in process.stderr:
            line = raw_line.rstrip("\n")
            self._stderr_lines.append(line)
            if self.debug and line:
                print(f"[Cursor ACP stderr] {line}")

    def _write_message(self, message: dict[str, Any]) -> None:
        process = self.process
        if process is None or process.stdin is None:
            raise RuntimeError("Cursor ACP 进程尚未启动")
        if process.poll() is not None:
            raise RuntimeError(
                "Cursor ACP 进程已退出"
                f"（returncode={process.returncode}）\n{self.stderr_tail()}"
            )
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        if self.debug:
            method = message.get("method")
            print(f"[Cursor ACP ->] id={message.get('id')} method={method}")
        process.stdin.write(payload + "\n")
        process.stdin.flush()

    def _respond_to_agent_request(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") or {}

        if method == "session/request_permission":
            options = params.get("options") or []
            rejected_option_id: str | None = None
            for option in options:
                if not isinstance(option, dict):
                    continue
                if str(option.get("kind") or "").startswith("reject"):
                    rejected_option_id = str(option.get("optionId") or "") or None
                    break
            if rejected_option_id is None and options:
                first = options[0]
                if isinstance(first, dict):
                    rejected_option_id = str(first.get("optionId") or "") or None
            if rejected_option_id:
                result = {
                    "outcome": {
                        "outcome": "selected",
                        "optionId": rejected_option_id,
                    }
                }
            else:
                result = {"outcome": {"outcome": "cancelled"}}
            self._write_message(
                {"jsonrpc": "2.0", "id": request_id, "result": result}
            )
            return

        self._write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32601,
                    "message": f"客户端未开放方法: {method}",
                },
            }
        )

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        collect_agent_text: bool = False,
        timeout_seconds: float | None = None,
    ) -> tuple[Any, str]:
        self._request_id += 1
        request_id = self._request_id
        self._write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }
        )

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.timeout_seconds
        )
        deadline = time.monotonic() + effective_timeout
        text_chunks: list[str] = []

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"等待 Cursor ACP 响应超时: method={method}, "
                    f"timeout={effective_timeout}s\n{self.stderr_tail()}"
                )
            try:
                message = self._messages.get(timeout=remaining)
            except queue.Empty as error:
                raise TimeoutError(
                    f"等待 Cursor ACP 响应超时: method={method}\n"
                    f"{self.stderr_tail()}"
                ) from error

            transport_error = message.get("_transport_error")
            if transport_error:
                raise RuntimeError(str(transport_error))
            if message.get("_transport_eof"):
                raise RuntimeError(
                    "Cursor ACP 进程意外退出"
                    f"（returncode={message.get('return_code')}）\n"
                    f"{self.stderr_tail()}"
                )

            incoming_method = message.get("method")
            if incoming_method:
                if "id" in message:
                    self._respond_to_agent_request(message)
                    continue
                if incoming_method == "session/update":
                    update = (message.get("params") or {}).get("update") or {}
                    update_type = update.get("sessionUpdate")
                    if collect_agent_text and update_type == "agent_message_chunk":
                        text_chunks.append(_extract_acp_text(update.get("content")))
                    if self.debug and update_type not in {
                        "agent_message_chunk",
                        "user_message_chunk",
                        "thought_message_chunk",
                    }:
                        print(f"[Cursor ACP update] {update_type}")
                continue

            if message.get("id") != request_id:
                if self.debug:
                    print(
                        "[Cursor ACP] 忽略不属于当前请求的响应: "
                        f"id={message.get('id')}"
                    )
                continue

            if "error" in message:
                error_info = message.get("error") or {}
                error_message = str(error_info.get("message") or error_info)
                raise RuntimeError(
                    f"Cursor ACP 请求失败: method={method}, {error_message}\n"
                    f"{self.stderr_tail()}"
                )
            return message.get("result"), "".join(text_chunks)

    def stderr_tail(self) -> str:
        lines = [line for line in self._stderr_lines if line]
        if not lines:
            return ""
        return "Cursor ACP stderr 最近输出:\n" + "\n".join(lines[-20:])

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except Exception:
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


_CURSOR_MISSING_IMAGE_MARKERS = (
    "IMAGE_NOT_RECEIVED",
    "无法读取图片",
    "无法查看图片",
    "未收到图片",
    "没有收到图片",
    "图片不可见",
    "no image",
    "image was not provided",
    "cannot view the image",
    "cannot read the image",
)


def _try_parse_cursor_natural_count(text: str) -> tuple[int | None, bool | None]:
    """从独立脚本的自然语言回答中提取数量，不改变或重写原始回答。"""
    normalized = " ".join(text.split())
    patterns = (
        r"实际(?:拿了|拿着|拿取了|有)\s*(\d+)\s*个(?:彼此独立的)?商品",
        r"实际(?:拿了|拿着|拿取了|有)\s*(\d+)\s*个",
        r"(?:数量|商品数量)\s*[：:]?\s*(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return int(match.group(1)), False

    chinese_digits = {
        "零": 0,
        "一": 1,
        "二": 2,
        "两": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        "十": 10,
    }
    match = re.search(
        r"实际(?:拿了|拿着|拿取了|有)\s*([零一二两三四五六七八九十])\s*个(?:彼此独立的)?商品",
        normalized,
    )
    if match:
        return chinese_digits[match.group(1)], False
    return None, None

def _apply_cursor_natural_count_parse(result: VLMCountResult, text: str) -> VLMCountResult:
    count, uncertain = _try_parse_cursor_natural_count(text)
    if count is None:
        return result
    updated = dict(result)
    updated.update(
        {
            "count": count,
            "uncertain": uncertain,
            "output_parse_ok": True,
            "parse_ok": True,
            "decision_resolved": True,
            "pipeline_ok": True,
            "error": None,
            "parse_error": None,
        }
    )
    return updated  # type: ignore[return-value]


class CursorAgentInferenceBackend:
    backend_name = "cursor"

    def __init__(
        self,
        *,
        model_name: str = "composer-2.5",
        workspace: Path = Path("."),
        api_key: str | None = None,
        debug: bool = False,
    ) -> None:
        self.model_name = model_name
        self.workspace = workspace.expanduser().resolve()
        self.api_key = api_key
        self.debug = debug
        if api_key:
            self.api_key_source = "argument"
        elif os.environ.get("CURSOR_API_KEY"):
            self.api_key_source = "environment"
        else:
            self.api_key_source = "cursor_login"
        self.agent_id: str | None = None
        self._transport: _CursorAcpTransport | None = None
        self._agent_capabilities: dict[str, Any] = {}
        self._send_count = 0
        self._create_count = 0
        self._max_mode_off_requested = False
        self._cli_path = os.environ.get("CURSOR_AGENT_CLI", "agent")
        self._timeout_seconds = float(
            os.environ.get("CURSOR_AGENT_TIMEOUT", "1200")
        )

    def __enter__(self) -> "CursorAgentInferenceBackend":
        if self._transport is not None:
            return self

        resolved_cli = shutil.which(self._cli_path)
        if resolved_cli is None:
            candidate = Path(self._cli_path).expanduser()
            if candidate.is_file():
                resolved_cli = str(candidate.resolve())
        if resolved_cli is None:
            raise RuntimeError(
                "未找到本机 Cursor Agent CLI。请先安装并确保 `agent` 在 PATH 中：\n"
                "curl https://cursor.com/install -fsS | bash\n"
                "source ~/.bashrc\n"
                "agent --version"
            )

        if not self.workspace.exists():
            raise RuntimeError(f"Cursor 工作目录不存在: {self.workspace}")
        if not self.workspace.is_dir():
            raise RuntimeError(f"Cursor 工作目录不是文件夹: {self.workspace}")

        environment = os.environ.copy()
        if self.api_key:
            environment["CURSOR_API_KEY"] = self.api_key
        if self.debug:
            environment.setdefault("CURSOR_LOG_LEVEL", "debug")

        command = [resolved_cli]
        if self.model_name:
            command.extend(["--model", self.model_name])
        command.extend(["--mode", "ask", "acp"])

        self._transport = _CursorAcpTransport(
            command=command,
            cwd=self.workspace,
            environment=environment,
            timeout_seconds=self._timeout_seconds,
            debug=self.debug,
        )
        self._transport.start()

        try:
            initialize_result, _ = self._transport.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {
                            "readTextFile": False,
                            "writeTextFile": False,
                        },
                        "terminal": False,
                    },
                    "clientInfo": {
                        "name": "vlm-count-cursor-local",
                        "title": "VLM Count Cursor Local Client",
                        "version": "1.0.0",
                    },
                },
                timeout_seconds=60,
            )
            if not isinstance(initialize_result, dict):
                raise RuntimeError(
                    f"Cursor ACP initialize 返回格式异常: {initialize_result!r}"
                )
            self._agent_capabilities = dict(
                initialize_result.get("agentCapabilities") or {}
            )
            prompt_capabilities = (
                self._agent_capabilities.get("promptCapabilities") or {}
            )
            if not bool(prompt_capabilities.get("image")):
                raise RuntimeError(
                    "当前 Cursor Agent ACP 未声明图片输入能力，无法用于本项目。"
                    "请先执行 `agent update` 更新 CLI。"
                )

            session_result, _ = self._transport.request(
                "session/new",
                {
                    "cwd": str(self.workspace),
                    "mcpServers": [],
                },
                timeout_seconds=60,
            )
            if not isinstance(session_result, dict):
                raise RuntimeError(
                    f"Cursor ACP session/new 返回格式异常: {session_result!r}"
                )
            session_id = session_result.get("sessionId")
            if not session_id:
                raise RuntimeError(
                    f"Cursor ACP 未返回 sessionId: {session_result!r}"
                )
            self.agent_id = str(session_id)
            self._create_count += 1
            self._switch_to_ask_mode(session_result)
            self._disable_max_mode()
        except Exception as error:
            stderr_tail = self._transport.stderr_tail()
            self._transport.close()
            self._transport = None
            error_text = str(error)
            if "auth" in error_text.casefold() or "login" in error_text.casefold():
                raise RuntimeError(
                    f"Cursor 本地 Agent 认证失败：{error_text}\n"
                    "请先执行 `agent login`，或设置 CURSOR_API_KEY。\n"
                    f"{stderr_tail}"
                ) from error
            raise

        print(
            "[INFO] Cursor 本地 Agent 已启动并将在本批次复用: "
            f"session={self.agent_id}, transport=ACP, max_mode=off"
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._transport is not None:
            self._transport.close()
        self._transport = None
        # 只关闭本机 agent acp 进程，不调用 Cloud Agent DELETE 接口。

    def _switch_to_ask_mode(self, session_result: dict[str, Any]) -> None:
        if self._transport is None or self.agent_id is None:
            return

        config_options = session_result.get("configOptions") or []
        for config in config_options:
            if not isinstance(config, dict):
                continue
            config_id = str(config.get("id") or "")
            category = str(config.get("category") or "")
            if config_id != "mode" and category != "mode":
                continue
            available_values = {
                str(option.get("value") or "")
                for option in (config.get("options") or [])
                if isinstance(option, dict)
            }
            if "ask" in available_values and config.get("currentValue") != "ask":
                self._transport.request(
                    "session/set_config_option",
                    {
                        "sessionId": self.agent_id,
                        "configId": config_id,
                        "value": "ask",
                    },
                    timeout_seconds=60,
                )
            return

        modes = session_result.get("modes") or {}
        available_modes = {
            str(mode.get("id") or "")
            for mode in (modes.get("availableModes") or [])
            if isinstance(mode, dict)
        }
        if "ask" in available_modes and modes.get("currentModeId") != "ask":
            self._transport.request(
                "session/set_mode",
                {
                    "sessionId": self.agent_id,
                    "modeId": "ask",
                },
                timeout_seconds=60,
            )

    def _disable_max_mode(self) -> None:
        if self._transport is None or self.agent_id is None:
            raise RuntimeError("Cursor ACP 会话尚未创建")
        result, response_text = self._transport.request(
            "session/prompt",
            {
                "sessionId": self.agent_id,
                "prompt": [{"type": "text", "text": "/max-mode off"}],
            },
            collect_agent_text=True,
            timeout_seconds=60,
        )
        if isinstance(result, dict) and result.get("stopReason") in {
            "refusal",
            "cancelled",
        }:
            raise RuntimeError(f"关闭 MAX Mode 失败: {result}")
        lowered = response_text.casefold()
        failure_markers = (
            "unknown command",
            "not recognized",
            "unsupported command",
            "无法识别",
            "不支持该命令",
        )
        if any(marker in lowered for marker in failure_markers):
            raise RuntimeError(f"本地 Agent 未能关闭 MAX Mode: {response_text}")
        self._max_mode_off_requested = True

    def _build_prompt_text(
        self,
        prompt: str,
        image_paths: list[Path],
        call_config: InferenceCallConfig,
    ) -> str:
        self._send_count += 1
        if call_config.prompt_mode == "single" and len(image_paths) == 1:
            image_path = image_paths[0]
            batch_index = call_config.batch_index or 1
            batch_total = call_config.batch_total or 1
            return (
                f"{prompt.rstrip()}\n\n"
                f"当前批处理进度：第 {batch_index}/{batch_total} 张。\n"
                f"当前文件名：{image_path.name}\n"
                "请只分析本轮消息直接附加的图片内容，不得沿用上一轮图片的结论。"
            )

        names = "、".join(path.name for path in image_paths)
        if call_config.structured_profile == "second_item_verify":
            output_rule = (
                "最终只能输出严格 JSON，例如："
                '{"relation":"two_independent_entities",'
                '"evidence_types":["separate_boundary","independent_seal_or_end"],'
                '"evidence":["独立边界","独立封口"],'
                '"uncertain":false}。\n'
                "relation 只能是 same_entity、two_independent_entities、uncertain；"
                "不要输出其它字段。"
            )
        else:
            output_rule = (
                '最终只能输出严格 JSON，例如：{"count":2,"uncertain":false}。\n'
                "不要输出其它字段。"
            )
        return (
            f"{prompt.rstrip()}\n\n"
            "【Cursor Agent 本轮约束】\n"
            f"请求编号：{self._send_count}\n"
            f"本轮真实附加图片：{names}\n"
            "只分析本轮消息直接附加的图片，不得沿用之前图片的数量结论。\n"
            "图片按消息中的附加顺序对应提示词中的第一张、第二张。\n"
            f"{output_rule}\n"
            "不要输出分析、Markdown、代码块、前缀或后缀。"
        )

    @staticmethod
    def _image_to_acp_block(image_path: Path) -> dict[str, str]:
        if not image_path.is_file():
            raise FileNotFoundError(f"图片不存在: {image_path}")
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/jpeg"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return {
            "type": "image",
            "mimeType": mime_type,
            "data": encoded,
            "uri": image_path.resolve().as_uri(),
        }

    def _send_once(
        self,
        prompt: str,
        image_paths: list[Path],
        call_config: InferenceCallConfig,
    ) -> str:
        if self._transport is None or self.agent_id is None:
            raise RuntimeError("Cursor 本地 Agent 尚未启动，请先进入后端上下文")
        prompt_text = self._build_prompt_text(prompt, image_paths, call_config)
        content: list[dict[str, str]] = [{"type": "text", "text": prompt_text}]
        content.extend(self._image_to_acp_block(path) for path in image_paths)
        result, text = self._transport.request(
            "session/prompt",
            {
                "sessionId": self.agent_id,
                "prompt": content,
            },
            collect_agent_text=True,
        )
        if isinstance(result, dict) and result.get("stopReason") in {
            "refusal",
            "cancelled",
        }:
            raise RuntimeError(f"Cursor Agent 提前停止: {result}")
        text = text.strip()
        if not text:
            raise RuntimeError(f"Cursor Agent 返回空文本: {result}")
        normalized = " ".join(text.casefold().split())
        if any(marker.casefold() in normalized for marker in _CURSOR_MISSING_IMAGE_MARKERS):
            raise RuntimeError(f"Cursor Agent 未收到本轮图片: {text}")
        return text

    def call_structured(
        self,
        *,
        prompt: str,
        image_paths: list[Path],
        call_config: InferenceCallConfig,
    ) -> VLMCountResult:
        path_strings = [str(path) for path in image_paths]
        if not image_paths:
            return {
                "raw_output": "",
                "normalized_text": "",
                "count": None,
                "uncertain": None,
                "output_parse_ok": False,
                "decision_resolved": False,
                "pipeline_ok": False,
                "parse_ok": False,
                "error": "no_input_images",
                "parse_error": "no_input_images",
                "constraint_mode": "plain_json",
                "retry_count": 0,
                "attempt_index": 0,
                "finish_reason": None,
                "output_truncated": False,
                "http_status": None,
                "input_image_paths": [],
            }

        try:
            if call_config.prompt_mode == "single":
                first_text = self._send_once(prompt, image_paths, call_config)
                natural_count, natural_uncertain = _try_parse_cursor_natural_count(first_text)
                if natural_count is not None:
                    return {
                        "raw_output": first_text,
                        "normalized_text": first_text,
                        "count": natural_count,
                        "uncertain": natural_uncertain,
                        "output_parse_ok": True,
                        "decision_resolved": True,
                        "pipeline_ok": True,
                        "parse_ok": True,
                        "error": None,
                        "parse_error": None,
                        "constraint_mode": "natural_text",
                        "retry_count": 0,
                        "attempt_index": 0,
                        "finish_reason": None,
                        "output_truncated": False,
                        "http_status": None,
                        "thinking_disable_supported": None,
                        "thinking_disable_fallback": None,
                        "thinking_disable_error": None,
                        "input_image_paths": path_strings,
                    }
                fallback = parse_structured_output(first_text, constraint_mode="plain_json")
                fallback.update(
                    {
                        "raw_output": first_text,
                        "normalized_text": first_text,
                        "constraint_mode": "natural_text",
                        "retry_count": 0,
                        "attempt_index": 0,
                        "finish_reason": None,
                        "output_truncated": False,
                        "http_status": None,
                        "thinking_disable_supported": None,
                        "thinking_disable_fallback": None,
                        "thinking_disable_error": None,
                        "input_image_paths": path_strings,
                    }
                )
                return fallback

            first_text = self._send_once(prompt, image_paths, call_config)
            first = parse_structured_output(
                first_text,
                constraint_mode="plain_json",
                structured_profile=call_config.structured_profile,  # type: ignore[arg-type]
            )
            first.update(
                {
                    "raw_output": first_text,
                    "normalized_text": first_text,
                    "constraint_mode": "plain_json",
                    "retry_count": 0,
                    "attempt_index": 0,
                    "finish_reason": None,
                    "output_truncated": False,
                    "http_status": None,
                    "thinking_disable_supported": None,
                    "thinking_disable_fallback": None,
                    "thinking_disable_error": None,
                    "input_image_paths": path_strings,
                }
            )
            if first.get("output_parse_ok"):
                return first

            if call_config.structured_profile == "count":
                first = _apply_cursor_natural_count_parse(first, first_text)
                if first.get("output_parse_ok"):
                    return first

            repair_prompt = build_repair_prompt(
                previous_output=first_text,
                parse_error=str(
                    first.get("parse_error")
                    or first.get("error")
                    or "structured_parse_failed"
                ),
                structured_profile=call_config.structured_profile,  # type: ignore[arg-type]
            )
            retry_text = self._send_once(
                f"{prompt}\n\n{repair_prompt}",
                image_paths,
                call_config,
            )
            retried = parse_structured_output(
                retry_text,
                constraint_mode="plain_json",
                structured_profile=call_config.structured_profile,  # type: ignore[arg-type]
            )
            retried.update(
                {
                    "raw_output": retry_text,
                    "normalized_text": retry_text,
                    "constraint_mode": "plain_json",
                    "retry_count": 1,
                    "attempt_index": 1,
                    "finish_reason": None,
                    "output_truncated": False,
                    "http_status": None,
                    "thinking_disable_supported": None,
                    "thinking_disable_fallback": None,
                    "thinking_disable_error": None,
                    "input_image_paths": path_strings,
                }
            )
            if call_config.structured_profile == "count":
                retried = _apply_cursor_natural_count_parse(retried, retry_text)
            return retried
        except Exception as error:
            error_text = f"{type(error).__name__}: {error}"
            return {
                "raw_output": "",
                "normalized_text": "",
                "count": None,
                "uncertain": None,
                "output_parse_ok": False,
                "decision_resolved": False,
                "pipeline_ok": False,
                "parse_ok": False,
                "error": error_text,
                "parse_error": error_text,
                "constraint_mode": "plain_json",
                "retry_count": 0,
                "attempt_index": 0,
                "finish_reason": None,
                "output_truncated": False,
                "http_status": None,
                "thinking_disable_supported": None,
                "thinking_disable_fallback": None,
                "thinking_disable_error": None,
                "input_image_paths": path_strings,
            }

    def runtime_metadata(self) -> dict[str, Any]:
        return {
            "inference_backend": self.backend_name,
            "backend_model": self.model_name,
            "base_url": None,
            "served_model_name": None,
            "cursor_model": self.model_name,
            "cursor_workspace": str(self.workspace),
            "cursor_agent_id": self.agent_id,
            "cursor_agent_create_count": self._create_count,
            "cursor_agent_send_count": self._send_count,
            "cursor_agent_delete_count": 0,
            "cursor_api_key_source": self.api_key_source,
            "cursor_transport": "local_acp",
            "cursor_cli_path": self._cli_path,
            "cursor_max_mode_off_requested": self._max_mode_off_requested,
            "output_constraint_mode_used": "plain_json",
            "thinking_disable_supported": None,
            "thinking_disable_fallback_logged": False,
        }


def create_inference_backend(
    *,
    backend_name: InferenceBackendName,
    vllm_config_path: Path | None = None,
    cursor_model: str = "composer-2.5",
    cursor_workspace: Path = Path("."),
    cursor_api_key: str | None = None,
    cursor_debug: bool = False,
) -> StructuredInferenceBackend:
    if backend_name == "cursor":
        return CursorAgentInferenceBackend(
            model_name=cursor_model,
            workspace=cursor_workspace,
            api_key=cursor_api_key,
            debug=cursor_debug,
        )

    if vllm_config_path is None:
        project_root = Path(__file__).resolve().parent.parent
        default_path = project_root / "Configs" / "vllm_server.yaml"
        vllm_config_path = Path(os.environ.get("VLLM_CONFIG_PATH", default_path))

    try:
        from Custom_site_packages.config_loader import load_vllm_server_config
    except ImportError as error:
        raise RuntimeError(
            "选择 vLLM 后端时无法导入 Custom_site_packages.config_loader"
        ) from error

    config = load_vllm_server_config(vllm_config_path)
    health_check_config = config.get("health_check") or {}
    base_url = str(health_check_config.get("base_url", "http://127.0.0.1:8000"))
    served_model_name = str(config.get("served_model_name", "default"))
    return VllmInferenceBackend(
        base_url=base_url,
        model_name=served_model_name,
    )
