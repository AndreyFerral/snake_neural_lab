from __future__ import annotations

import argparse
import select
import socket
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

# Пытаемся импортировать быстрый упаковщик JSON
try:
    import orjson
    def json_encode(data: Any) -> bytes:
        return orjson.dumps(data)
except ImportError:
    def json_encode(data: Any) -> bytes:
        return json.dumps(data, ensure_ascii=False).encode("utf-8")

from .config import SLOW_API_MS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_ROOT = PROJECT_ROOT / "frontend"
RUNTIME_DIR = PROJECT_ROOT / ".runtime"
PID_PATH = RUNTIME_DIR / ".web_backend.pid"

_STATIC_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}
_STATIC_FILE_CACHE: dict[Path, tuple[int, int, str, bytes]] = {}
_STATIC_CACHE_LOCK = threading.Lock()

def log_perf(event: str, elapsed_ms: float, **fields: Any) -> None:
    return

def reset_session_perf_log() -> None:
    return


class SnakeRequestHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    
    # Оптимизация буферизации сокетов для сокращения числа системных вызовов
    wbufsize = 65536
    rbufsize = 65536
    timeout = 5  # Защита от зависших потоков

    def __init__(self, *args: Any, directory: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, directory=directory or str(STATIC_ROOT), **kwargs)

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return

    @property
    def backend(self) -> Any:
        return self.server.backend  # type: ignore[attr-defined]

    # Кэширование статических ресурсов при отправке заголовков
    def end_headers(self) -> None:
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        super().end_headers()

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        started_at = time.perf_counter()
        
        encoded = json_encode(payload)
        
        # Оптимизация: send_response_only не тратит ресурсы на генерацию даты и имени сервера
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        
        try:
            self.wfile.write(encoded)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return
        
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if elapsed_ms >= SLOW_API_MS:
            log_perf("slow_send_json", elapsed_ms, status=int(status), bytes=len(encoded))

    def _send_json_bytes(self, encoded: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response_only(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            return

    def _handle_frame_stream(self) -> None:
        """Server-Sent Events стрим кадров игрового поля без HTTP-поллинга и таймаут-фризов."""
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.send_response_only(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        last_seq = -1
        last_sent_at = time.monotonic()
        try:
            initial_bytes = self.backend.frame_json_bytes()
            last_seq = int(getattr(self.backend, "_frame_seq", 0))
            self.wfile.write(b"data: " + initial_bytes + b"\n\n")
            self.wfile.flush()

            while not self.backend.stop_event.is_set():
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0.0)
                    if readable and not self.connection.recv(1, socket.MSG_PEEK):
                        break
                except (OSError, ValueError):
                    break

                next_seq, frame_bytes = self.backend.wait_next_frame_bytes(last_seq, timeout=0.25)
                if self.backend.stop_event.is_set():
                    break
                if frame_bytes is not None and next_seq > last_seq:
                    last_seq = next_seq
                    last_sent_at = time.monotonic()
                    self.wfile.write(b"data: " + frame_bytes + b"\n\n")
                    self.wfile.flush()
                elif (time.monotonic() - last_sent_at) >= 4.0:
                    last_sent_at = time.monotonic()
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
            return

    def _try_serve_cached_static(self, url_path: str) -> bool:
        rel_path = "index.html" if url_path == "/" else url_path.lstrip("/")
        if not rel_path or ".." in rel_path or "/" in rel_path or "\\" in rel_path:
            return False
        ext = Path(rel_path).suffix.lower()
        content_type = _STATIC_CONTENT_TYPES.get(ext)
        if content_type is None:
            return False

        root = Path(self.directory).resolve()
        file_path = (root / rel_path).resolve()
        if file_path.parent != root:
            return False
        try:
            st = file_path.stat()
        except OSError:
            return False
        if not file_path.is_file():
            return False

        mtime_ns = int(st.st_mtime_ns)
        size = int(st.st_size)
        cached = _STATIC_FILE_CACHE.get(file_path)
        if cached is not None and cached[0] == mtime_ns and cached[1] == size:
            raw = cached[3]
        else:
            try:
                raw = file_path.read_bytes()
            except OSError:
                return False
            with _STATIC_CACHE_LOCK:
                if len(_STATIC_FILE_CACHE) > 32:
                    _STATIC_FILE_CACHE.clear()
                _STATIC_FILE_CACHE[file_path] = (mtime_ns, size, content_type, raw)

        self.send_response_only(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        return True

    def do_GET(self) -> None:
        # Прямой роутинг для частого запроса кадров без парсинга URL и повторной сериализации JSON
        if self.path == "/api/frame":
            if hasattr(self.backend, "frame_json_bytes"):
                self._send_json_bytes(self.backend.frame_json_bytes())
            else:
                self._send_json(self.backend.frame_snapshot())
            return

        if self.path == "/api/frame_stream":
            self._handle_frame_stream()
            return
        
        if self.path == "/api/health":
            self._send_json({"ok": True})
            return

        started_at = time.perf_counter()
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/state":
                query = parse_qs(parsed.query)
                include_network = query.get("network", ["0"])[0] != "0"
                include_details = query.get("details", ["0"])[0] != "0"
                include_weights = query.get("weights", ["1"])[0] != "0"
                self._send_json(
                    self.backend.state_snapshot(
                        include_network=include_network,
                        include_details=include_details,
                        include_weights=include_weights,
                    )
                )
                return
            
            if parsed.path == "/api/debug_log":
                log_path = RUNTIME_DIR / "debug_log.jsonl"
                if log_path.is_file():
                    encoded = log_path.read_text(encoding="utf-8").encode("utf-8")
                    self.send_response_only(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/jsonl; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="debug_log.jsonl"')
                    self.send_header("Content-Length", str(len(encoded)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(encoded)
                else:
                    self._send_json({"ok": False, "error": "Log file not found. Complete at least one episode."})
                return

            if self._try_serve_cached_static(parsed.path):
                return

            if parsed.path == "/":
                self.path = "/index.html"
            super().do_GET()
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            if elapsed_ms >= SLOW_API_MS:
                log_perf("slow_get", elapsed_ms, path=parsed.path)

    def do_POST(self) -> None:
        started_at = time.perf_counter()
        if not self.path.startswith("/api/command"):
            self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            
            result = self.backend.handle_command(payload)
            status = HTTPStatus.OK if result.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(result, status=status)
            
            if result.get("ok") and payload.get("type") in {"restart_server", "shutdown_server"}:
                if payload.get("type") == "restart_server":
                    self.server.restart_requested = True  # type: ignore[attr-defined]
                elif payload.get("close_console"):
                    self.server.close_console_requested = True  # type: ignore[attr-defined]
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            if elapsed_ms >= SLOW_API_MS:
                log_perf("slow_post", elapsed_ms, path=self.path)

    def log_message(self, _format: str, *args: Any) -> None:
        return


class SnakeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler: type[SnakeRequestHandler], backend: Any) -> None:
        super().__init__(server_address, handler)
        self.backend = backend
        self.restart_requested = False
        self.close_console_requested = False

    def server_bind(self):
        super().server_bind()
        # Отключаем задержку TCP (Алгоритм Нагла) для мгновенной передачи пакетов
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def handle_error(self, request: Any, client_address: Any) -> None:
        error_type = sys.exc_info()[0]
        if error_type in {ConnectionResetError, ConnectionAbortedError, BrokenPipeError}:
            return
        super().handle_error(request, client_address)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Snake browser frontend with Python backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--open-browser", action="store_true")
    return parser.parse_args()


def backend_process_command(args: argparse.Namespace) -> list[str]:
    entry = Path(sys.argv[0]).resolve()
    if entry.name == "__main__.py":
        command = [sys.executable, "-m", "snake_lab"]
    else:
        command = [sys.executable, str(entry)]
    command.extend(["--host", str(args.host), "--port", str(args.port)])
    if args.force_cpu:
        command.append("--force-cpu")
    if getattr(args, "allow_gpu", False):
        command.append("--allow-gpu")
    return command


def close_console_window() -> bool:
    if os.name != "nt": return False
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        return bool(ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)) if hwnd else False
    except Exception: return False


def restart_backend_in_place(args: argparse.Namespace) -> None:
    command = backend_process_command(args)
    print("Restarting backend...")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, command)


def main(
    *,
    backend_class: type[Any] | None = None,
    static_root: Path | None = None,
    runtime_dir: Path | None = None,
    pid_path: Path | None = None,
    reset_perf_log_func: Any | None = None,
    log_perf_func: Any | None = None,
) -> None:
    global STATIC_ROOT, RUNTIME_DIR, PID_PATH, log_perf, reset_session_perf_log
    
    # Динамический импорт бэкенда
    if backend_class is None:
        from .backend import (
            PID_PATH as b_pid,
            RUNTIME_DIR as b_run,
            STATIC_ROOT as b_static,
            SnakeWebBackend,
            log_perf as b_log,
            reset_session_perf_log as b_reset,
        )
        backend_class, static_root, runtime_dir = SnakeWebBackend, b_static, b_run
        pid_path, reset_perf_log_func, log_perf_func = b_pid, b_reset, b_log

    if static_root: STATIC_ROOT = static_root
    if runtime_dir: RUNTIME_DIR = runtime_dir
    if pid_path: PID_PATH = pid_path
    if reset_perf_log_func: reset_session_perf_log = reset_perf_log_func
    if log_perf_func: log_perf = log_perf_func

    args = parse_args()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    reset_session_perf_log()
    PID_PATH.write_text(f"process:{os.getpid()}", encoding="ascii")
    
    backend = backend_class(force_cpu=args.force_cpu)
    handler = partial(SnakeRequestHandler, directory=str(STATIC_ROOT))
    server = SnakeHTTPServer((args.host, args.port), handler, backend)

    url = f"http://{args.host}:{args.port}"
    print(f"Snake backend: {url} | Device: {backend.device_kind}")
    if getattr(args, "open_browser", False):
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        restart_requested = server.restart_requested
        close_console_requested = server.close_console_requested
        server.server_close()
        backend.shutdown(fast=restart_requested)
        if PID_PATH.exists():
            try: PID_PATH.unlink()
            except OSError: pass
            
    if restart_requested:
        time.sleep(0.05)
        if os.environ.get("SNAKE_RESTART_IN_PARENT") == "1":
            sys.exit(42)
        restart_backend_in_place(args)
    if close_console_requested:
        time.sleep(0.15)
        close_console_window()

if __name__ == "__main__":
    main()