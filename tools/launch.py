"""Run on loopback. Only open a browser for an explicit interactive launch."""

import argparse
import concurrent.futures
import sys
import threading
import time
import webbrowser

import requests
import uvicorn

# The loopback server only needs sockets. On Windows a seek can cancel a video
# range request while Proactor is shutting down its socket (WinError 10054).
# Configure only Uvicorn, leaving the MCP client's subprocess loop untouched.
HTTP_LOOP = "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto"


def address(port):
    if not 1 <= port <= 65535:
        raise ValueError("端口必须在 1 到 65535 之间。")
    return f"http://127.0.0.1:{port}"


def running(port, showcase=False):
    url = address(port)
    with requests.Session() as http:
        http.trust_env = False
        try:
            req = http.get(url + "/api/runtime", timeout=2, allow_redirects=False)
        except requests.ConnectionError:
            return False
        except requests.Timeout as exc:
            raise RuntimeError(f"端口 {port} 上的服务未及时响应。") from exc
        try:
            signature = req.json()
        except ValueError:
            signature = None
        if (
            req.status_code != 200
            or not isinstance(signature, dict)
            or signature.get("service") != "VideoSeek"
            or signature.get("showcase") is not showcase
        ):
            raise RuntimeError(f"端口 {port} 已被其他服务占用，请检查启动参数。")
        return True


def open_when_ready(port, showcase, stop):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and not stop.is_set():
        if running(port, showcase):
            webbrowser.open_new_tab(address(port) + "/")
            return
        stop.wait(0.3)
    if not stop.is_set():
        print("本机服务还未就绪，请查看终端日志。", flush=True)


def reuse(port, showcase):
    if running(port, showcase):
        webbrowser.open_new_tab(address(port) + "/")
        return True
    return False


def serve(app, port, *, showcase=False, open_page=False):
    app.state.showcase = showcase
    print(address(port) + "/", flush=True)
    if not open_page:
        uvicorn.run(app, host="127.0.0.1", port=port, loop=HTTP_LOOP)
        return
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(open_when_ready, port, showcase, stop)
        try:
            uvicorn.run(app, host="127.0.0.1", port=port, loop=HTTP_LOOP)
        finally:
            stop.set()
        waiter.result()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8732)
    p.add_argument("--open", dest="open_page", action="store_true")
    args = p.parse_args()
    if args.open_page and reuse(args.port, False):
        return
    from videoseek.app import app

    serve(app, args.port, open_page=args.open_page)


if __name__ == "__main__":
    main()
