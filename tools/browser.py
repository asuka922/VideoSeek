"""A private Chromium profile and writable temporary directory for offline CLI tools."""

import os
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path


@contextmanager
def chromium():
    # Playwright's Node driver inherits TEMP at spawn time. Some Windows accounts
    # cannot create its normal artifacts directory. Scope the override to this CLI
    # spawn only and keep it independent of the user's browser or video library.
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "首次生成录屏和浏览器验收需要 Playwright。请按 README 安装，或直接使用已生成的 samples。"
        ) from exc

    parent = Path("data/tmp").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp, ExitStack() as stack:
        old = {key: os.environ.get(key) for key in ("TMP", "TEMP", "TMPDIR")}
        try:
            os.environ.update(dict.fromkeys(old, tmp))
            driver = stack.enter_context(sync_playwright())
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        executable = os.getenv("VIDEOSEEK_BROWSER")
        try:
            browser = driver.chromium.launch(headless=True, executable_path=executable)
        except Error as exc:
            if (
                executable
                or os.name != "nt"
                or "Executable doesn't exist" not in str(exc)
            ):
                raise
            # Use the installed Windows browser with a disposable headless profile.
            print("未发现匹配的 Chromium，尝试本机 Edge 无头模式。", flush=True)
            try:
                browser = driver.chromium.launch(headless=True, channel="msedge")
            except Error as fallback:
                raise RuntimeError(
                    "请运行 python -m playwright install chromium，或配置 VIDEOSEEK_BROWSER。"
                ) from fallback
        try:
            yield browser
        finally:
            browser.close()


def close_player(page):
    """Release media streams before closing a loopback server during a browser check."""
    page.evaluate("""() => document.querySelectorAll('video').forEach(v => {
        v.pause(); v.removeAttribute('src'); v.load();
    })""")
    page.close()
