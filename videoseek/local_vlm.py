"""Lazy, loopback-only llama.cpp process for Qwen3-VL. No remote fallback."""

import atexit
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import requests

from tools.fetch_vlm import DIR, FILES


class ModelUnavailable(RuntimeError):
    pass


class LocalVLM:
    def __init__(self):
        self.process = None
        self.session = requests.Session()
        self.session.trust_env = False
        self.lock = threading.Lock()
        self.base = None

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def ready(self):
        if self.process and self.process.poll() is None:
            return
        exe = Path("models/runner/llama-server.exe")
        model, vision = [DIR / file[0] for file in FILES]
        if not all(f.is_file() for f in (exe, model, vision)):
            raise ModelUnavailable(
                "缺少推理组件，请运行 fetch_runner.py 和 fetch_vlm.py"
            )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        args = [
            str(exe.resolve()),
            "-m",
            str(model),
            "--mmproj",
            str(vision),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-np",
            "1",
            "-c",
            "6144",
            "-t",
            "4",
            "--cache-ram",
            "128",
            "--no-webui",
            "--alias",
            "videoseek",
            "--image-max-tokens",
            "384",
        ]
        gpu = os.getenv("VIDEOSEEK_GPU", "Vulkan1")
        args += (
            ["-dev", gpu, "-ngl", "99"]
            if gpu != "none"
            else ["-ngl", "0", "--no-mmproj-offload"]
        )
        Path("data").mkdir(exist_ok=True)
        with Path("data/vlm.log").open("wb") as out:
            self.process = subprocess.Popen(
                args,
                stdout=out,
                stderr=out,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        for _ in range(300):
            if self.process.poll() is not None:
                break
            try:
                if self.session.get(self.base + "/health", timeout=0.5).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.2)
        self.close()
        raise ModelUnavailable(
            "本地模型启动失败，请查看 data/vlm.log 或设置 VIDEOSEEK_GPU=none"
        )

    def ask(self, system, prompt, properties, images=(), limit=220):
        schema = {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }
        content = [{"type": "text", "text": prompt}]
        for caption, picture in images:
            content.extend(
                [
                    {"type": "text", "text": caption},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + picture},
                    },
                ]
            )
        payload = {
            "model": "videoseek",
            "temperature": 0,
            "seed": 42,
            "max_tokens": limit,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "action", "strict": True, "schema": schema},
            },
        }
        with self.lock:
            self.ready()
            try:
                r = self.session.post(
                    self.base + "/v1/chat/completions", json=payload, timeout=(3, 90)
                )
                r.raise_for_status()
                obj = r.json()
                if obj["choices"][0].get("finish_reason") == "length":
                    # Fail closed, preserving token counts rather than trusting partial JSON.
                    return {"_truncated": True}, obj.get("usage", {})
                result = json.loads(obj["choices"][0]["message"]["content"])
                if not isinstance(result, dict) or set(result) != set(properties):
                    raise ValueError("Unexpected keys")
                for k, field in properties.items():
                    if not isinstance(result[k], str) or (
                        "enum" in field and result[k] not in field["enum"]
                    ):
                        raise ValueError("Unexpected action")
                return result, obj.get("usage", {})
            except (requests.RequestException, ValueError, KeyError, IndexError) as e:
                raise ModelUnavailable(
                    "模型未返回合规结果，请重试或查看 data/vlm.log"
                ) from e


vlm = LocalVLM()
atexit.register(vlm.close)
