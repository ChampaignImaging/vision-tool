#!/usr/bin/env python3
"""vl_sidecar_mcp.py — minimal MCP forwarder to a local vLLM vision sidecar.

Serves `analyze_image` (and a stub `analyze_video` that reports unsupported) over
the MCP JSON-RPC/stdio protocol, POSTing the image base64 to a single
OpenAI-compatible vision endpoint (default: the qwen3-vl-2b sidecar on
192.168.0.60:18889). This is intentionally a thin, dependency-free proxy — no
vision_tool framework, no backend racing.

Env overrides:
  VL_SIDECAR_URL   e.g. http://192.168.0.60:18889/v1  (default below)
  VL_SIDECAR_MODEL e.g. qwen3-vl-2b                  (default below)
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request

# --- sidecar endpoint (OpenAI-compatible /v1) -------------------------------
SIDECAR_URL = os.environ.get("VL_SIDECAR_URL", "http://192.168.0.60:18889/v1")
SIDECAR_MODEL = os.environ.get("VL_SIDECAR_MODEL", "qwen3-vl-2b")

TOOLS = {
    "analyze_image": {
        "name": "analyze_image",
        "description": (
            "Analyse an image file with a local vision model and return a text "
            "description prefixed with the filename. Covers text, colours, "
            "layout, UI elements, typography, spacing, etc. Pass a custom "
            "prompt for focus."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "Path to the image (png, jpg, webp, bmp, gif). Absolute or relative."},
                "prompt": {"type": "string",
                           "description": "Optional custom prompt, e.g. 'Extract all the text from this diagram'."},
            },
            "required": ["path"],
        },
    },
    "analyze_video": {
        "name": "analyze_video",
        "description": "Analyse a video file. NOTE: this sidecar only handles still images; video is not supported.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "Path to the video file."},
                "prompt": {"type": "string",
                           "description": "Optional custom prompt."},
            },
            "required": ["path"],
        },
    },
}


def _resolve_path(raw):
    """Return an absolute path, resolving ~, relative CWDs, and quoting."""
    if not raw or not isinstance(raw, str):
        return ""
    raw = raw.strip().strip('"').strip("'")
    raw = os.path.expanduser(raw)
    raw = os.path.normpath(raw)
    if not os.path.isabs(raw):
        cwd = os.environ.get("INITIAL_CWD") or os.environ.get("PWD") or os.getcwd()
        raw = os.path.abspath(os.path.join(cwd, raw))
    return raw


def _post_image(path, prompt):
    """Send the image to the sidecar and return the model's text reply."""
    mime = "image/png"
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif ext == ".webp":
        mime = "image/webp"
    elif ext == ".gif":
        mime = "image/gif"
    with open(path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode("ascii")

    user_prompt = prompt or ("Describe this image in detail: text, colours, "
                             "layout, UI elements, and any notable content.")
    payload = {
        "model": SIDECAR_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url",
                 "image_url": {"url": "data:%s;base64,%s" % (mime, b64)}},
            ],
        }],
        "max_tokens": 512,
    }
    req = urllib.request.Request(
        SIDECAR_URL + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


def handle_tool_call(name, args):
    raw_path = args.get("path", "")
    path = _resolve_path(raw_path)
    prompt = args.get("prompt", "")
    if not path:
        return {"content": [{"type": "text", "text": "Missing path"}], "isError": True}
    if not os.path.exists(path):
        return {"content": [{"type": "text", "text": f"File not found: {path}"}], "isError": True}
    if name == "analyze_image":
        try:
            text = _post_image(path, prompt)
            return {"content": [{"type": "text", "text": f"[{os.path.basename(path)}]\n{text}"}]}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            return {"content": [{"type": "text", "text": f"Sidecar HTTP {e.code}: {detail}"}], "isError": True}
        except Exception as e:  # noqa: BLE001 - surface any transport error to the caller
            return {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True}
    if name == "analyze_video":
        return {"content": [{"type": "text", "text": "Video analysis is not supported by this sidecar forwarder."}], "isError": True}
    return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}


def _send(msg):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def process_message(msg):
    msg_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {
                        name: {"description": info["description"],
                               "inputSchema": info["inputSchema"]}
                        for name, info in TOOLS.items()
                    }
                },
                "serverInfo": {"name": "vl-sidecar", "version": "1.0.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": list(TOOLS.values())}}
    if method == "tools/call":
        result = handle_tool_call(params.get("name", ""), params.get("arguments", {}))
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    if method == "notifications/initialized":
        return None
    return {"jsonrpc": "2.0", "id": msg_id,
            "error": {"code": -32601, "message": f"Unknown method: {method}"}}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = process_message(msg)
        if resp is not None:
            _send(resp)


if __name__ == "__main__":
    main()
