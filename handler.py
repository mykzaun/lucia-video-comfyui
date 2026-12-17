#!/usr/bin/env python3
"""Runpod Serverless ComfyUI Video Worker (CUDA 13.0 + native SaveVideo MP4).

Supports MiniMax H3 (FL2VA / Ref2VA), Wan 2.2, LTX-2.5, and any stock ComfyUI
video/image workflow with models mounted on /runpod-volume/models.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import runpod

COMFY_DIR = Path("/app/ComfyUI")
COMFY_INPUT_DIR = COMFY_DIR / "input"
COMFY_OUTPUT_DIR = COMFY_DIR / "output"
COMFY_URL = "http://127.0.0.1:8188"
EXTRA_PATHS = Path("/app/extra_model_paths.yaml")
MAX_INLINE_VIDEO_BYTES = int(os.environ.get("MAX_INLINE_VIDEO_BYTES", str(6_800_000)))

_COMFY_PROC: subprocess.Popen | None = None


def _http_json(method: str, path: str, payload: dict | None = None, timeout: int = 30) -> tuple[int, dict]:
    url = f"{COMFY_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"error": body}


def _ensure_comfy_running() -> None:
    global _COMFY_PROC
    if _COMFY_PROC is not None and _COMFY_PROC.poll() is None:
        try:
            code, _ = _http_json("GET", "/system_stats", timeout=5)
            if code == 200:
                return
        except Exception:
            pass

    # Symlink MMAudio models & controlnet_aux ONNX cache onto network volume so
    # ComfyUI-MMAudio sees /runpod-volume/models/mmaudio and DWPose downloads once.
    vol_models = Path("/runpod-volume/models")
    if vol_models.exists():
        for src_link, dst_dir in (
            (COMFY_DIR / "models" / "mmaudio", vol_models / "mmaudio"),
            (COMFY_DIR / "custom_nodes" / "comfyui_controlnet_aux" / "ckpts", vol_models / "controlnet_aux_ckpts"),
        ):
            try:
                dst_dir.mkdir(parents=True, exist_ok=True)
                if src_link.is_symlink() or src_link.exists():
                    if not src_link.is_symlink():
                        import shutil
                        shutil.rmtree(src_link, ignore_errors=True)
                    else:
                        src_link.unlink(missing_ok=True)
                src_link.parent.mkdir(parents=True, exist_ok=True)
                src_link.symlink_to(dst_dir)
            except Exception as exc:
                print(f"[worker] symlink {src_link} -> {dst_dir} skipped: {exc}", flush=True)

    cmd = [
        sys.executable,
        "-u",
        str(COMFY_DIR / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--disable-auto-launch",
        "--preview-method",
        "none",
        "--extra-model-paths-config",
        str(EXTRA_PATHS),
    ]
    print(f"[worker] Starting ComfyUI: {' '.join(cmd)}", flush=True)
    _COMFY_PROC = subprocess.Popen(cmd, cwd=str(COMFY_DIR))

    deadline = time.time() + 180
    while time.time() < deadline:
        if _COMFY_PROC.poll() is not None:
            raise RuntimeError(f"ComfyUI exited prematurely with code {_COMFY_PROC.returncode}")
        try:
            code, stats = _http_json("GET", "/system_stats", timeout=5)
            if code == 200:
                devs = stats.get("devices", [])
                print(f"[worker] ComfyUI ready. Devices: {devs}", flush=True)
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("Timed out waiting for ComfyUI /system_stats")


def _list_volume_models() -> dict:
    root = Path("/runpod-volume/models")
    tree: dict[str, list[dict]] = {}
    if root.exists():
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            files = []
            for f in sorted(sub.rglob("*")):
                if f.is_file():
                    files.append({"name": str(f.relative_to(sub)), "gb": round(f.stat().st_size / 1e9, 3)})
            if files:
                tree[sub.name] = files
    _, stats = _http_json("GET", "/system_stats", timeout=10)
    return {"volume_exists": root.exists(), "models": tree, "system_stats": stats}


def _decode_b64(raw: str) -> bytes:
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


def _shrink_video_if_needed(src: Path, max_bytes: int) -> Path:
    if src.stat().st_size <= max_bytes:
        return src
    tmp_out = src.with_suffix(".compressed.mp4")
    for crf in ("22", "26", "30"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                crf,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ],
            check=True,
        )
        if tmp_out.stat().st_size <= max_bytes:
            return tmp_out
    return tmp_out


def handler(job: dict) -> dict:
    _ensure_comfy_running()
    inp = job.get("input") or {}
    t0 = time.time()

    if inp.get("action") == "list_models":
        return _list_volume_models()

    if inp.get("action") == "list_nodes":
        _, info = _http_json("GET", "/object_info", timeout=30)
        filt = str(inp.get("filter") or "").lower()
        keys = sorted(k for k in info.keys() if not filt or filt in k.lower())
        return {"count": len(keys), "nodes": keys[:200]}

    if inp.get("action") == "node_info":
        nodes = inp.get("nodes") or ([inp["node"]] if inp.get("node") else [])
        out = {}
        for n in nodes:
            code, info = _http_json("GET", f"/object_info/{n}", timeout=30)
            out[n] = info if code == 200 else {"error": f"HTTP {code}"}
        return {"node_info": out}

    workflow = inp.get("workflow")
    if not isinstance(workflow, dict) or not workflow:
        return {"error": "Missing or invalid 'workflow' object in input"}

    written_inputs: list[Path] = []
    COMFY_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for item in inp.get("images") or []:
        name = Path(str(item.get("name", ""))).name
        data_b64 = item.get("image", "")
        if not name or not data_b64:
            continue
        dst = COMFY_INPUT_DIR / name
        dst.write_bytes(_decode_b64(data_b64))
        written_inputs.append(dst)

    for item in inp.get("videos") or []:
        name = Path(str(item.get("name", ""))).name
        data_b64 = item.get("video", "")
        if not name or not data_b64:
            continue
        dst = COMFY_INPUT_DIR / name
        dst.write_bytes(_decode_b64(data_b64))
        written_inputs.append(dst)

    client_id = str(uuid.uuid4())
    code, resp = _http_json("POST", "/prompt", {"prompt": workflow, "client_id": client_id}, timeout=30)
    if code != 200 or "prompt_id" not in resp:
        return {"error": f"ComfyUI rejected workflow (HTTP {code})", "details": resp}

    prompt_id = resp["prompt_id"]
    timeout_s = int(inp.get("timeout", 540))
    deadline = time.time() + timeout_s
    hist_entry = None

    while time.time() < deadline:
        hcode, hist = _http_json("GET", f"/history/{prompt_id}", timeout=15)
        if hcode == 200 and prompt_id in hist:
            hist_entry = hist[prompt_id]
            break
        time.sleep(0.5)

    if hist_entry is None:
        return {"error": f"Timed out after {timeout_s}s waiting for prompt {prompt_id}"}

    status = hist_entry.get("status") or {}
    if status.get("status_str") == "error":
        return {"error": "ComfyUI execution error", "status": status}

    videos_out: list[dict] = []
    images_out: list[dict] = []
    audio_out: list[dict] = []
    cleanup_files: list[Path] = list(written_inputs)

    outputs = hist_entry.get("outputs") or {}
    video_exts = {".mp4", ".webm", ".mov", ".mkv", ".gif"}
    audio_exts = {".wav", ".mp3", ".ogg", ".flac"}

    for node_id, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for key in ("videos", "gifs", "images", "audio"):
            entries = node_out.get(key)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") == "temp":
                    continue
                fname = entry.get("filename")
                if not fname:
                    continue
                subfolder = entry.get("subfolder") or ""
                fpath = COMFY_OUTPUT_DIR / subfolder / fname
                if not fpath.exists():
                    continue
                cleanup_files.append(fpath)
                ext = fpath.suffix.lower()
                if key in ("videos", "gifs") or ext in video_exts:
                    final_path = _shrink_video_if_needed(fpath, MAX_INLINE_VIDEO_BYTES)
                    if final_path != fpath:
                        cleanup_files.append(final_path)
                    raw = final_path.read_bytes()
                    videos_out.append(
                        {
                            "node_id": node_id,
                            "filename": fpath.name,
                            "size_bytes": len(raw),
                            "base64": base64.b64encode(raw).decode("ascii"),
                        }
                    )
                elif key == "audio" or ext in audio_exts:
                    raw = fpath.read_bytes()
                    audio_out.append(
                        {
                            "node_id": node_id,
                            "filename": fpath.name,
                            "size_bytes": len(raw),
                            "base64": base64.b64encode(raw).decode("ascii"),
                        }
                    )
                else:
                    raw = fpath.read_bytes()
                    images_out.append(
                        {
                            "node_id": node_id,
                            "filename": fpath.name,
                            "size_bytes": len(raw),
                            "base64": base64.b64encode(raw).decode("ascii"),
                        }
                    )

    for p in cleanup_files:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass

    return {
        "videos": videos_out,
        "images": images_out,
        "audio": audio_out,
        "prompt_id": prompt_id,
        "timings": {"total_s": round(time.time() - t0, 2)},
    }


if __name__ == "__main__":
    _ensure_comfy_running()
    runpod.serverless.start({"handler": handler})
