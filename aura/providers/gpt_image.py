"""Generate images or edit ordered references through an OpenAI-compatible API.

Resolve credentials at send time. Each call submits one generation or edit
request and accepts inline image bytes or a short-lived download URL.
"""
from __future__ import annotations

import base64
from http.client import IncompleteRead
from ipaddress import ip_address
import json
import mimetypes
import os
import socket
import time
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import uuid
from pathlib import Path

from ..core import artifact, require, write
from ..core.credentials import read_secret, redact, reference


MAX_IMAGE_BYTES = 32 * 1024 * 1024


class _DeliveryPolicy(urllib.request.HTTPRedirectHandler):
    """Keep credentials on the configured POST and check every image download destination."""

    def redirect_request(self, req, *args):
        if req.get_method() != "GET":
            return None
        target = super().redirect_request(req, *args)
        require(target.type in ("http", "https"), "Expected an HTTP image redirect")
        return target

    def http_request(self, request):
        if request.get_method() == "GET":
            url = urlsplit(request.full_url)
            require(url.hostname and url.username is None, "Invalid image download host")
            addresses = socket.getaddrinfo(url.hostname, url.port or 443, type=socket.SOCK_STREAM)
            for address in addresses:
                ip = ip_address(address[4][0])
                require(ip.is_global and not ip.is_multicast, "Expected a public image download host")
        return request

    https_request = http_request


def _opener(config):
    handlers = [_DeliveryPolicy()]
    if config.get("disable_proxy"):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def _bounded_read(response, limit):
    data = response.read(limit + 1)
    require(len(data) <= limit, "Image provider response exceeds the size limit")
    require(not getattr(response, "length", None), "Incomplete image provider response")
    return data


def _multipart(fields: dict, files: list[tuple[str, Path]]):
    boundary = "----worldharness" + uuid.uuid4().hex
    body = bytearray()
    for name, value in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    for name, path in files:
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{path.name}\"\r\n"
                 f"Content-Type: {mime}\r\n\r\n").encode()
        body += path.read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def build_request(request: dict, config: dict):
    """Return (url, body, content_type, logged) without sending anything."""
    base = config["base_url"].rstrip("/")
    fields = {"model": config["model"], "prompt": request["prompt"], "n": 1,
              "size": request.get("size", config.get("size", "1536x1024")),
              "quality": request.get("quality", config.get("quality", "high")),
              # Ask for the bytes in both modes; a gateway that still answers with a link is read below.
              "output_format": "png", "response_format": "b64_json"}
    if request["mode"] == "generate":
        body = json.dumps(fields).encode()
        return f"{base}/images/generations", body, "application/json", {"fields": fields, "images": []}
    require(request["mode"] == "edit" and request.get("images"), "Edit mode needs ordered input images")
    images = [Path(p) for p in request["images"]]
    body, content_type = _multipart(fields, [("image[]", p) for p in images])
    return f"{base}/images/edits", body, content_type, {
        "fields": fields, "images": [artifact(p) for p in images]}


def billing(usage, output_images: int) -> dict:
    """Record the output count and any token usage reported by the provider."""
    usage = usage if isinstance(usage, dict) else {}
    record = {"unit": "image", "output_images": output_images}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        if isinstance(usage.get(key), (int, float)) and not isinstance(usage.get(key), bool):
            record[key] = usage[key]
    return record


def generate(request: dict, folder: Path, config: dict) -> dict:
    key = read_secret(config["key_env"], config.get("key_file"))
    url, body, content_type, logged = build_request(request, config)
    write(folder / "provider-request.json", {"url": url, **logged, "credential": reference(config)})
    http = urllib.request.Request(url, data=body, method="POST",
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": content_type})
    start = time.monotonic()
    try:
        with _opener(config).open(http, timeout=config.get("timeout_seconds", 600)) as response:
            payload = json.loads(_bounded_read(response, MAX_IMAGE_BYTES * 2))
            require(isinstance(payload, dict), "Expected a JSON image response")
    except urllib.error.HTTPError as error:
        text = redact(error.read(16384).decode(errors="replace"), key)[:4000]
        try:
            details = json.loads(text)
        except ValueError:
            details = {}
        details = details.get("error", {}) if isinstance(details, dict) else {}
        code = details.get("code") if isinstance(details, dict) else None
        retryable = (error.code in (408, 409, 425, 429) or error.code >= 500)
        if code in ("content_safety", "content_policy_violation"):
            retryable = False
        return {"real_model": True, "provider": "image_api", "status": "FAILED",
                "failure": "http_error" if retryable else "provider_rejected",
                "retryable": retryable, "error_code": code,
                "http_status": error.code, "error": text, "elapsed_seconds": time.monotonic() - start,
                "billing": billing(None, 0)}
    except (TimeoutError, socket.timeout) as error:
        # A timeout can leave a billable request without a usable answer.
        return _unanswered(folder, config, key, error, start, "timeout")
    except urllib.error.URLError as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return _unanswered(folder, config, key, error, start, "timeout")
        return _unanswered(folder, config, key, error, start, "no_response")
    except (OSError, IncompleteRead, json.JSONDecodeError, ValueError) as error:
        return _unanswered(folder, config, key, error, start, "read_failed")
    data = payload.get("data") or []
    usage = payload.get("usage")
    output = folder / "image.png"
    item = data[0] if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) else {}
    if item.get("b64_json"):
        try:
            image_bytes = base64.b64decode(item["b64_json"])
            require(len(image_bytes) <= MAX_IMAGE_BYTES, "Image exceeds the size limit")
        except (TypeError, ValueError) as error:
            return _unanswered(folder, config, key, error, start, "read_failed")
        output.write_bytes(image_bytes)
        delivery = "b64_json"
    elif item.get("url"):
        # Downloading the returned image completes the original request.
        try:
            link = item["url"]
            require(isinstance(link, str) and urlsplit(link).scheme in ("http", "https"),
                    "Expected an HTTP image URL")
            with _opener(config).open(link, timeout=config.get("timeout_seconds", 600)) as fetched:
                output.write_bytes(_bounded_read(fetched, MAX_IMAGE_BYTES))
        except (urllib.error.URLError, OSError, IncompleteRead, ValueError) as error:
            # A signed URL may contain temporary credentials.
            failure = ValueError(f"Image download failed ({type(error).__name__})")
            return _unanswered(folder, config, key, failure, start, "image_fetch_failed")
        delivery = "url"
    else:
        receipt = {"real_model": True, "provider": "image_api", "status": "FAILED", "model": config["model"],
                   "error": "the response carried no image", "failure": "no_image",
                   "response_keys": sorted(payload)[:20], "usage": usage, "billing": billing(usage, 0),
                   "elapsed_seconds": time.monotonic() - start, "credential": reference(config)}
        write(folder / "provider-receipt.json", receipt)
        return receipt
    from PIL import Image
    try:
        with Image.open(output) as image:
            output_size = list(image.size)
            image.verify()
    except (OSError, ValueError) as error:
        return _unanswered(folder, config, key, error, start, "invalid_image")
    return {"real_model": True, "provider": "image_api", "status": "SUCCEEDED", "model": config["model"],
            "requested_size": logged["fields"]["size"], "output_size": output_size,
            "image": artifact(output), "usage": usage, "billing": billing(usage, 1), "delivery": delivery,
            "request_id": payload.get("id") or payload.get("created"),
            "elapsed_seconds": time.monotonic() - start, "credential": reference(config)}


def _unanswered(folder: Path, config: dict, key: str, error: Exception, start: float, kind: str) -> dict:
    """Record a failed response that may still have incurred a charge."""
    text = redact(redact(str(error), key), key)[:4000]
    receipt = {"real_model": True, "provider": "image_api", "status": "FAILED", "model": config["model"],
               "error": text, "failure": kind, "retryable": True, "possibly_billed": True,
               "elapsed_seconds": time.monotonic() - start, "credential": reference(config)}
    write(folder / "provider-receipt.json", receipt)
    if (folder / "image.png").is_file():
        receipt["partial_output"] = artifact(folder / "image.png")
    return receipt


def fixture(request: dict, folder: Path, config: dict | None = None) -> dict:
    from PIL import Image, ImageDraw
    image = (Image.open(request["images"][-1]).convert("RGB") if request.get("images")
             else Image.new("RGB", (1536, 1024), "#bbbbbb"))
    ImageDraw.Draw(image).text((20, 20), "FIXTURE - NOT A MODEL OUTPUT", fill="red")
    image.save(folder / "image.png")
    return {"real_model": False, "provider": "fixture", "status": "SUCCEEDED", "image": artifact(folder / "image.png")}


def environment_ok(config: dict) -> dict:
    """Check the configuration without printing the endpoint or sending a request."""
    problems = [f"Set image.{key}" for key in ("base_url", "model") if not str(config.get(key) or "").strip()]
    try:
        read_secret(config.get("key_env"), config.get("key_file"))
        present = True
    except Exception as error:  # noqa: BLE001 - report, not raise
        present = str(error)
        problems.append(present)
    return {"problems": problems, "model": config.get("model"), "credential": present,
            "proxy_disabled": bool(config.get("disable_proxy")), "https_proxy_set": bool(os.environ.get("HTTPS_PROXY"))}
