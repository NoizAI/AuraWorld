"""Supervise one isolated Codex CLI invocation or execute an offline fixture.

The CLI receives only explicit prompt, image and tool inputs, and it runs
under a private home. Structured replies are validated against the task schema.
The ledger owns retries and settlement. A timeout cannot prove the model did
not run.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from ..core import artifact, now, read, require, sha256_file, write
from ..core.credentials import read_secret
from ..core.paths import repo_root

BASE_ENV = ("LANG", "LC_ALL")
PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
NO_PROXY_ENV = ("NO_PROXY", "no_proxy")
# Names that carry the isolation itself; configuration may never set them.
PROTECTED_ENV = ("HOME", "TMPDIR", "PATH", "CODEX_HOME", "XDG_CONFIG_HOME",
                 "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME") + PROXY_ENV + NO_PROXY_ENV
SECRET_NAME_PARTS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "PASSWD", "AUTH", "BEARER", "CREDENTIAL",
                     "COOKIE", "SESSION", "SIGNATURE", "CERT")
SYSTEM_PATH = ("/usr/bin", "/bin")
MAX_IMAGES = 24
MAX_IMAGE_BYTES = 40 << 20
CODEX_FORBIDDEN_ITEMS = ("command_execution", "mcp_tool_call", "web_search", "file_change",
                         "image_view", "collab_tool_call")

# A live call must show progress in its event stream or stderr. An explicit
# timeout still bounds the total call duration.
STALL_SECONDS = 90
# After generation starts, allow the CLI time to write the structured answer.
ANSWER_SECONDS = 2400
# An image-bearing request can be quiet before the first assistant event.
FIRST_ANSWER_SECONDS = 480


@dataclass
class AgentCall:
    """One agent request. `images` are local paths; `schema` is a JSON schema dict;
    `templates` are the bindings ({id, version, sha256}) of the prompt templates used,
    recorded in the invocation and the receipt."""
    role: str
    system: str
    prompt: str
    schema: dict | None = None
    images: list = field(default_factory=list)
    templates: list = field(default_factory=list)
    # Local tool permissions and working directory are independent of the final-answer schema.
    # Codex structured local-tool calls must also explicitly opt into workspace mode below.
    tools: str | None = None
    workdir: Path | None = None
    mcp_servers: dict = field(default_factory=dict)
    mcp_tools: list = field(default_factory=list)
    # Explicit local tools with a structured final answer; schema-less delivery remains supported.
    workspace: bool = False
    persist_session: bool = False
    resume_from: dict | None = None  # artifact binding of the preceding settled receipt


def request_binding(call: AgentCall, settings: dict) -> dict:
    """Durable identity of inputs and permissions, shared by intent, invocation and receipt.

    Credentials and environment values are deliberately excluded. This is an audit binding,
    not a replay command or a claim about the model actually used.
    """
    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    return {"binding_version": 1, "role": call.role, "transport": settings.get("transport"),
            "model": settings.get("model"), "effort": settings.get("effort"),
            "system_sha256": digest(call.system), "prompt_sha256": digest(call.prompt),
            "schema_sha256": digest(json.dumps(call.schema, sort_keys=True)) if call.schema is not None else None,
            "images": len(call.images),
            "image_sources": [artifact(Path(path).resolve()) for path in call.images],
            "tools": call.tools, "workspace": call.workspace,
            "workdir": str(Path(call.workdir).resolve()) if call.workdir else None,
            "mcp_sha256": digest(json.dumps(call.mcp_servers, sort_keys=True)),
            "mcp_tools": call.mcp_tools, "templates": call.templates,
            "persist_session": call.persist_session, "resume_from": call.resume_from}


@dataclass
class AgentResult:
    status: str                    # SUCCEEDED | FAILED | UNCERTAIN
    output: dict | None
    receipt: dict
    attempt: str | None = None     # the call id that produced this result (a stall retry is a new call)
    attempts: int = 1              # how many sends this result stands for, failures included


_BINARY_CACHE: dict = {}


def _which(binary):
    path = shutil.which(binary) if not os.path.isabs(binary) else binary
    require(path and os.path.isfile(path) and os.access(path, os.X_OK),
            f"Agent CLI is not an executable file: {binary}")
    return os.path.realpath(path)


def _codex_binary(binary):
    """Resolve the Linux native executable behind the official npm launcher."""
    path = Path(_which(binary))
    if path.name != "codex.js" or platform.system() != "Linux":
        return str(path)
    package = path.parent.parent
    manifest = package / "package.json"
    if not manifest.is_file() or read(manifest).get("name") != "@openai/codex":
        return str(path)
    machine = platform.machine()
    package_arch = {"x86_64": "x64", "aarch64": "arm64"}.get(machine)
    if package_arch is None:
        return str(path)
    platform_package = f"codex-linux-{package_arch}"
    relative = Path("vendor") / f"{machine}-unknown-linux-musl" / "bin" / "codex"
    for root in (package / "node_modules" / "@openai" / platform_package,
                 package.parent / platform_package, package):
        candidate = root / relative
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    return str(path)


def binary_identity(path: str) -> dict:
    """Path, size, mtime and SHA-256 of the CLI actually executed (cached per file version)."""
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    if key not in _BINARY_CACHE:
        _BINARY_CACHE[key] = {"path": path, "size_bytes": stat.st_size, "sha256": sha256_file(Path(path))}
    return _BINARY_CACHE[key]


def normalize_images(paths, folder: Path, max_side: int = 1568, *, max_images: int = MAX_IMAGES,
                     max_bytes: int = MAX_IMAGE_BYTES):
    """Normalize images once and enforce count and byte limits."""
    require(len(paths) <= max_images, f"Agent call has {len(paths)} images; the limit is {max_images}")
    folder.mkdir(parents=True, exist_ok=True)
    ledger = []
    for i, source in enumerate(paths):
        source = Path(source)
        with Image.open(source) as image:
            image = image.convert("RGB")
            original = image.size
            if max(image.size) > max_side:
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            target = folder / f"image-{i:02d}.png"
            image.save(target, format="PNG")
        ledger.append({"source": str(source), "source_sha256": sha256_file(source), "original_size": list(original),
                       "path": str(target), "sha256": sha256_file(target), "size": list(image.size),
                       "bytes": target.stat().st_size})
    total = sum(i["bytes"] for i in ledger)
    require(total <= max_bytes, f"Agent call images total {total} bytes; the limit is {max_bytes}")
    return ledger


def _env(home: Path, settings: dict, extra: dict, binary: str):
    """The complete child environment: whitelist + declared values; isolation names last."""
    for name in settings.get("env", {}):
        require(name not in PROTECTED_ENV, f"Agent env may not set {name}; it carries the isolation")
        require(not any(part in name.upper() for part in SECRET_NAME_PARTS),
                f"Use a credential reference for {name}")
    for name in settings.get("credentials", {}):
        require(name not in PROTECTED_ENV, f"Credential may not be named {name}")
    env = {k: os.environ[k] for k in BASE_ENV if k in os.environ}
    for name, value in settings.get("env", {}).items():
        env[name] = str(value)
    for name, spec in settings.get("credentials", {}).items():
        env[name] = read_secret(spec.get("key_env", name), spec.get("key_file"))
    proxy = settings.get("proxy")
    if proxy:
        env.update({k: proxy for k in PROXY_ENV})
        if settings.get("no_proxy"):
            env.update({k: settings["no_proxy"] for k in NO_PROXY_ENV})
    extra_path = [str(d) for d in settings.get("path", [])]
    require(all(os.path.isabs(d) for d in extra_path), "Agent `path` entries must be absolute")
    env.update(HOME=str(home), TMPDIR=str(home), PATH=":".join(dict.fromkeys(extra_path + list(SYSTEM_PATH))))
    env.update(extra)
    return env


def _redacted(env, settings=None):
    """Values of declared credentials and secret-shaped names never reach a record."""
    secret_names = set((settings or {}).get("credentials", {})) | set(PROXY_ENV + NO_PROXY_ENV)
    return {k: ("<redacted>" if k in secret_names or any(s in k.upper() for s in SECRET_NAME_PARTS) else v)
            for k, v in env.items()}


# ---------------------------------------------------------------------- Codex

def _codex_schema(schema):
    """Use a strict string envelope without restricting the original JSON contract."""
    return {"type": "object", "properties": {"result_json": {"type": "string"}},
            "required": ["result_json"], "additionalProperties": False}

def _session_prompt(call):
    if not call.resume_from:
        return call.prompt
    return (call.prompt + '\nThis is a new revision workspace: ' + str(Path(call.workdir).resolve()) +
            '. Use the current working directory and its inherited files. Paths and results in the '
            'conversation history belong to previous revisions; do not edit those paths.')


def _codex(call: AgentCall, settings: dict, home: Path, images: list):
    require(not settings.get("auth_file"), "Use a CODEX_API_KEY credential reference for Codex automation")
    binary = _codex_binary(settings.get("binary", "codex"))
    require("config_toml" not in settings,
            "codex `config_toml` is ignored under --ignore-user-config; use `config` (passed as -c key=value)")
    codex_home = home / "codex-home"
    codex_home.mkdir(mode=0o700, exist_ok=True)
    workspace = call.schema is None or call.workspace
    require(not call.tools or workspace,
            "Codex local tools with a schema require workspace=True; refusing to discard tools")
    require(not workspace or (call.workdir and call.tools and not call.mcp_servers),
            "Codex file delivery needs a workdir and explicit tools, without MCP")
    require(not workspace or {t.strip() for t in call.tools.split(",")} ==
            {"Bash", "Read", "Write", "Edit", "Glob", "Grep"},
            "Codex workspace mode supports the full local builder tool profile only")
    from .profiles import codex_options
    profile = codex_options(call, settings)
    if workspace and (settings.get('sandbox') or {}).get('kind') == 'bubblewrap':
        # Nested tool confinement mounts these paths read-only. Create empty mount points before
        # the outer profile makes the workspace root read-only; editable subdirectories stay narrow.
        for name in ('.git', '.agents', '.codex', '.aws'):
            marker = Path(call.workdir) / name
            if not marker.exists():
                marker.mkdir()
    if call.schema is not None:
        (home / "schema.json").write_text(json.dumps(_codex_schema(call.schema)))
    argv = [binary, "exec", *([] if call.persist_session else ["--ephemeral"]), "--ignore-user-config", "--ignore-rules", "--sandbox",
            "workspace-write" if workspace else "read-only",
            "--skip-git-repo-check", "--cd", str(Path(call.workdir).resolve() if workspace else home), "--json", "--color", "never",
            "--model", settings["model"], "-c", "project_doc_max_bytes=0",
            "--output-last-message", str(home / "last.json")]
    if call.schema is not None:
        argv += ["--output-schema", str(home / "schema.json")]
    if settings.get("effort"):
        argv += ["-c", f'model_reasoning_effort="{settings["effort"]}"']
    for key, value in settings.get("config", {}).items():
        require("authorization" not in key.lower() and "bearer_token" not in key.lower()
                and key.split(".")[-1] not in {"api_key", "http_headers", "oauth_client_secret"},
                "Use a credential reference for Codex authentication")
        if call.mcp_servers:
            require(key != "mcp_servers" and not key.startswith("mcp_servers."),
                    "MCP servers must come from the frozen AgentCall, not transport config")
        argv += ["-c", f"{key}={json.dumps(value)}"]
    for key, value in profile.items():
        argv += ["-c", f"{key}={json.dumps(value)}"]
    if call.mcp_servers:
        argv += ["--strict-config", *_codex_mcp_args(call)]
    for image in images:
        argv += ["--image", image["path"]]
    if call.resume_from:
        from ..core import verify
        argv += ["resume", read(verify(call.resume_from))["session_id"], "-"]
    else:
        argv += ["--", "-"]
    # Codex refuses helper aliases when CODEX_HOME is beneath TMPDIR. Keep sibling private roots.
    temporary = home / "tmp"
    temporary.mkdir(mode=0o700)
    env = _env(home, settings, {"CODEX_HOME": str(codex_home), "TMPDIR": str(temporary)}, binary)
    if workspace:
        delivery = ("Return the final answer as an object with one result_json string encoding the complete "
                    "JSON answer matching this schema: " + json.dumps(call.schema)
                    if call.schema is not None else "Then give a short final summary.")
        prompt = (call.system + "\n\nUse shell commands, file edits and local image viewing in the assigned "
                  "working directory. Deliver the requested files there. " + delivery + "\n" +
                  "Forward the complete exec_command result, including session_id and exit_code, not only output. "
                  "A session_id means the command is still running: collect it with write_stdin until it exits "
                  "before interpreting its result or submitting delivery. Empty partial output is not failure.\n" +
                  "Do not use web search, MCP, other agents, or edit files outside the working directory.\n\n" +
                  _session_prompt(call)).encode()
        return argv, env, prompt
    tool_instruction = ("Only the declared MCP tools are permitted: " + ", ".join(call.mcp_tools) +
                        ". Use the advertised MCP namespace directly when available. "
                        "If the CLI exposes functions.exec instead, call tools.<tool_name> and "
                        "forward returned image blocks with image(block). "
                        "Use only the inline task/scene context, attached images and these tool results. "
                        if call.mcp_servers else
                        "This invocation permits no tool calls. Use only the inline task/scene context and attached images. ")
    prompt = (call.system + "\n\n" + tool_instruction +
              "Do not inspect arbitrary files, execute commands, or promise file delivery.\n\n" + call.prompt +
              "\n\nTransport encoding: return an object with one result_json string. "
              "That string must encode the complete JSON answer matching the original schema below. "
              "Open objects may contain all necessary camera, motion and construction fields. "
              "Do not drop fields to satisfy the transport envelope. Deliver the final JSON directly in this "
              "response; do not attempt file delivery or emit progress objects as the final answer.\nOriginal result schema:\n" +
              json.dumps(call.schema)).encode()
    return argv, env, prompt


def _codex_mcp_args(call: AgentCall):
    """Translate the frozen stdio allowlist to Codex's explicit -c overrides."""
    require(not call.tools and call.workdir and call.mcp_tools,
            "MCP calls need a workdir and explicit tools, without general tools")
    allowed = {}
    for name in call.mcp_tools:
        parts = name.split("__")
        require(len(parts) == 3 and parts[0] == "mcp" and parts[1] in call.mcp_servers
                and all(p.replace("_", "").replace("-", "").isalnum() for p in parts[1:]),
                "Invalid MCP tool identity")
        allowed.setdefault(parts[1], []).append(parts[2])
    require(set(allowed) == set(call.mcp_servers), "Every MCP server needs an explicit tool allowlist")
    args = []
    for server, spec in call.mcp_servers.items():
        require(isinstance(spec, dict) and set(spec) <= {"command", "args"}
                and isinstance(spec.get("command"), str)
                and isinstance(spec.get("args", []), list)
                and all(isinstance(arg, str) for arg in spec.get("args", [])),
                "Codex MCP profile requires an explicit stdio command and argument list")
        config = {**spec, "cwd": str(call.workdir.resolve()), "enabled": True, "required": True,
                  "enabled_tools": allowed[server], "startup_timeout_sec": 30, "tool_timeout_sec": 90}
        for key, value in config.items():
            args += ["-c", f"mcp_servers.{server}.{key}={json.dumps(value)}"]
        for tool in allowed[server]:
            args += ["-c", f'mcp_servers.{server}.tools.{tool}.approval_mode="approve"']
    return args


def _codex_parse(events, settings, home: Path, mcp_tools=(), workspace=False):
    items = [e.get("item", {}).get("type") for e in events if e.get("type", "").startswith("item.")]
    usage = next((e.get("usage") for e in reversed(events) if e.get("type") == "turn.completed"), None)
    problems = []
    if not any(e.get("type") == "turn.completed" for e in events):
        errors = [e.get("message") or e.get("error") for e in events if e.get("type") in ("error", "turn.failed")]
        problems.append(f"turn not completed: {str(errors)[:600]}")
    tool_calls = [e["item"] for e in events if e.get("type", "").startswith("item.")
                  and e.get("item", {}).get("type") == "mcp_tool_call"]
    allowed_items = {"command_execution", "file_change", "image_view"} if workspace else set()
    forbidden = [i for i in items if i in CODEX_FORBIDDEN_ITEMS and i != "mcp_tool_call" and i not in allowed_items]
    for item in tool_calls:
        identity = f"mcp__{item.get('server')}__{item.get('tool')}"
        if identity not in mcp_tools:
            forbidden.append(identity)
    if forbidden:
        problems.append(f"forbidden items {forbidden}")
    output = None
    last = home / "last.json"
    if workspace:
        if not last.is_file() or not last.read_text().strip():
            problems.append("no final workspace delivery message")
        local_tools = [e['item'] for e in events if e.get('type') == 'item.completed'
                       and e.get('item', {}).get('type') in allowed_items]
        if local_tools and all(i.get('status') == 'failed' for i in local_tools):
            problems.append("all workspace tools failed; no executable file delivery")
    if (not workspace or (home / 'schema.json').exists()) and last.exists():
        try:
            output = json.loads(last.read_text())
            schema_path = home / "schema.json"
            if schema_path.exists() and json.loads(schema_path.read_text()) == _codex_schema(None):
                if not isinstance(output, dict) or set(output) != {"result_json"} or not isinstance(output["result_json"], str):
                    problems.append("invalid Codex result_json envelope")
                    output = None
                else:
                    output = json.loads(output["result_json"])
        except json.JSONDecodeError:
            problems.append("last message is not JSON")
    elif not workspace:
        problems.append("no last message")
    thread = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
    receipt = {"actual_model": None, "requested_model": settings["model"], "model_attested": False,
               "real_model": bool(thread or usage),
               "model_attestation_note": "codex exec emits no model event; only the requested --model is known",
               "session_id": thread, "usage": usage, "items": sorted(set(i for i in items if i)),
               "mcp_tools_called": sorted({f"mcp__{i.get('server')}__{i.get('tool')}" for i in tool_calls})}
    return output, problems, receipt


# --------------------------------------------------------------------- fixture

def fill_schema(schema: dict, hints: dict | None = None):
    """A deterministic, schema-valid placeholder. Used only by the fixture transport.

    `hints` supplies values the schema cannot express but the contract still
    requires (for example the prescribed evidence frame indices).
    """
    hints = hints or {}
    # Fixture counts are zero, so the first variant supplies the required structure and part names.
    if "oneOf" in schema:
        return fill_schema(schema["oneOf"][0], hints)
    if "enum" in schema:
        options = list(schema["enum"])
        return "PASS" if "PASS" in options else options[0]
    kind = schema.get("type")
    if kind == "object":
        return {name: fill_schema(sub, hints.get(name) if isinstance(hints.get(name), dict) else None)
                for name, sub in schema.get("properties", {}).items()}
    if kind == "array":
        given = hints.get("_items")
        if given is not None:
            return list(given)
        items = schema.get("items", {})
        return [fill_schema(items)] if schema.get("minItems") else []
    if kind == "boolean":
        return True
    if kind in ("integer", "number"):
        return 0
    if kind == "string":
        # Fill to the schema minimum so length constraints hold without a model.
        return "fixture placeholder"[:max(schema.get("minLength", 1), 1)].ljust(schema.get("minLength", 1))
    return None


def _fixture(call: AgentCall, settings: dict, home: Path, images: list) -> tuple:
    """Deterministic stand-in for the real transports: no process, no model, no cost.

    `fixture_output` (a JSON file, or a dict keyed by role) replaces the schema
    placeholder, so tests can drive a builder or a REWORK verdict on CPU.
    """
    given = settings.get("fixture_output")
    if isinstance(given, dict):
        given = given.get(call.role)
    if call.workdir is not None and call.schema is None:
        # Directory fixtures stage program files and notes. Structured reviews still use the schema below.
        record = json.loads(Path(given).read_text()) if given else {}
        page = Path(call.workdir) / "program"
        page.mkdir(parents=True, exist_ok=True)
        for f in record.get("files") or []:
            (page / f["path"]).write_text(f["content"])
        for name, content in (record.get("workspace_files") or {}).items():
            # Files anywhere in the directory (a session builder writes trace.json, measure.py, ...).
            target = Path(call.workdir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content if isinstance(content, str) else json.dumps(content))
        # A recorded builder reply contains the fields for notes.json at the top level.
        notes = {k: record[k] for k in ("notes", "refinements", "self_review") if k in record}
        if isinstance(notes.get("notes"), str):
            notes["notes"] = {"text": notes["notes"]}
        if notes:
            (Path(call.workdir) / "notes.json").write_text(json.dumps(notes))
        return {}, [], {"actual_model": "fixture", "real_model": False,
                        "fixture_output": str(given) if given else None,
                        "note": "Recorded fixture output written into the work directory."}
    if given:
        output = json.loads(Path(given).read_text())
        return output, [], {"actual_model": "fixture", "real_model": False, "fixture_output": str(given),
                            "note": "Recorded fixture output; never a real review or proposal."}
    hints = dict(settings.get("fixture_hints") or {})
    # A video review must cite exactly the prescribed frames, which the schema cannot state.
    frames = hints.pop("evidence_frames", None)
    output = fill_schema(call.schema, hints) if call.schema is not None else {}
    if frames is not None and "evidence_frames" in output:
        output["evidence_frames"] = sorted(frames)
    # Simulate processing time or a stalled service for scheduler tests.
    stall = settings.get("fixture_stall_file")
    while stall and Path(stall).exists():
        time.sleep(0.05)
    if settings.get("fixture_delay_seconds"):
        time.sleep(float(settings["fixture_delay_seconds"]))
    # Restrict REWORK to named checks and, optionally, prompts matching all supplied substrings.
    when = settings.get("fixture_rework_when")
    applies = when is None or any(all(part in call.prompt for part in group) for group in when)
    rework = [c for c in settings.get("fixture_rework", []) if applies and isinstance(output.get("checks"), dict)
              and c in output["checks"]]
    for check in rework:
        output["checks"][check] = "REWORK"
    if rework and "verdict" in output:
        output["verdict"] = "REWORK"
    if "repair_instruction" in output:
        output["repair_instruction"] = ("Render the required target structure and state."
                                         if output.get("verdict") == "REWORK" else "")
    if isinstance(output.get("defects"), list) and isinstance(output.get("checks"), dict):
        # Placeholder defects (fixture_hints) belong only to checks this call actually failed.
        output["defects"] = [d for d in output["defects"]
                             if not isinstance(d, dict) or output["checks"].get(d.get("check")) == "REWORK"]
    details = {"actual_model": "fixture", "real_model": False,
               "note": "Deterministic placeholder; never a real review or proposal."}
    # Exercise watchdog outcomes without launching a process.
    if settings.get("fixture_ending"):
        details["ending"] = {"kind": settings["fixture_ending"], "fixture": True}
    return output, [], details


# ------------------------------------------------------------------ supervise a live call

def _evidence_bytes(paths):
    """Bytes of evidence a running child has written: its event stream and its stderr."""
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def _stop(child):
    """Stop a call that is going nowhere, so its process does not outlive the verdict."""
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def _generating(path: Path) -> bool:
    """Whether Codex reports reasoning, a message or a tool call."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 8192))
            tail = stream.read()
    except OSError:
        return False
    # Tool activity proves the first model response happened, even when a long
    # tool result pushed its earlier agent_message out of this bounded tail.
    for line in tail.splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if (event.get('type') in ('item.started', 'item.updated', 'item.completed')
                and event.get('item', {}).get('type') in
                {'agent_message', 'reasoning', 'command_execution', 'file_change', 'image_view', 'mcp_tool_call'}):
            return True
    return False


def _supervise(argv, stdin, env, home, folder: Path, settings: dict, cwd=None):
    """Run one CLI process group and preserve evidence for timeout settlement."""
    stall = float(settings.get("stall_seconds", STALL_SECONDS))
    first_answer = max(stall, float(settings.get("first_answer_seconds", FIRST_ANSWER_SECONDS)))
    answer = max(stall, float(settings.get("answer_seconds", ANSWER_SECONDS)))
    timeout = float(settings.get("timeout_seconds") or 0)
    poll = min(2.0, max(0.02, stall / 20)) if stall > 0 else 1.0
    folder.mkdir(parents=True, exist_ok=True)
    events, stderr = folder / "events.jsonl", folder / "stderr.log"
    with (
        events.open("wb") as out,
        stderr.open("wb") as err,
        tempfile.TemporaryFile(dir=home) as prompt,
    ):
        prompt.write(stdin or b"")
        prompt.seek(0)
        child = subprocess.Popen(argv, stdin=prompt, stdout=out, stderr=err,
                                 env=env, cwd=cwd, start_new_session=True)
        started = last = time.monotonic()
        observed = 0
        generating = False
        try:
            while child.poll() is None:
                clock = time.monotonic()
                current = _evidence_bytes((events, stderr))
                if current > observed:
                    observed, last = current, clock
                    generating = generating or _generating(events)
                silent, elapsed = clock - last, clock - started
                window = answer if generating else first_answer
                if timeout and elapsed >= timeout:
                    _stop(child)
                    return None, {"kind": "timeout", "timeout_seconds": timeout,
                                  "evidence_bytes": observed, "elapsed_seconds": round(elapsed, 1)}
                if stall > 0 and silent >= window:
                    _stop(child)
                    return None, {"kind": "stalled", "stall_seconds": window, "generating": generating,
                                  "silent_seconds": round(silent, 1), "evidence_bytes": observed,
                                  "elapsed_seconds": round(elapsed, 1)}
                time.sleep(poll)
            return child, None
        except BaseException:
            _stop(child)
            raise


def _ending_text(ending: dict) -> str:
    """One line a future reader of the receipt can act on, without the log beside it."""
    kind = ending["kind"]
    if kind == "stalled":
        return (f"stalled: no new evidence for {ending.get('silent_seconds', '?')} s "
                f"(stall_seconds {ending.get('stall_seconds', '?')}, {ending.get('evidence_bytes', 0)} bytes "
                "of events/stderr); "
                "execution failed, not a quality verdict; the remote result is unknown — settle before a new call")
    if kind == "timeout":
        return (f"timeout: the call hit timeout_seconds {float(ending['timeout_seconds']):.0f} "
                f"({ending.get('evidence_bytes', 0)} bytes of events/stderr); the model may have run — "
                "reconcile before resending")
    retries = ending.get("api_retries")
    return (f"api_retry_storm: the CLI reported {retries} api_retry events inside this one send and "
            f"produced no answer ({ending.get('evidence_bytes', 0)} bytes of events/stderr); "
            "the gateway was not answering — a technical failure, safe to retry")


# ------------------------------------------------------------------------ run

def run(call: AgentCall, settings: dict, folder: Path) -> AgentResult:
    """Execute one call; write invocation/events/receipt under `folder`."""
    transport = settings["transport"]
    require(not call.resume_from or call.persist_session, 'Resume requires persistent session mode')
    binding = request_binding(call, settings)
    require(transport in ("codex", "fixture"), f"Unsupported agent transport: {transport}")
    folder.mkdir(parents=True, exist_ok=True)
    images = normalize_images(call.images, folder / "images", settings.get("max_image_side", 1568),
                              max_images=settings.get("max_images", MAX_IMAGES),
                              max_bytes=settings.get("max_image_bytes", MAX_IMAGE_BYTES))
    root = Path(settings.get("temp_root") or tempfile.gettempdir()).resolve()
    require(not root.is_relative_to(repo_root()), "Agent temp_root must be outside the repository")
    home = Path(tempfile.mkdtemp(prefix=f"wh-agent-{transport}-", dir=root))
    os.chmod(home, 0o700)
    # Keep the editable workspace separate from the private CLI home.
    cwd = Path(call.workdir).resolve() if call.workdir else home
    if settings.get("sandbox") and not call.workdir:
        cwd = Path(tempfile.mkdtemp(prefix="wh-task-", dir=root))
        (cwd / "outputs").mkdir()
    status, started, cleanup, ending = None, time.monotonic(), "removed", None
    details, session_state = {}, None
    sandbox_fact = {"kind": "none", "os_enforced": False, "network_isolated": False}
    try:
        if call.persist_session and transport != 'fixture':
            from . import sessions
            require(call.workdir and call.tools and not call.mcp_servers,
                    'Persistent sessions require a local-tool workspace')
            sessions.restore(call, settings, home, binding)
        fixture = transport == "fixture"
        identity = None
        if fixture:
            output, problems, details = _fixture(call, settings, home, images)
            argv, env, stdin = [], {}, None
        else:
            argv, env, stdin = _codex(call, settings, home, images)
            identity = binary_identity(argv[0])
        from .profiles import tool_mode
        logged = [a if not a.startswith("{") else "<inline schema>" for a in argv]
        write(folder / "invocation.json", {"transport": transport, "role": call.role, "argv": logged,
                                           "env": _redacted(env, settings), "cwd": str(cwd), "images": images,
                                           "binary": identity, "templates": call.templates, "automatic_retry": False,
                                           "mcp_servers": call.mcp_servers, "mcp_tools": call.mcp_tools,
                                           "tool_mode": tool_mode(call),
                                           "request": binding,
                                           "input": {"system": call.system, "prompt": call.prompt, "schema": call.schema},
                                           "at": now()})
        started = time.monotonic()
        completed = None
        if fixture:
            (folder / "events.jsonl").write_bytes(b"")
            (folder / "stderr.log").write_bytes(b"")
        else:
            from .sandbox import wrap, SandboxUnavailable
            try:
                protected = [home / "schema.json", *(Path(row["path"]) for row in images)]
                from .profiles import runtime_paths
                runtime = runtime_paths(call, settings, argv[0]) if settings.get("sandbox") else []
                if runtime:
                    # Codex resolves its companion host through PATH; mounting it without
                    # putting its directory on PATH leaves tool calls silently unusable.
                    env["PATH"] = ':'.join(dict.fromkeys(str(Path(p).parent) for p in runtime)) + ":" + env["PATH"]
                probe = ({"probe_command": [argv[0], "--version"], "probe_env": env}
                         if settings.get("sandbox") else {})
                actual_argv, sandbox_fact = wrap(argv, settings, home=home, workdir=cwd,
                                                 input_paths=protected, runtime_paths=runtime, **probe)
                if sandbox_fact.get("cli_probe"):
                    identity = sandbox_fact["cli_probe"].pop("stdout").strip()
                    match = re.search(r"(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?)", identity)
                    if not match:
                        raise SandboxUnavailable(
                            "AGENT_STARTUP_UNAVAILABLE: Codex probe printed no version identity: "
                            + identity[:200])
                    sandbox_fact["cli_probe"]["version"] = match.group(1)
                if settings.get('sandbox') and tool_mode(call) == 'local':
                    # Version startup alone does not exercise the shell's nested sandbox.
                    # Probe it before a paid request, inside the identical outer mounts.
                    probe_code = 'import aura; '
                    if settings.get('workspace_local_services'):
                        probe_code += 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); s.listen(); s.close(); '
                    probe_code += 'print("worldharness-tool-probe-ok")'
                    command = ([settings['workspace_python'], '-c', probe_code]
                        if settings.get('workspace_python') else ['/bin/printf', 'worldharness-tool-probe-ok'])
                    network = settings.get('config', {}).get('sandbox_workspace_write.network_access')
                    permission = 'worldharness_probe' if network is not None else ':workspace'
                    tool_probe = [argv[0], 'sandbox', '-P', permission, '--cd', str(cwd)]
                    if network is not None:
                        # Built-in :workspace ignores legacy network overrides in `sandbox`.
                        # Derive its named equivalent with the same network policy as `exec`.
                        tool_probe += ['-c', 'permissions.worldharness_probe.extends=":workspace"',
                            '-c', 'permissions.worldharness_probe.network.enabled=' + json.dumps(network)]
                    tool_probe += ['--', *command]
                    _, checked = wrap(argv, settings, home=home, workdir=cwd,
                        input_paths=protected, runtime_paths=runtime, probe_command=tool_probe, probe_env=env)
                    result = checked['cli_probe']
                    if result.pop('stdout').strip() != 'worldharness-tool-probe-ok':
                        raise SandboxUnavailable('AGENT_TOOL_STARTUP_UNAVAILABLE: nested shell probe did not execute')
                    sandbox_fact['local_tool_probe'] = result
            except (ValueError, OSError) as error:
                # wrap() has not launched the model CLI. Configuration/mount
                # refusal is a definite pre-send failure, never an unknown bill.
                sandbox_fact = {'kind': 'bubblewrap', 'os_enforced': False, 'unavailable': True,
                                'network_isolated': False, 'error': str(error), 'model_request_sent': False}
                output, problems, details, status = None, [str(error)], {'sandbox': sandbox_fact}, 'FAILED'
                completed = None
            else:
                invocation = read(folder / 'invocation.json')
                invocation['sandbox'] = sandbox_fact
                invocation['runtime_files'] = [artifact(path) for path in runtime]
                write(folder / 'invocation.json', invocation)
                completed, ending = _supervise(actual_argv, stdin, env, home, folder, settings, cwd=cwd)
        events = []
        if not (folder / "events.jsonl").exists():
            (folder / "events.jsonl").write_bytes(b"")
        for line in (folder / "events.jsonl").read_text(errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if fixture and details.get("ending"):
            ending = details["ending"]
            output, problems = None, [_ending_text(ending)]
            status = "UNCERTAIN" if ending["kind"] in ("timeout", "stalled") else "FAILED"
        if not fixture and not sandbox_fact.get("unavailable"):
            output, problems, details = _codex_parse(events, settings, home, mcp_tools=call.mcp_tools,
                                                     workspace=call.schema is None or call.workspace)
            if output is not None and call.schema is not None:
                from ..contracts import validate_json
                try:
                    validate_json(output, call.schema)
                except (ValueError, KeyError, TypeError) as error:
                    problems.append("Invalid Codex task output: " + str(error)[:600])
            if call.resume_from:
                from ..core import verify
                if details.get('session_id') != read(verify(call.resume_from))['session_id']:
                    problems.append('Resumed CLI returned a different session identity')
            if ending is not None:
                ending.setdefault("elapsed_seconds", round(time.monotonic() - started, 1))
                details["ending"] = ending
                terminal = any(e.get("type") in ("turn.completed", "turn.failed") for e in events)
                if terminal:
                    # A complete terminal reply outranks the watchdog: the CLI may have stalled
                    # after writing its answer. Preserve parsed identity/tool/schema checks.
                    status = "SUCCEEDED" if not problems and (output is not None or call.schema is None) else "FAILED"
                    details["settled_terminal_reply"] = True
                else:
                    output, problems = None, [_ending_text(ending)]
                    status = "UNCERTAIN" if ending["kind"] in ("timeout", "stalled") else "FAILED"
            elif completed.returncode != 0:
                problems.append(f"exit code {completed.returncode}")
    except subprocess.TimeoutExpired:
        # A timeout after launch leaves the remote outcome uncertain.
        output, problems, details, status = None, [_ending_text({"kind": "timeout", "timeout_seconds": 0})], {}, \
            "UNCERTAIN"
    finally:
        try:
            if call.persist_session and transport != 'fixture' and details.get('session_id'):
                session_state = sessions.snapshot(home, folder, transport, details['session_id'])
        finally:
            shutil.rmtree(home, ignore_errors=True)
            if settings.get("sandbox") and not call.workdir:
                shutil.rmtree(cwd, ignore_errors=True)
            if home.exists():
                cleanup = f"left on disk: {home}"
    if call.persist_session and transport != 'fixture' and not session_state and not problems:
        problems.append('CLI did not persist a resumable conversation transcript')
        if status == 'SUCCEEDED':
            status = 'FAILED'
    status = status or ("SUCCEEDED" if not problems else "FAILED")
    if ending:
        receipt_extra = {"ending": ending}
    else:
        receipt_extra = {}
    receipt = {"schema": "worldharness-agent-receipt-v1", "transport": transport, "role": call.role, "sandbox": sandbox_fact,
               "request": binding,
               "session_state": session_state,
               "requested_model": settings.get("model", transport), "status": status, "problems": problems,
               "elapsed_seconds": round(time.monotonic() - started, 3), "home_cleanup": cleanup,
               "templates": call.templates, **details, **receipt_extra,
               "schema_sha256": (__import__("hashlib").sha256(json.dumps(call.schema, sort_keys=True).encode()).hexdigest()
                                 if call.schema is not None else None)}
    receipt['invocation'] = artifact((folder / 'invocation.json').resolve())
    if output is not None:
        write(folder / "output.json", output)
        receipt['output'] = artifact((folder / 'output.json').resolve())
    write(folder / "receipt.json", receipt)
    return AgentResult(status=status, output=output if status == "SUCCEEDED" else None, receipt=receipt)


def _probe_version(binary, sandbox):
    """Run the CLI in a disposable sandbox without credentials or user configuration."""
    from .sandbox import wrap
    with tempfile.TemporaryDirectory(prefix="wh-doctor-") as folder:
        home, work = Path(folder) / "home", Path(folder) / "work"
        home.mkdir()
        work.mkdir()
        env = _env(home, {}, {"CODEX_HOME": str(home / "codex-home")}, binary)
        command = [binary, "--version"]
        _, facts = wrap(command, {"sandbox": sandbox}, home=home, workdir=work,
                        probe_command=command, probe_env=env)
        match = re.search(r"codex-cli (\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?)", facts["cli_probe"]["stdout"])
        require(match, "Expected the Codex CLI. Set codex.binary to its native executable")
        return match.group(1)


def check_profile(settings: dict, role: str | None) -> dict:
    """Check local files and credential references without launching a subprocess."""
    report = {"transport": settings.get("transport"), "model": settings.get("model")}
    problems = []
    report["problems"] = problems
    if report["transport"] == "fixture":
        return report
    if report["transport"] != "codex":
        problems.append("Production agents require transport=codex")
        return report
    if not str(report["model"] or "").strip():
        problems.append("Set codex.model or a per-role model")
    sandbox = settings.get("sandbox") or {}
    try:
        report["binary"] = _codex_binary(settings.get("binary", "codex"))
        require(sandbox.get("kind") == "bubblewrap", "Configure a Bubblewrap sandbox for Codex")
        helper = Path(sandbox.get("binary") or "")
        require(helper.is_file() and os.access(helper, os.X_OK), "Configure an executable codex.sandbox.binary (bwrap)")
    except Exception as error:  # noqa: BLE001
        report["binary_error"] = str(error)
    if report.get("binary_error"):
        problems.append(report["binary_error"])
    for name, spec in settings.get("credentials", {}).items():
        try:
            read_secret(spec.get("key_env", name), spec.get("key_file"))
            report[f"credential:{name}"] = "present"
        except Exception as error:  # noqa: BLE001
            report[f"credential:{name}"] = str(error)
            problems.append(str(error))
    if settings.get("auth_file"):
        problems.append("Use a CODEX_API_KEY credential reference for Codex automation")
    if report.get("binary"):
        companion = Path(report["binary"]).with_name("codex-code-mode-host")
        report["tool_runtime"] = {"available": companion.is_file() and os.access(companion, os.X_OK),
                                  "path": str(companion)}
        if role in {"builder", "scene_builder", "proxy_builder", "reviewer"} and not report["tool_runtime"]["available"]:
            problems.append("Missing executable codex-code-mode-host next to the Codex binary")
    env = settings.get("env", {})
    for name in env:
        if name in PROTECTED_ENV:
            problems.append(f"env sets {name}, which carries the isolation")
        elif any(part in name.upper() for part in SECRET_NAME_PARTS):
            problems.append(f"Use a credential reference for {name}")
    if "config_toml" in settings:
        problems.append("config_toml is ignored under --ignore-user-config; use `config`")
    return report


def doctor(settings: dict, *, role=None, probes=None) -> dict:
    """Probe each distinct sandbox once per diagnostic run, even with missing credentials."""
    report = check_profile(settings, role)
    if report.get("binary") and not report.get("binary_error"):
        binary, sandbox = report["binary"], settings["sandbox"]
        cache = probes if probes is not None else {}
        key = (binary, json.dumps(sandbox, sort_keys=True))
        if key not in cache:
            try:
                cache[key] = {"version": _probe_version(binary, sandbox)}
            except (OSError, ValueError) as error:
                cache[key] = {"binary_error": str(error)}
        report.update(cache[key])
        if report.get("binary_error"):
            report["problems"].append(report["binary_error"])
    return report
