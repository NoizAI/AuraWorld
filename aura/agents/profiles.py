"""Capability-derived execution profiles, independent of agent role and output schema.

The caller declares tools; the adapter owns backend feature switches and runtime
dependencies. Filesystem mounts remain the sandbox backend's responsibility.
"""
from pathlib import Path
from copy import deepcopy
import sys

from ..core import require
from ..core.paths import PYTHON_EXECUTABLE


def python_runtime(settings, *, extra_roots=()):
    """Mount Python and its libraries read-only, with a separate writable work directory."""
    result = deepcopy(settings)
    sandbox = result.get("sandbox") or {}
    require(sandbox.get("kind") == "bubblewrap", "Python workspace requires OS isolation")
    roots = [*extra_roots, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
    sandbox["read_roots"] = list(dict.fromkeys([*sandbox.get("read_roots", []), *map(str, roots)]))
    sandbox["write_subdirs"] = list(dict.fromkeys([*sandbox.get("write_subdirs", []), "work"]))
    return result


def python_workspace(settings, workdir, *, local_services=False):
    """Expose the running harness and Python dependencies read-only to a calculation task."""
    source = Path(__file__).resolve().parents[2]
    result = python_runtime(settings, extra_roots=[source / "aura"])
    result['path'] = list(dict.fromkeys([str(Path(PYTHON_EXECUTABLE).parent), *result.get('path', [])]))
    result['workspace_python'] = PYTHON_EXECUTABLE
    result['workspace_local_services']=local_services
    if local_services and result.get('transport') == 'codex':
        config = result.setdefault('config', {})
        require(config.get('sandbox_workspace_write.network_access') is not False,
                'Local rendering services require tool sandbox network access')
        config['sandbox_workspace_write.network_access'] = True
    result.setdefault('env',{}).update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
                                      WORLDHARNESS_DATA=str(Path(workdir)/'work/data'))
    return result


def tool_mode(call):
    if call.mcp_servers or call.mcp_tools:
        require(call.mcp_servers and call.mcp_tools and call.workdir
                and not call.tools and not call.workspace,
                "MCP calls need a workdir and explicit tools, without general tools")
        return "mcp"
    return "local" if call.tools else "structured"


def codex_options(call, settings):
    mode = tool_mode(call)
    require(mode == "structured" or settings.get("config", {}).get("features.code_mode_host") is not False,
            "Codex tool calls require the local code-mode host; do not disable it")
    # Keep CLI credentials and proxies in the transport process. Local shell commands
    # still receive the explicit paths and configuration needed by the workbench.
    excluded = [f"*{name}*" for name in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL",
                                        "COOKIE", "SESSION", "BEARER", "PROXY")]
    excluded.extend(settings.get("credentials", {}))
    options = {"features.code_mode_host": mode != "structured",
               "analytics.enabled": False, "allow_login_shell": False,
               "shell_environment_policy.exclude": excluded}
    if mode == "local":
        return {**options, "approval_policy": "never", "web_search": "disabled", "features.multi_agent": False,
                "features.apps": False, "features.remote_plugin": False, "features.plugins": False,
                "features.hooks": False, "features.skip_host_skill_discovery": True}
    # The same closed native-tool surface serves both image-only JSON calls and
    # bounded MCP calls. MCP server declarations are added from AgentCall only.
    return {**options, "mcp_servers": {}, "approval_policy": "never", "web_search": "disabled",
            "features.view_image": False, "features.shell_tool": False,
            "features.multi_agent": False, "features.code_mode.enabled": False,
            "features.code_mode.excluded_tool_namespaces": ["functions"],
            "features.apps": False, "features.remote_plugin": False,
            "features.plugins": False, "features.hooks": False, "features.goals": False,
            "features.browser_use": False, "features.computer_use": False,
            "features.image_generation": False, "features.skill_search": False,
            "features.skip_host_skill_discovery": True}


def runtime_paths(call, settings, binary):
    """Exact companion executables needed inside an OS sandbox, never a parent tree."""
    if settings["transport"] != "codex" or tool_mode(call) == "structured":
        return []
    host = Path(binary).resolve().with_name("codex-code-mode-host")
    require(host.is_file(), "Pinned Codex tool runtime is missing codex-code-mode-host")
    runtime = [host]
    sandbox = settings.get('sandbox') or {}
    if tool_mode(call) == 'local' and sandbox.get('kind') == 'bubblewrap':
        helper = Path(sandbox.get('binary', '')).resolve()
        require(helper.is_file() and helper.name == 'bwrap',
                'Codex local tool sandbox requires the configured bwrap executable')
        runtime.append(helper)
        bundled = host.parent.parent / "codex-resources" / "bwrap"
        if bundled.is_file():
            runtime.append(bundled)
    return runtime
