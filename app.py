"""Local AI CAD Agent web server.

A small Flask app that hosts a chat UI, a Three.js preview viewer, and
the project/revision APIs the agent loop needs.

The HTTP route surface lives in :mod:`routes` as five Flask blueprints
(projects / agent / render / review / revisions). ``create_app`` is a
pure orchestrator: it wires configuration, mounts the blueprints,
attaches the global ``before_request`` (cross-origin guard) /
``after_request`` (security and cache headers) / error-handler hooks, and
returns the assembled :class:`flask.Flask` instance. No route
definitions live here — that lets each blueprint be unit-tested at
``Blueprint`` granularity without standing up the entire application
container.
"""
from __future__ import annotations

import ipaddress
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from agent.conversation import ConversationStore
from agent.core import AgentRunner
from agent.io import utc_now_iso
from agent.locks import KeyedRLockRegistry
from agent.settings import Settings, bare_hostname, load_settings
from agent.tools.process_runner import set_global_max_parallel_builds

# Re-export the project name pattern, blueprint registry, and the SSE
# queue size so existing callers (``tests`` modules, ``run.sh``) that
# import these symbols from ``app`` keep working. The runtime helpers
# themselves now live in :mod:`routes`.
from routes import (  # noqa: F401  (re-export)
    HISTORY_EVENT_TYPES,
    INFO_EVENT_TYPES,
    PROJECT_NAME_RE,
    SSE_QUEUE_SIZE,
    agent_bp,
    projects_bp,
    render_bp,
    review_bp,
    revisions_bp,
)

# Host name classification for the ``before_request`` guard (defined inline
# here because it must run before any blueprint route).
_WILDCARD_BINDS = frozenset({"0.0.0.0", "::", ""})
_LOCAL_BINDS = frozenset({"localhost", "127.0.0.1", "::1"})
_ALLOWED_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


_GLOBAL_SSE_EVENTS = frozenset({
    "project_created",
    "project_deleted",
    "project_renamed",
    "stream_reset",
})


@dataclass(eq=False)
class _Subscriber:
    """One SSE connection. ``project`` scopes delivery (``None`` = every event)."""

    queue: queue.Queue[dict[str, Any] | None]
    project: str | None = None


class EventBus:
    """In-process fan-out for the browser client(s).

    Project-scoped subscribers only receive events whose ``project`` (or
    ``old_project`` for renames) matches, plus ``_GLOBAL_SSE_EVENTS``.
    """

    def __init__(self, settings: Settings, app: Flask | None = None) -> None:
        self.settings = settings
        self.app = app
        self._subscribers: list[_Subscriber] = []
        self._lock = threading.Lock()

    def _workspace_root(self) -> Path:
        if self.app is not None:
            try:
                current = self.app.config.get("SETTINGS")
                if current is not None:
                    return current.workspace_root
            except Exception:  # noqa: BLE001, S110 - fall back to startup settings
                pass
        return self.settings.workspace_root

    def publish(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        transient: bool = False,
    ) -> None:
        # Transient events are delivered to live subscribers but never
        # appended to the conversation log. Used for terminal status events
        # (completed/failed) that exist solely to clear the UI's thinking
        # indicator and must not displace the canonical assistant message
        # that just preceded them.
        if not transient and event_type in HISTORY_EVENT_TYPES:
            project = data.get("project")
            if isinstance(project, str) and project:
                project_dir = self._workspace_root() / project
                if project_dir.is_dir():
                    # Route through the central conversation writer so the
                    # EventBus status path and ``ConversationStore.append``
                    # share one lock and one append handle. Routing through
                    # a single writer also removes the file-handle schema
                    # drift risk where LLM context and SSE history could
                    # silently fall out of sync.
                    ConversationStore.append_event(
                        project_dir, event_type, data, timestamp=utc_now_iso()
                    )
        event = {"type": event_type, "data": data}
        target_project = data.get("project") if isinstance(data, dict) else None
        old_project = data.get("old_project") if isinstance(data, dict) else None
        is_global = event_type in _GLOBAL_SSE_EVENTS

        with self._lock:
            subscribers = list(self._subscribers)
        stale: list[_Subscriber] = []
        for sub in subscribers:
            if (
                not is_global
                and sub.project is not None
                and sub.project != target_project
                and sub.project != old_project
            ):
                continue
            try:
                sub.queue.put_nowait(event)
            except queue.Full:
                stale.append(sub)
        if stale:
            with self._lock:
                for sub in stale:
                    if sub in self._subscribers:
                        self._subscribers.remove(sub)
                    while True:
                        try:
                            sub.queue.get_nowait()
                        except queue.Empty:
                            break
                    sub.queue.put_nowait({"type": "stream_reset", "data": {}})
                    sub.queue.put_nowait(None)

    def subscribe(self, project: str | None = None) -> queue.Queue[dict[str, Any] | None]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=SSE_QUEUE_SIZE)
        sub = _Subscriber(queue=q, project=project.strip() if project else None)
        with self._lock:
            self._subscribers.append(sub)
        return q

    def unsubscribe(self, subscriber: queue.Queue[dict[str, Any] | None]) -> None:
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s.queue is not subscriber]


def create_app(settings: Settings | None = None) -> Flask:
    """Build and return a fully wired :class:`flask.Flask` instance.

    Acts as the orchestrator: configures the app, mounts the route
    blueprints from :mod:`routes`, and attaches the global
    ``before_request`` / ``after_request`` / error-handler hooks. No
    route handlers live here; that lets blueprints be tested in
    isolation and keeps this function's responsibility narrow.
    """
    load_dotenv(Path(__file__).resolve().with_name(".env"))
    settings = settings or load_settings()
    settings.workspace_root.mkdir(parents=True, exist_ok=True)
    set_global_max_parallel_builds(settings.agent_max_parallel_builds)
    app = Flask(__name__)
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    app.config["MAX_CONTENT_LENGTH"] = 52 * 1024 * 1024
    app.config["SETTINGS"] = settings
    bus = EventBus(settings, app)
    app.config["EVENT_BUS"] = bus
    app.config["AGENT_RUNNER"] = AgentRunner(settings, bus.publish)
    app.config["PROJECT_LOCKS_REGISTRY"] = KeyedRLockRegistry()

    # Mount route blueprints. The order is cosmetic (Flask dispatches by
    # URL pattern, not registration order) but groups the lifecycle
    # blueprint first so unrelated blueprints have access to project
    # locks via the shared ``current_app`` config.
    app.register_blueprint(projects_bp)
    app.register_blueprint(agent_bp)
    app.register_blueprint(render_bp)
    app.register_blueprint(review_bp)
    app.register_blueprint(revisions_bp)

    @app.after_request
    def add_default_headers(response):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "worker-src 'self' blob:; "
            "connect-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; "
            "script-src 'self' 'unsafe-inline'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'",
        )
        if response.is_json:
            # A page reopened with "Back" would otherwise show old answers without asking.
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    bind_host = bare_hostname(settings.host)

    def host_allowed(name: str) -> bool:
        """Loopback, listed and bound names; with a wildcard bind also private network addresses."""
        if name in _LOCAL_BINDS or name in settings.server_allowed_hosts:
            return True
        if settings.host not in _WILDCARD_BINDS:
            return name == bind_host
        try:
            return not ipaddress.ip_address(name).is_global
        except ValueError:
            return False  # a host name that is not listed

    @app.before_request
    def validate_origin():
        """Reject foreign host names and cross-origin changes.

        Every request must name an allowed host, so that a website cannot read
        the projects through DNS rebinding. State-changing requests must also
        come from that host or from another allowed one. Browsers always send
        ``Host``; a request without it (a script) is accepted.

        Simple form POSTs from another site may arrive without ``Origin``, so
        without it they are accepted on loopback names only.
        """
        host = request.headers.get("Host", "")
        host_name = bare_hostname(host)
        if host and not host_allowed(host_name):
            message = (
                f"Host name '{host_name}' is not allowed. "
                "Add it to server.allowed_hosts in config.yaml."
            )
            return jsonify({"error": message}), 403
        if request.method in _ALLOWED_METHODS:
            return None

        origin = request.headers.get("Origin")
        if origin is not None:
            origin_name = bare_hostname(origin)
            same = origin_name == host_name
            if origin == "null" or not (same or (host_allowed(origin_name) and host_allowed(host_name))):
                return jsonify({"error": "Cross-origin requests are not allowed."}), 403
            return None

        content_type = (request.content_type or "").split(";", 1)[0].strip().lower()
        is_form_post = request.method == "POST" and content_type in {
            "application/x-www-form-urlencoded",
            "multipart/form-data",
            "text/plain",
        }
        if is_form_post and host_name and host_name not in _LOCAL_BINDS:
            return jsonify({"error": "Cross-origin requests are not allowed."}), 403
        return None

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(_error):
        return jsonify({"error": "The request is too large; upload at most five 10 MB images."}), 413

    @app.errorhandler(HTTPException)
    def http_exception(error):
        # Werkzeug HTTPException subclasses carry their own status code and
        # description (404 for missing project, 405 for wrong method, etc.).
        # Returning JSON instead of the default HTML page keeps the API
        # contract consistent for the bundled UI/JS, which expects every
        # response — including errors — to be JSON-parseable.
        response = jsonify(
            {
                "error": error.description or error.name,
                "status": error.code,
            }
        )
        return response, error.code or 500

    @app.errorhandler(Exception)
    def unhandled_exception(error):
        # Any other exception (KeyError, AttributeError, lock acquisition
        # failure, serialization bug, …) is rendered as JSON so the
        # JavaScript client never sees an HTML 500 page. The generic body
        # hides internals from the user; the full traceback is logged
        # server-side via Flask's logger for the operator.
        app.logger.exception("Unhandled exception in Flask route")
        return jsonify(
            {
                "error": "Internal server error.",
                "type": type(error).__name__,
            }
        ), 500

    return app


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().with_name(".env"))
    current_settings = load_settings()
    create_app(current_settings).run(host=current_settings.host, port=current_settings.port, debug=False, threaded=True)
