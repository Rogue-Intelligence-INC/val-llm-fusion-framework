"""HTTP API: pipeline jobs in, baked Valhalla models out."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from valhalla_server import answer_policy, config, evidence, internal, model_binding, runtime, tenancy
from valhalla_server.config import API_KEY, HOST, PORT
from valhalla_server.sessions import DEFAULT_SESSION, SessionKey, valid_session_id
from valhalla_server.hybrid import ABSTAIN_TEXT
from valhalla_server.inference import _materialize  # kept as a test hook; official routes must not call it
from valhalla_server.model_binding import UnboundModelError
from valhalla_server.pipeline import job_status, list_models, start_pipeline

# Media ingest carries base64 wav/png items; the engine's own limit is
# 32MB, so the gateway admits the same (chat bodies stay tiny in practice).
MAX_BODY = 33_554_432

# Operator-only endpoints: raw engine passthrough (could read/write any
# session), model building and decode-head deployment. Tenant keys get 403.
ADMIN_GET = ("/v1/runtime", "/v1/decode-heads", "/v1/jobs/", "/v1/admin/")
ADMIN_POST = ("/v1/infer", "/v1/modelops", "/v1/pipeline", "/v1/decode-heads/")

_gate: tenancy.Gate | None = None


def gate() -> tenancy.Gate:
    global _gate
    if _gate is None:
        _gate = tenancy.Gate(tenancy.KeyStore(config.TENANCY_DB), API_KEY,
                             tenancy.RateLimiter(config.RATE_PER_MIN, config.RATE_BURST))
    return _gate


def configure_gate(new_gate: tenancy.Gate | None) -> None:
    """Swap the auth gate (tests, alternate DB path)."""
    global _gate
    _gate = new_gate


ENGINE_ROUTE_DISABLED = (
    "Official Boost uses one bound model via model_binding and "
    "/v1/evidence/activate + /v1/evidence/ask. "
    "This route no longer materializes or starts a vault / 0.5B engine."
)


def _is_admin_path(path: str, prefixes: tuple[str, ...]) -> bool:
    return any(path == p.rstrip("/") or path.startswith(p) for p in prefixes)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _json_headers(self, status: int, payload: dict, extra: dict | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _principal(self, admin_prefixes: tuple[str, ...], path: str) -> tenancy.Principal | None:
        """Authenticate, enforce admin-only paths, quota and rate limit.
        Sends the error response and returns None when refused."""
        try:
            principal = gate().authenticate(self.headers)
            if _is_admin_path(path, admin_prefixes) and not principal.admin:
                self._json(403, {"error": "这个接口只对运营方开放。"})
                return None
            gate().admit(principal)
            if self.command == "POST":
                gate().charge(principal)
            return principal
        except tenancy.AuthError as exc:
            extra = {}
            if exc.retry_after is not None:
                extra["Retry-After"] = str(max(1, int(exc.retry_after + 0.999)))
            self._json_headers(exc.status, {"error": exc.message}, extra)
            return None

    def _session_id(self, incoming: dict) -> str | None:
        sid = self.headers.get("X-Session-Id")
        if sid is None:
            sid = incoming.get("session_id", DEFAULT_SESSION)
        sid = sid.strip() if isinstance(sid, str) else sid
        if not valid_session_id(sid):
            self._json(400, {"error": "session_id 不合法（字母数字开头，可含 _ . : -，最长 128）。"})
            return None
        return sid

    def _body(self) -> dict | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "请求体为空或过大。"})
            return None
        try:
            incoming = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "请求不是 JSON。"})
            return None
        if not isinstance(incoming, dict):
            self._json(400, {"error": "请求不是 JSON。"})
            return None
        return incoming

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/evidence":
            raw = (config.ROOT / "valhalla_server" / "evidence_panel.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/health":
            self._json(200, {"ok": True, "service": "valhalla-server"})
            return
        principal = self._principal(ADMIN_GET, path)
        if principal is None:
            return
        if path == "/v1/usage":
            if principal.mode == "tenant":
                row = gate().keys.get(principal.key_hash) or {}
                self._json(200, {"tenant": principal.tenant,
                                 "usage": gate().keys.usage(principal.key_hash),
                                 "quota": {"requests": row.get("quota_requests"),
                                           "tokens": row.get("quota_tokens")},
                                 "tokens_are_estimates": True})
            else:
                self._json(200, {"tenant": principal.tenant, "mode": principal.mode,
                                 "usage": gate().keys.usage(principal.key_hash)})
            return
        if path == "/v1/sessions":
            self._json(200, {"tenant": principal.tenant,
                             "data": internal.store().list(principal.tenant)})
            return
        if path == "/v1/runtime":
            self._json(200, runtime.status())
            return
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": list_models()})
            return
        if path == "/v1/decode-heads":
            from valhalla_server import head_server
            from valhalla_server.modelops import list_decode_heads

            self._json(200, {"object": "list", "data": list_decode_heads(),
                             "server": head_server.status()})
            return
        if path.startswith("/v1/jobs/"):
            try:
                self._json(200, job_status(path.rsplit("/", 1)[-1]))
            except KeyError:
                self._json(404, {"error": "没有这个任务。"})
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        principal = self._principal(ADMIN_POST, path)
        if principal is None:
            return
        incoming = self._body()
        if incoming is None:
            return
        if path in {"/v1/evidence/session", "/v1/evidence/activate", "/v1/evidence/ask"}:
            self._evidence(path, principal, incoming)
            return
        if path == "/v1/sessions/delete":
            sid = self._session_id(incoming)
            if sid is None:
                return
            n = internal.store().delete_tenant_session(principal.tenant, sid)
            self._json(200, {"ok": True, "deleted": n, "session_id": sid})
            return
        if path == "/v1/infer":
            self._json(409, {"error": ENGINE_ROUTE_DISABLED})
            return
        if path == "/v1/modelops":
            # Automated chain: decompose -> Fate -> fusion -> bake -> GGUF
            # -> quantize -> deploy decode head -> verify -> register.
            from valhalla_server.modelops import start_modelops

            head_id = incoming.get("model_id") if isinstance(incoming.get("model_id"), str) and incoming["model_id"].strip() else "mistral24-auto-v1"
            base = incoming.get("base_model") if isinstance(incoming.get("base_model"), str) else ""
            if not base:
                self._json(400, {"error": "base_model 必填（HF 模型目录）。"})
                return
            try:
                strength = float(incoming.get("strength", 0.08))
            except (TypeError, ValueError):
                self._json(400, {"error": "strength 需要是数字。"})
                return
            quant = incoming.get("quant") if isinstance(incoming.get("quant"), str) and incoming["quant"].strip() else "Q4_K_M"
            samples = incoming.get("samples") if isinstance(incoming.get("samples"), list) else []
            job = start_modelops(head_id.strip(), base.strip(), strength,
                                 quant.strip(), samples,
                                 bool(incoming.get("deploy", True)))
            self._json(202, job)
            return
        if path.startswith("/v1/decode-heads/") and path.endswith("/deploy"):
            from valhalla_server.modelops import deploy_decode_head

            head_id = path[len("/v1/decode-heads/"):-len("/deploy")].strip("/")
            try:
                self._json(200, deploy_decode_head(head_id))
            except KeyError:
                self._json(404, {"error": "没有这个解码头。先跑 /v1/modelops。"})
            return
        if path == "/v1/media/ingest":
            self._json(409, {"error": ENGINE_ROUTE_DISABLED})
            return
        if path == "/v1/media/ask":
            self._json(409, {"error": ENGINE_ROUTE_DISABLED})
            return
        if path == "/v1/pipeline":
            model_id = incoming.get("model_id") if isinstance(incoming.get("model_id"), str) and incoming["model_id"].strip() else ""
            if not model_id:
                self._json(400, {"error": "model_id 必填。官方路径不再默认 unified-core-v1。"})
                return
            base = incoming.get("base_model") if isinstance(incoming.get("base_model"), str) else ""
            try:
                strength = float(incoming.get("strength", 0.08))
            except (TypeError, ValueError):
                self._json(400, {"error": "strength 需要是数字。"})
                return
            samples = incoming.get("samples") if isinstance(incoming.get("samples"), list) else []
            job = start_pipeline(model_id.strip(), base.strip(), strength, samples)
            self._json(202, job)
            return
        if path == "/v1/chat/completions" or (
            path.startswith("/v1/models/") and path.endswith("/chat/completions")
        ):
            self._json(409, {"error": ENGINE_ROUTE_DISABLED})
            return
        self.send_error(404)
        return

    def _evidence(self, path: str, principal: tenancy.Principal, incoming: dict) -> None:
        # Official LM is model_binding only. Do not default to a baked
        # vault model (unified-core-v1 / valhalla-fused-v1) as the Boost model.
        # incoming "model" is only a workspace / engine-body label.
        model = incoming.get("model")
        if model is None or model == "":
            model = "workspace"
        if not isinstance(model, str) or not model or len(model) > 128 or any(c in model for c in "/\\"):
            self._json(400, {"error": "Invalid model."})
            return
        sid = self._session_id(incoming)
        if sid is None:
            return
        key = evidence.workspace_key(principal.tenant, sid, model)
        question = incoming.get("question")
        if path.endswith("/ask") and (not isinstance(question, str) or not question.strip() or len(question) > 2000):
            self._json(400, {"error": "Enter a question of 1–2000 characters."})
            return
        facets = ()
        api_review = False
        api_feedback = None
        if path.endswith("/ask"):
            from valhalla_server.fate_bundle import parse_facets

            try:
                if incoming.get("answer_policy", evidence.VERIFIED_POLICY) != evidence.VERIFIED_POLICY:
                    raise ValueError("The only evidence answer_policy is fate_verified.")
                api_review = incoming.get("api_review", False)
                if type(api_review) is not bool:
                    raise ValueError("api_review must be a boolean.")
                if "api_feedback" in incoming:
                    api_feedback = incoming["api_feedback"]
                    if type(api_feedback) is not bool or api_review:
                        raise ValueError("api_feedback must be a boolean and cannot be combined with api_review.")
                facets = parse_facets(incoming.get("facets"), question)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
        signal_order = incoming.get("signal_order", False)
        if path.endswith("/activate"):
            if type(signal_order) is not bool:
                self._json(400, {"error": "signal_order must be a boolean."})
                return
            try:
                document = evidence.parse_document(incoming)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
        with internal.session_lock(key):
            try:
                if path.endswith("/session"):
                    result = evidence.status(key)
                elif path.endswith("/ask") and internal.session_for(key) is None:
                    result = evidence.ask(key, None, question)
                elif path.endswith("/activate"):
                    result = evidence.activate(key, None, document, signal_order=signal_order)
                else:
                    result = evidence.ask(key, None, question, facets=facets, api_review=api_review,
                                          api_feedback=api_feedback)
            except UnboundModelError as exc:
                self._json(409, {"error": str(exc)})
                return
            except Exception as exc:
                self.log_error("Evidence request failed: %s", type(exc).__name__)
                self._json(503, {"error": "The evidence request could not be completed."})
                return
        self._json(200, result)


def serve() -> None:
    runtime.install_signal_handlers()
    # Never purge default or old isolated product caches. purge_stale_cache()
    # no-ops on those paths; a brand-new isolated VALHALLA_CACHE may still be cleaned.
    purged = runtime.purge_stale_cache()
    if purged.get("skipped"):
        print(f"cache purge skipped: {purged.get('reason')} path={config.CACHE}")
    elif purged["files"] or purged["dirs"] or purged["failed"]:
        print(f"purged stale plaintext cache: files={purged['files']} dirs={purged['dirs']} "
              f"bytes={purged['bytes']} kept={purged['kept']} failed={len(purged['failed'])}")
    g = gate()
    mode = "tenant keys" if g.keys.has_active_keys() else ("legacy key" if API_KEY else "OPEN (no keys)")
    print(f"auth: {mode}; sessions: {config.SESSION_DB}")
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"valhalla-server http://{HOST}:{PORT}  models=/v1/models  pipeline=POST /v1/pipeline")
    # Official LM is the bound model. Do not auto-start a baked vault 0.5B.
    info = model_binding.status(optional=True)
    if info:
        print(f"official LM: bound {info.get('model')} at {info.get('base_url')} "
              "(evidence uses this binding; no vault engine is auto-started)")
    else:
        print("official LM: none bound; official evidence will refuse until "
              "model_binding.bind / bind_local or VALHALLA_MODEL* is set "
              "(no built-in Boost model is auto-started)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        httpd.server_close()

