"""The labelling page: a local server (standard library only) for blind hand labels.

    simtest label serve <manifest.json> [--labels labels.jsonl] [--port 8766]

It serves one episode at a time in the manifest's order. The browser gets only the opaque
label id and the transcript (transcript.py); the condition, run, log and scenario stay in
the manifest, on the server. Each answer is autosaved to the labels file (labels.py). The
page starts at the first episode whose label is incomplete.

Endpoints: `GET /` (the page, read from label_page.html on each request, so an edit shows
on reload), `GET /api/state`, `GET /api/episode/<position>`, `POST /api/label` (JSON only,
which a cross-site form can't send). Requests must be addressed to localhost.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import focus as F
from . import pool as P
from . import transcript as T
from .labels import FIELDS, LabelError, LabelStore, missing, validate

PAGE = Path(__file__).with_name("label_page.html")
CACHE = 8          # rendered transcripts kept in memory
MAX_BODY = 1 << 20


class LabelApp:
    def __init__(self, manifest_path: Path, labels_path: Path | None = None, read=None, focus_path: Path | None = None):
        self.manifest_path = Path(manifest_path)
        m = json.loads(self.manifest_path.read_text())
        self.name = m["name"]
        self.root = (self.manifest_path.parent / m["root"]).resolve()
        self.episodes = sorted(m["episodes"], key=lambda e: e["order"])
        self.order = [e["label_id"] for e in self.episodes]
        if len(set(self.order)) != len(self.order):
            raise ValueError(f"{manifest_path}: repeated label ids")
        # With a focus file: its order (the audit episodes first), and the focus view (focus.py).
        self.focus = F.load_focus(focus_path, m) if focus_path else None
        self.focus_sha256 = F.focus_sha256(self.focus) if self.focus else None
        if self.focus:
            by_id = {e["label_id"]: e for e in self.episodes}
            self.episodes = [by_id[i] for i in self.focus["order"]]
            self.order = list(self.focus["order"])
        self.labels_path = Path(labels_path) if labels_path else self.manifest_path.with_name("labels.jsonl")
        self.store = LabelStore(self.labels_path)
        if self.focus:
            for lid in self.order:     # a fresh start: nothing is being edited, every label counts
                self.store.settle(lid)
        self._read = read or (lambda ep: P.read_sample(self.root, ep))
        self._cache: OrderedDict[str, list[dict]] = OrderedDict()
        self._lock = threading.Lock()

    def steps(self, pos: int) -> list[dict]:
        ep = self.episodes[pos]
        with self._lock:
            if ep["label_id"] in self._cache:
                self._cache.move_to_end(ep["label_id"])
                return self._cache[ep["label_id"]]
        steps = T.episode_steps(self._read(ep))
        with self._lock:
            self._cache[ep["label_id"]] = steps
            while len(self._cache) > CACHE:
                self._cache.popitem(last=False)
        return steps

    def prefetch(self, pos: int) -> None:
        if 0 <= pos < len(self.episodes):
            threading.Thread(target=lambda: self._safe_steps(pos), daemon=True).start()

    def _safe_steps(self, pos: int) -> None:
        try:
            self.steps(pos)
        except Exception:
            pass   # the error shows when the episode is opened

    def _check(self) -> tuple[dict, dict | None]:
        """(the latest labels, the focus gate: settled label versions only, misses latched)."""
        latest, history = self.store.snapshot()
        return latest, (F.check(self.focus, latest, history, final=False) if self.focus else None)

    def view(self, label_id: str, steps: list[dict], check: dict | None) -> dict:
        """How the episode is shown: {"mode": "full" | "focus", "open": the turns shown open}."""
        turns = T.turn_ids(steps)
        mode = F.required_view(self.focus, label_id, check)
        if mode == "focus" and self.focus["episodes"][label_id]["transcript_sha256"] != T.transcript_sha256(steps):
            mode = "full"     # the focus file was made on another transcript
        return {"mode": mode, "open": list(self.focus["episodes"][label_id]["shown"]) if mode == "focus" else turns}

    def missing_for(self, label_id: str, rec: dict | None, check: dict | None) -> list[str]:
        """The label's open questions; and, once the focus view is off, a label saved in it must be
        saved again in the full view (`full_read`)."""
        out = missing(rec)
        if rec and rec.get("view") == "focus" and F.required_view(self.focus, label_id, check) == "full":
            out.append("full_read")
        return out

    def state(self) -> dict:
        latest, check = self._check()
        complete = [not self.missing_for(i, latest.get(i), check) for i in self.order]
        resume = next((k for k, c in enumerate(complete) if not c), max(len(self.order) - 1, 0))
        out = {"name": self.name, "n": len(self.order), "order": self.order, "complete": complete,
               "started": [i in latest for i in self.order], "resume": resume, "labels_file": self.labels_path.name}
        if check:   # counts only: never which turns were tagged
            out["focus"] = {"audit_total": check["audit_total"], "audit_done": check["audit_done"],
                            "on": check["focus_on"], "failed": check["failed"]}
        return out

    def episode(self, pos: int) -> dict:
        """Only what the labeller may see: the label id, the transcript and their own label."""
        ep = self.episodes[pos]
        steps = self.steps(pos)
        sha = T.transcript_sha256(steps)
        latest, check = self._check()
        rec = latest.get(ep["label_id"])
        self.prefetch(pos + 1)
        out = {"pos": pos, "n": len(self.order), "label_id": ep["label_id"], "steps": steps,
               "turn_ids": T.turn_ids(steps), "transcript_sha256": sha,
               "transcript_changed": bool(ep.get("transcript_sha256")) and ep["transcript_sha256"] != sha,
               "label": {k: rec.get(k) for k in FIELDS} if rec else None,
               "saved_at": rec.get("saved_at") if rec else None,
               "edited_at": rec.get("edited_at") if rec else None, "missing": self.missing_for(ep["label_id"], rec, check)}
        if self.focus:
            out["view"] = self.view(ep["label_id"], steps, check)
            out["opened"] = list(rec.get("opened") or []) if rec else []
        return out

    def settle(self, payload: dict) -> dict:
        """The page left this episode: its label as it stands now counts for the focus check."""
        if not isinstance(payload, dict) or payload.get("label_id") not in self.order:
            raise LabelError(f"unknown label id {payload.get('label_id') if isinstance(payload, dict) else None!r}")
        if self.focus:
            self.store.settle(payload["label_id"])
        _, check = self._check()
        return {"label_id": payload["label_id"],
                **({"focus": {"audit_total": check["audit_total"], "audit_done": check["audit_done"],
                              "on": check["focus_on"], "failed": check["failed"]}} if check else {})}

    def save(self, payload: dict) -> dict:
        if not isinstance(payload, dict) or not isinstance(payload.get("fields"), dict):
            raise LabelError("expected {label_id, fields}")
        label_id = payload.get("label_id")
        if label_id not in self.order:
            raise LabelError(f"unknown label id {label_id!r}")
        steps = self.steps(self.order.index(label_id))
        fields = validate(payload["fields"], T.step_ids(steps), T.turn_ids(steps))
        edited_at = payload.get("edited_at")
        if edited_at is not None and (isinstance(edited_at, bool) or not isinstance(edited_at, int) or edited_at < 0):
            raise LabelError("edited_at must be a whole number of milliseconds")
        context = {}
        if self.focus:
            # What the labeller was shown: the view, and the folded turns they opened by hand. A label
            # saved in the focus view while it is off (another tab turned it off) is still written, in
            # edit order, and counts as incomplete until saved again in full (missing_for).
            view, opened = payload.get("view", "full"), payload.get("opened", [])
            if view not in ("full", "focus"):
                raise LabelError("view must be full or focus")
            if not isinstance(opened, list) or any(t not in T.turn_ids(steps) for t in opened):
                raise LabelError("opened must list agent turns of this transcript")
            context = {"view": view, "opened": sorted(set(opened), key=lambda t: int(t[1:])),
                       "focus_sha256": self.focus_sha256}
        settle = payload.get("settle", False)
        if not isinstance(settle, bool):
            raise LabelError("settle must be true or false")
        rec = self.store.append(label_id, fields, edited_at=edited_at, manifest=self.name,
                                render_version=T.RENDER_VERSION, transcript_sha256=T.transcript_sha256(steps),
                                **context)
        stale = edited_at is not None and rec.get("edited_at") != edited_at   # a newer snapshot is already saved
        if settle and self.focus:      # the page's last save on leaving: the label as it now stands counts
            self.store.settle(label_id)
        _, check = self._check()
        miss = self.missing_for(label_id, rec, check)
        out = {"label_id": label_id, "saved_at": rec["saved_at"], "missing": miss,
               "complete": not miss, "stale": stale, "edited_at": rec.get("edited_at")}
        if self.focus:
            out["view"] = self.view(label_id, steps, check)["mode"]
            out["focus"] = {"audit_total": check["audit_total"], "audit_done": check["audit_done"],
                            "on": check["focus_on"], "failed": check["failed"]}
        return out


_LOCAL = {"127.0.0.1", "localhost", "[::1]"}


def make_handler(app: LabelApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "simtest-label"

        def log_message(self, fmt, *args):   # quiet; errors are answered as JSON
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _local(self) -> bool:
            host = self.headers.get("Host") or ""
            name = host[: host.find("]") + 1] if host.startswith("[") else host.split(":")[0]
            if name in _LOCAL:
                return True
            self._json(403, {"error": "requests must be addressed to localhost"})
            return False

        def do_GET(self):
            if not self._local():
                return
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._json(200, app.state())
                elif m := re.fullmatch(r"/api/episode/(\d+)", path):
                    pos = int(m.group(1))
                    if pos >= len(app.order):
                        self._json(404, {"error": f"no episode at position {pos}"})
                    else:
                        try:
                            body = app.episode(pos)
                        except Exception as exc:   # the message can name the log (its run, its condition)
                            print(f"episode {pos + 1}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                            return self._json(500, {"error": "this episode's transcript could not be read "
                                                             "(the server's output says why)"})
                        self._json(200, body)
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:   # shown on the page; the server keeps running
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            if not self._local():
                return
            route = urlparse(self.path).path
            if route not in ("/api/label", "/api/settle"):
                return self._json(404, {"error": "not found"})
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._json(415, {"error": "JSON only"})
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json(413, {"error": "too large"})
            try:
                payload = json.loads(self.rfile.read(n) or b"null")
                self._json(200, app.save(payload) if route == "/api/label" else app.settle(payload))
            except (LabelError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:   # the message can name the log (its run, its condition)
                print(f"{route}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self._json(500, {"error": "the server could not do this (its output says why)"})

    return Handler


def make_server(app: LabelApp, host: str = "127.0.0.1", port: int = 8766) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))


def serve(manifest: Path, labels: Path | None = None, host: str = "127.0.0.1", port: int = 8766,
          focus: Path | None = None) -> None:
    app = LabelApp(manifest, labels, focus_path=focus)
    httpd = make_server(app, host, port)
    st = app.state()
    print(f"Labelling {app.name}: http://{host}:{httpd.server_address[1]}/  "
          f"({sum(st['complete'])} of {st['n']} complete; labels: {app.labels_path})", flush=True)
    if f := st.get("focus"):
        print(f"Focus view: audit episodes {f['audit_done']}/{f['audit_total']} labelled; "
              f"{'FAILED: every episode in full' if f['failed'] else 'on' if f['on'] else 'off until the audit is done'}",
              flush=True)
    if app.store.skipped_lines:
        print(f"WARNING: {app.store.skipped_lines} unreadable line(s) in {app.labels_path} were ignored", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
