"""Instagram AI Companion: secure Meta webhook, SQLite inbox, Orbit replies and dashboard.

Run with the environment variables documented in instagram_companion/README.md.
The server binds to loopback. Expose only /webhook through a trusted HTTPS tunnel.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .ollama_runtime import OllamaOrbitRuntime
from .runtime import OrbitRuntime

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("IG_COMPANION_DB", str(ROOT / "instagram_companion.sqlite3")))
GRAPH_VERSION = os.environ.get("IG_GRAPH_API_VERSION", "v24.0")
MAX_BODY = 2 * 1024 * 1024


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


class CompanionStore:
    """Durable inbox. Unique webhook event keys prevent duplicate processing."""

    def __init__(self, path: str | Path = DB_PATH):
        self.path = str(path)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS inbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_key TEXT NOT NULL UNIQUE,
                sender_id TEXT NOT NULL,
                message_id TEXT,
                kind TEXT NOT NULL,
                text TEXT NOT NULL DEFAULT '',
                media_url TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL DEFAULT 'Unsorted',
                status TEXT NOT NULL DEFAULT 'received',
                received_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS chat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def add_event(self, event_key: str, sender_id: str, message_id: str | None,
                  kind: str, text: str = "", media_url: str = "") -> int | None:
        now = _now()
        with self.connect() as db:
            cur = db.execute(
                """INSERT OR IGNORE INTO inbox
                (event_key,sender_id,message_id,kind,text,media_url,received_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?)""",
                (event_key, sender_id, message_id, kind, text[:10000],
                 media_url[:4000], now, now),
            )
            return cur.lastrowid if cur.rowcount else None

    def list_items(self, limit: int = 200):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM inbox ORDER BY id DESC LIMIT ?", (max(1, min(500, limit)),)
            ).fetchall()
        return [dict(row) for row in rows]

    def update_item(self, item_id: int, *, summary: str | None = None,
                    category: str | None = None, status: str | None = None):
        allowed = {"received", "processed", "saved", "done", "needs_review"}
        if status is not None and status not in allowed:
            raise ValueError("Invalid status.")
        fields, values = [], []
        for key, value in (("summary", summary), ("category", category), ("status", status)):
            if value is not None:
                fields.append(key + "=?")
                values.append(value[:10000] if key == "summary" else value[:80])
        if not fields:
            return False
        fields.append("updated_at=?")
        values.extend([_now(), int(item_id)])
        with self.connect() as db:
            cur = db.execute("UPDATE inbox SET " + ",".join(fields) + " WHERE id=?", values)
        return cur.rowcount > 0

    def add_chat(self, role: str, content: str):
        with self.connect() as db:
            db.execute("INSERT INTO chat(role,content,created_at) VALUES(?,?,?)",
                       (role, content[:12000], _now()))

    def chat_history(self, limit: int = 12):
        with self.connect() as db:
            rows = db.execute(
                "SELECT role,content FROM chat ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return list(reversed([dict(row) for row in rows]))

    def stats(self):
        with self.connect() as db:
            total = db.execute("SELECT COUNT(*) FROM inbox").fetchone()[0]
            done = db.execute("SELECT COUNT(*) FROM inbox WHERE status='done'").fetchone()[0]
            reels = db.execute("SELECT COUNT(*) FROM inbox WHERE kind='reel'").fetchone()[0]
            pending = db.execute("SELECT COUNT(*) FROM inbox WHERE status IN ('received','needs_review')").fetchone()[0]
        return {"total": total, "done": done, "reels": reels, "pending": pending}


class InstagramAPI:
    def __init__(self):
        self.access_token = _required("IG_ACCESS_TOKEN")
        self.account_id = _required("IG_USER_ID")

    def send_text(self, recipient_id: str, message: str):
        url = f"https://graph.facebook.com/{GRAPH_VERSION}/{self.account_id}/messages"
        payload = json.dumps({
            "recipient": {"id": recipient_id},
            "message": {"text": message[:950]},
        }).encode()
        request = urllib.request.Request(
            url, data=payload,
            headers={"Authorization": "Bearer " + self.access_token,
                     "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read(1_000_000).decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read(2000).decode("utf-8", "replace")
            raise RuntimeError(f"Instagram Graph API HTTP {exc.code}: {detail}") from exc


class Companion:
    def __init__(self):
        self.store = CompanionStore()
        self.api = InstagramAPI()
        provider = os.environ.get("ORBIT_LLM_PROVIDER", "firstgpt").strip().lower()
        if provider == "ollama":
            self.runtime = OllamaOrbitRuntime()
        elif provider == "firstgpt":
            self.runtime = OrbitRuntime(os.environ.get("ORBIT_CHECKPOINT", "checkpoints/firstgpt.best.pt"))
        else:
            raise ValueError("ORBIT_LLM_PROVIDER must be firstgpt or ollama.")
        self.owner_id = _required("IG_OWNER_IGSID")
        self.app_secret = _required("IG_APP_SECRET")
        self.verify_token = _required("IG_VERIFY_TOKEN")

    def verify_signature(self, body: bytes, header: str) -> bool:
        if not header.startswith("sha256="):
            return False
        expected = hmac.new(self.app_secret.encode(), body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(header[7:], expected)

    def process_message(self, message: dict[str, Any], sender_id: str):
        """Persist only owner-originated messages and send a bounded acknowledgement."""
        if sender_id != self.owner_id:
            return
        mid = str(message.get("mid") or "")
        text = str(message.get("text") or "").strip()
        attachments = message.get("attachments") or []
        for index, attachment in enumerate(attachments):
            kind = str(attachment.get("type") or "attachment").lower()
            payload = attachment.get("payload") or {}
            url = str(payload.get("url") or "")
            is_reel = kind in {"ig_reel", "reel"}
            event_key = (mid + ":" + str(index)) if mid else hashlib.sha256(
                json.dumps(attachment, sort_keys=True).encode()
            ).hexdigest()
            item_id = self.store.add_event(event_key, sender_id, mid,
                                           "reel" if is_reel else kind, text, url)
            if item_id and is_reel:
                self.api.send_text(sender_id,
                    "Reel received and saved to your AI inbox. I have the share reference; "
                    "the webhook hasn't supplied playable video/audio yet, so analysis is pending.")
        if text:
            event_key = mid or hashlib.sha256((sender_id + text).encode()).hexdigest()
            item_id = self.store.add_event(event_key, sender_id, mid, "text", text)
            if item_id:
                answer = self.runtime.reply(
                    "You are replying to the owner inside their private Instagram AI dropbox. "
                    "Acknowledge the message naturally and help with any request.\nOwner message: " + text,
                    history=self.store.chat_history(8), max_new_tokens=180,
                )
                self.store.add_chat("user", text)
                self.store.add_chat("assistant", answer)
                self.api.send_text(sender_id, answer)


DASHBOARD = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Instagram AI Companion</title>
<style>
:root{color-scheme:dark;font:15px system-ui;background:#0b1020;color:#edf2ff}*{box-sizing:border-box}
body{margin:0 auto;max-width:1050px;padding:24px}header{display:flex;justify-content:space-between;align-items:center;gap:12px}
h1{font-size:24px;margin:0}.muted{color:#9aa8c5}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:22px 0}
.stat,.item,.chat{background:#151d33;border:1px solid #293653;border-radius:14px;padding:14px}.stat b{display:block;font-size:24px}
.toolbar{display:flex;gap:8px;margin:16px 0}input,select,button{background:#0d1529;color:inherit;border:1px solid #344363;border-radius:9px;padding:10px}
input{flex:1}button{cursor:pointer}.items{display:grid;gap:10px}.item h3{margin:0 0 8px;font-size:16px}.item p{white-space:pre-wrap;overflow-wrap:anywhere}
a{color:#9dc3ff}.tag{font-size:12px;color:#b8c7e7}.chat{margin-top:22px}.chat form{display:flex;gap:8px}
@media(max-width:600px){body{padding:14px}.stats{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><div><h1>Instagram AI Companion</h1><div class="muted">Your private dropbox · Orbit memory</div></div><button onclick="load()">Refresh</button></header>
<section class="stats" id="stats"></section>
<div class="toolbar"><input id="q" placeholder="Search saved messages and Reels…" oninput="render()"><select id="filter" onchange="render()"><option value="">All items</option><option value="reel">Reels</option><option value="text">Messages</option></select></div>
<section class="items" id="items"></section>
<section class="chat"><h2>Ask your inbox</h2><div class="muted">Ask about saved items, ideas or what remains unfinished.</div><form id="ask"><input id="question" placeholder="What have I saved about business?" required><button>Ask Orbit</button></form><p id="answer"></p></section>
<script>
let data=[];
async function load(){let r=await fetch('/api/items');let j=await r.json();data=j.items||[];let s=j.stats;document.querySelector('#stats').innerHTML=[['Saved',s.total],['Reels',s.reels],['Pending',s.pending],['Done',s.done]].map(x=>'<div class="stat"><span class="muted">'+x[0]+'</span><b>'+x[1]+'</b></div>').join('');render()}
function render(){let q=document.querySelector('#q').value.toLowerCase(),f=document.querySelector('#filter').value;let rows=data.filter(x=>(!f||x.kind===f)&&(!q||[x.text,x.summary,x.media_url,x.category].join(' ').toLowerCase().includes(q)));document.querySelector('#items').innerHTML=rows.map(x=>'<article class="item"><h3>'+esc(x.kind.toUpperCase())+' · '+esc(x.category)+'</h3><div class="tag">'+esc(x.received_at)+' · '+esc(x.status)+'</div><p>'+esc(x.summary||x.text||'Reel share received; content extraction pending.')+'</p>'+(x.media_url?'<a href="'+esc(x.media_url)+'" target="_blank" rel="noopener">Open shared content</a>':'')+'<p><button onclick="markDone('+x.id+')">Mark done</button></p></article>').join('')||'<p class="muted">Nothing here yet. Send a Reel or message to your companion account.</p>'}
function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function markDone(id){await fetch('/api/items/'+id,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({status:'done'})});load()}
document.querySelector('#ask').onsubmit=async e=>{e.preventDefault();let p=document.querySelector('#answer');p.textContent='Thinking…';let r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:document.querySelector('#question').value})});let j=await r.json();p.textContent=j.answer||j.error||'No response';}
load();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    companion: Companion

    def log_message(self, *_):
        return

    def _send(self, status: int, body: bytes, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict):
        self._send(status, json.dumps(value, ensure_ascii=False).encode())

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > MAX_BODY:
            raise ValueError("Request body too large.")
        return self.rfile.read(length)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self._send(200, DASHBOARD.encode(), "text/html; charset=utf-8")
        elif parsed.path == "/health":
            self._json(200, {"ok": True, "runtime_ready": self.companion.runtime.ready})
        elif parsed.path == "/webhook":
            params = urllib.parse.parse_qs(parsed.query)
            mode = params.get("hub.mode", [""])[0]
            token = params.get("hub.verify_token", [""])[0]
            challenge = params.get("hub.challenge", [""])[0]
            if mode == "subscribe" and hmac.compare_digest(token, self.companion.verify_token):
                self._send(200, challenge.encode(), "text/plain; charset=utf-8")
            else:
                self._send(403, b"Forbidden", "text/plain; charset=utf-8")
        elif parsed.path == "/api/items":
            self._json(200, {"items": self.companion.store.list_items(),
                             "stats": self.companion.store.stats()})
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            body = self._body()
            if parsed.path == "/webhook":
                if not self.companion.verify_signature(body, self.headers.get("X-Hub-Signature-256", "")):
                    return self._json(403, {"error": "Invalid webhook signature."})
                payload = json.loads(body or b"{}")
                for entry in payload.get("entry", []):
                    for event in entry.get("messaging", []):
                        sender = str((event.get("sender") or {}).get("id") or "")
                        message = event.get("message") or {}
                        if sender and message and not message.get("is_echo"):
                            try:
                                self.companion.process_message(message, sender)
                            except Exception as exc:
                                print("Instagram Companion event failed:", type(exc).__name__, str(exc))
                return self._json(200, {"ok": True})
            if parsed.path == "/api/ask":
                question = str(json.loads(body).get("question", "")).strip()
                if not question:
                    return self._json(400, {"error": "Question is required."})
                items = self.companion.store.list_items(100)
                context = "\n".join(
                    f"[{x['id']}] {x['kind']} / {x['category']} / {x['status']}: "
                    f"{x['summary'] or x['text'] or x['media_url']}"
                    for x in reversed(items)
                )
                answer = self.companion.runtime.reply(
                    "Answer the owner's question using this saved Instagram inbox. "
                    "Be explicit when Reel contents are not yet available; never invent them.\n"
                    f"Saved inbox:\n{context[:18000]}\n\nQuestion: {question}",
                    history=self.companion.store.chat_history(8), max_new_tokens=300,
                )
                self.companion.store.add_chat("user", question)
                self.companion.store.add_chat("assistant", answer)
                return self._json(200, {"answer": answer})
            return self._json(404, {"error": "Not found"})
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(500, {"error": type(exc).__name__ + ": " + str(exc)})

    def do_PATCH(self):
        parsed = urllib.parse.urlparse(self.path)
        if not parsed.path.startswith("/api/items/"):
            return self._json(404, {"error": "Not found"})
        try:
            item_id = int(parsed.path.rsplit("/", 1)[1])
            data = json.loads(self._body() or b"{}")
            changed = self.companion.store.update_item(
                item_id, summary=data.get("summary"), category=data.get("category"),
                status=data.get("status"),
            )
            self._json(200 if changed else 404, {"updated": changed})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})


def main():
    companion = Companion()
    port = int(os.environ.get("IG_COMPANION_PORT", "8768"))
    Handler.companion = companion
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Instagram AI Companion dashboard: http://127.0.0.1:{port}")
    print("Webhook callback path: /webhook")
    print("Only the configured owner IG-scoped ID is accepted.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
