"""Small durable SQLite journal, optional loopback Redis Streams projection.

SQLite snapshots are committed atomically using the existing private-file writer.
No database journals, WAL files or prompt-bearing temporary files with public ACLs.
A process/machine lock serializes writers; the snapshot is reloaded under the lock.
Redis is optional and is never the authoritative copy.
"""
import contextlib
import errno
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from .private_history import save_private_atomic

MAX_DB = 16 * 1024 * 1024
MAX_EVENT = 128 * 1024
STREAM_MAX = 512
STREAM_TTL = 7 * 86400
ID = re.compile(r"[0-9a-f]{32}")


def default_path():
    root = Path(os.environ.get("LOCALAPPDATA", Path.home())) if os.name == "nt" else Path.home() / ".local" / "share"
    return root / "Neuraflux" / "conversation.sqlite3"


def session_id():
    return uuid.uuid4().hex


@contextlib.contextmanager
def _locked(path):
    if path.is_symlink():
        raise ValueError("History lock cannot be a symbolic link")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        end=time.monotonic()+.5
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    if os.fstat(fd).st_size == 0:os.write(fd,b"0")
                    os.lseek(fd,0,os.SEEK_SET);msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK) or time.monotonic()>=end:raise
                time.sleep(.025)
        yield
    finally:
        os.close(fd)


class Journal:
    def __init__(self, path):
        self.path = Path(path).expanduser().absolute()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise ValueError("History path cannot be a symbolic link")
        self.lock = self.path.with_name(self.path.name + ".lock")
        self.projection_lock=self.path.with_name(self.path.name+".projection.lock")

    @contextlib.contextmanager
    def _db(self, write=False):
        with _locked(self.lock), contextlib.closing(sqlite3.connect(":memory:")) as db:
            if self.path.is_symlink():
                raise ValueError("History path cannot be a symbolic link")
            if self.path.exists():
                with self.path.open("rb") as f:
                    raw = f.read(MAX_DB + 1)
                if len(raw) > MAX_DB or not raw.startswith(b"SQLite format 3\x00"):
                    raise ValueError("History database is invalid or too large")
                db.deserialize(raw)
            else:
                db.executescript("""CREATE TABLE meta (namespace TEXT NOT NULL);
                    CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT NOT NULL,
                    kind TEXT NOT NULL, payload TEXT NOT NULL, created INTEGER NOT NULL,
                    pending INTEGER NOT NULL CHECK(pending IN (0,1)));
                    CREATE INDEX event_conversation ON events(conversation,seq);""")
                db.execute("INSERT INTO meta VALUES (?)", (session_id(),))
                db.commit()
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("CREATE TABLE IF NOT EXISTS deleted (conversation TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY,name TEXT NOT NULL COLLATE NOCASE UNIQUE,created INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY,title TEXT NOT NULL,project TEXT,created INTEGER NOT NULL,updated INTEGER NOT NULL)")
            # Non-destructive 0.9.6 migration; API exchange events are not chats.
            for ident,created,updated in db.execute("SELECT conversation,MIN(created),MAX(created) FROM events WHERE kind='turn' AND conversation NOT IN (SELECT id FROM chats) GROUP BY conversation").fetchall():
                row=db.execute("SELECT payload FROM events WHERE conversation=? AND kind='turn' ORDER BY seq LIMIT 1",(ident,)).fetchone()
                title='New chat'
                try:
                    obj=json.loads(row[0]);title=self._title(obj.get('text','')) if obj.get('role')=='user' else title
                except (ValueError,TypeError,AttributeError):pass
                db.execute("INSERT OR IGNORE INTO chats VALUES (?,?,NULL,?,?)",(ident,title,created,updated))
            yield db
            if write:
                db.commit()
                raw = db.serialize()
                if len(raw) > MAX_DB:
                    raise ValueError("History capacity reached; export older conversations before continuing")
                save_private_atomic(self.path, raw)

    def append(self, conversation, kind, payload, *, project=False, chat_project=None):
        if not isinstance(conversation,str) or not ID.fullmatch(conversation) or kind not in {"turn", "exchange", "new"}:
            raise ValueError("Invalid conversation or event kind")
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(body.encode("utf-8")) > MAX_EVENT:
            raise ValueError("History event exceeds its limit")
        with self._db(write=True) as db:
            if db.execute("SELECT 1 FROM deleted WHERE conversation=?",(conversation,)).fetchone():raise ValueError("Conversation has been deleted")
            now=time.time_ns()//1_000_000
            if kind=="turn":
                if chat_project is not None and not db.execute("SELECT 1 FROM projects WHERE id=?",(chat_project,)).fetchone():raise ValueError("Unknown project")
                db.execute("INSERT OR IGNORE INTO chats VALUES (?,?,?,?,?)",(conversation,"New chat",chat_project,now,now))
                if isinstance(payload,dict) and payload.get("role")=="user":
                    db.execute("UPDATE chats SET title=? WHERE id=? AND title='New chat'",(self._title(payload.get("text","")),conversation))
                db.execute("UPDATE chats SET updated=? WHERE id=?",(now,conversation))
            row = db.execute("INSERT INTO events(conversation,kind,payload,created,pending) VALUES (?,?,?,?,?)",
                             (conversation,kind,body,time.time_ns()//1_000_000,int(project)))
            return row.lastrowid

    @staticmethod
    def _title(text):
        if not isinstance(text,str):return "New chat"
        cleaned=" ".join(text.split())
        return cleaned[:80] or "New chat"

    @staticmethod
    def _name(text):
        if not isinstance(text,str) or not text.strip() or len(text.strip())>80 or any(ord(x)<32 for x in text):raise ValueError("Name must be 1-80 ordinary characters")
        return text.strip()

    def projects(self):
        with self._db() as db:return db.execute("SELECT id,name FROM projects ORDER BY name,id LIMIT 100").fetchall()

    def create_project(self,name):
        name=self._name(name)
        if name.casefold() in ("all chats","unassigned"):raise ValueError("Reserved project name")
        ident=session_id()
        with self._db(write=True) as db:
            if db.execute("SELECT COUNT(*) FROM projects").fetchone()[0]>=100:raise ValueError("Project limit reached")
            db.execute("INSERT INTO projects VALUES (?,?,?)",(ident,name,time.time_ns()//1_000_000))
        return ident

    def create_chat(self,conversation,project=None,title="New chat"):
        if not isinstance(conversation,str) or not ID.fullmatch(conversation):raise ValueError("Invalid conversation")
        now=time.time_ns()//1_000_000
        with self._db(write=True) as db:
            if db.execute("SELECT 1 FROM deleted WHERE conversation=?",(conversation,)).fetchone():raise ValueError("Conversation has been deleted")
            if project is not None and not db.execute("SELECT 1 FROM projects WHERE id=?",(project,)).fetchone():raise ValueError("Unknown project")
            db.execute("INSERT OR IGNORE INTO chats VALUES (?,?,?,?,?)",(conversation,self._name(title),project,now,now))

    def list_chats(self,project=None,*,all_chats=True):
        with self._db() as db:
            return db.execute("SELECT c.id,c.title,c.project,c.updated,p.name FROM chats c LEFT JOIN projects p ON c.project=p.id WHERE (? OR c.project IS ?) ORDER BY c.updated DESC,c.id LIMIT 100",(int(all_chats),project)).fetchall()

    def rename_chat(self,ident,title):
        title=self._name(title)
        with self._db(write=True) as db:
            if db.execute("UPDATE chats SET title=? WHERE id=?",(title,ident)).rowcount!=1:raise ValueError("Unknown chat")

    def move_chat(self,ident,project):
        with self._db(write=True) as db:
            if project is not None and not db.execute("SELECT 1 FROM projects WHERE id=?",(project,)).fetchone():raise ValueError("Unknown project")
            if db.execute("UPDATE chats SET project=? WHERE id=?",(project,ident)).rowcount!=1:raise ValueError("Unknown chat")

    def latest(self):
        with self._db() as db:
            row=db.execute("SELECT conversation FROM events WHERE kind IN ('turn','new') ORDER BY seq DESC LIMIT 1").fetchone()
            return row[0] if row else None

    def conversations(self):
        with self._db() as db:
            return db.execute("SELECT conversation,MAX(created),COUNT(*) FROM events WHERE kind IN ('turn','new') GROUP BY conversation ORDER BY MAX(seq) DESC LIMIT 100").fetchall()

    def turns(self, conversation):
        if not isinstance(conversation,str) or not ID.fullmatch(conversation):raise ValueError("Invalid conversation")
        with self._db() as db:
            rows=db.execute("SELECT payload FROM events WHERE conversation=? AND kind='turn' ORDER BY seq LIMIT 201",(conversation,)).fetchall()
            if len(rows)>200:raise ValueError("History exceeds transcript limit")
            return [json.loads(row[0]) for row in rows]

    def delete_conversation(self, conversation):
        if not isinstance(conversation,str) or not ID.fullmatch(conversation):raise ValueError("Invalid conversation")
        with _locked(self.projection_lock), self._db(write=True) as db:
            db.execute("INSERT OR IGNORE INTO deleted VALUES (?)",(conversation,))
            count=db.execute("DELETE FROM events WHERE conversation=?",(conversation,)).rowcount
            db.execute("DELETE FROM chats WHERE id=?",(conversation,))
            db.commit();db.execute("VACUUM")
            return count

    def recent(self, limit=20, kind=None):
        if type(limit) is not int or not 1<=limit<=20:raise ValueError("Invalid history limit")
        with self._db() as db:
            return [dict(seq=r[0],conversation=r[1],kind=r[2],payload=json.loads(r[3]),created_ms=r[4])
                    for r in reversed(db.execute("SELECT seq,conversation,kind,payload,created FROM events WHERE (? IS NULL OR kind=?) ORDER BY seq DESC LIMIT ?",(kind,kind,limit)).fetchall())]

    def recent_cached(self, client, limit=5, kind=None):
        """Use only cache entries matching the canonical SQLite events exactly.
        A stale, missing, reordered, corrupted or unreachable cache is a miss.
        """
        events=self.recent(limit,kind)
        if not events:return events,"sqlite"
        namespace,_=self.pending(0)
        expected=[json.dumps(event,ensure_ascii=False,separators=(",", ":")) for event in events]
        try:
            entries=client.xrevrange("neuraflux:exchanges:"+namespace,count=limit)
            if [key for key,_ in reversed(entries)] != [f"{e['seq']}-0" for e in events]:return events,"sqlite"
            cached=[fields["event"] for _,fields in reversed(entries)]
            if not all(hashlib.sha256(a.encode()).digest()==hashlib.sha256(b.encode()).digest() for a,b in zip(expected,cached,strict=True)):return events,"sqlite"
            return [json.loads(e) for e in cached],"redis"
        except Exception:return events,"sqlite"

    def pending(self, limit=32):
        with self._db() as db:
            namespace=db.execute("SELECT namespace FROM meta").fetchone()[0]
            if not ID.fullmatch(namespace):raise ValueError("Invalid journal namespace")
            rows=db.execute("SELECT seq,conversation,kind,payload,created FROM events WHERE pending=1 ORDER BY seq LIMIT ?",(limit,)).fetchall()
            return namespace,rows

    def is_pending(self, seq):
        with self._db() as db:return db.execute("SELECT 1 FROM events WHERE seq=? AND pending=1",(seq,)).fetchone() is not None

    def mark_sent(self, seq):
        with self._db(write=True) as db:
            db.execute("UPDATE events SET pending=0 WHERE seq=?",(seq,))


def redis_client(url):
    parsed=urlsplit(url)
    if parsed.scheme!="redis" or parsed.hostname not in ("127.0.0.1","::1") or parsed.query or parsed.fragment or not parsed.username or not parsed.password:
        raise ValueError("Redis projection requires loopback and explicit ACL username/password")
    try:
        import redis
        from redis.retry import Retry
        from redis.backoff import NoBackoff
    except ImportError as exc:
        raise RuntimeError("Install the optional neuraflux[redis] extra") from exc
    probe=redis.Redis(host=parsed.hostname,port=parsed.port or 6379,socket_timeout=1,socket_connect_timeout=1,retry=Retry(NoBackoff(),0))
    try:
        try:probe.ping()
        except redis.exceptions.AuthenticationError:pass
        else:raise ValueError("Redis must refuse unauthenticated connections before storing exchanges")
    finally:probe.close()
    return redis.Redis.from_url(url,decode_responses=True,socket_timeout=1,socket_connect_timeout=1,retry=Retry(NoBackoff(),0))


# Redis IDs are the immutable SQLite event sequence. The script atomically checks
# the existing ID, appends or acknowledges it and refreshes the bounded TTL.
# If a stream is trimmed/reset, SQLite remains the durable authoritative history.
PROJECT_SCRIPT = """
local id = ARGV[1]
local old = redis.call('XRANGE', KEYS[1], id, id, 'COUNT', 1)
if #old > 0 then
  if old[1][2][2] ~= ARGV[2] then return redis.error_reply('event collision') end
else
  local tail = redis.call('XREVRANGE', KEYS[1], '+', '-', 'COUNT', 1)
  if #tail > 0 and tonumber(string.match(tail[1][1], '^%d+')) >= tonumber(string.match(id, '^%d+')) then
    return redis.error_reply('event missing before tail')
  end
  redis.call('XADD', KEYS[1], 'MAXLEN', ARGV[3], id, 'event', ARGV[2])
end
redis.call('EXPIRE', KEYS[1], ARGV[4])
return 1
"""


def flush(journal, client):
    namespace,rows=journal.pending()
    count=0
    for seq,conversation,kind,payload,created in rows:
        event=json.dumps(dict(seq=seq,conversation=conversation,kind=kind,payload=json.loads(payload),created_ms=created),ensure_ascii=False,separators=(",", ":"))
        with _locked(journal.projection_lock):
            if not journal.is_pending(seq):continue
            client.eval(PROJECT_SCRIPT,1,"neuraflux:exchanges:"+namespace,f"{seq}-0",event,STREAM_MAX,STREAM_TTL)
            journal.mark_sent(seq)
            count+=1
    return count
