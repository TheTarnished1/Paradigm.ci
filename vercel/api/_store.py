"""Accounts, setups, documents and chats in Postgres. Every query is scoped to the user who owns the data."""
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from functools import lru_cache

from sqlalchemy import (
    Column,
    Computed,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    literal_column,
    select,
    text,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.exc import IntegrityError

MAX_FAILED_LOGINS = 5
LOCK_SECONDS = 300
SESSION_SECONDS = 30 * 24 * 60 * 60
MIN_PASSWORD_LENGTH = 8
USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,30}")
MAX_CHUNKS_PER_USER = 2000
MAX_PROJECTS = 20
# Each stored piece of a page repeats the last characters of the one before it
CHUNK_OVERLAP = 100
OVERVIEW_CHUNKS = 5
# A request made only of these words, with at least one of the first set, is about the documents as a whole
OVERVIEW_SUBJECTS = set("document documents file files overview pdf pdfs summarise summarize summary".split())
OVERVIEW_FILLER = set(
    "a all an and are about can do for give in is it me my of please s say sum tell the these this up uploaded what you".split()
)
MAX_MEMORIES = 50
MAX_MEMORY_CHARS = 300
MINUTE = 60
DAY = 24 * 60 * 60

MODELS = {
    "openai/gpt-oss-120b": "GPT-OSS 120B",
    "openai/gpt-oss-20b": "GPT-OSS 20B",
    "qwen/qwen3.8-27b": "Qwen 3.8",
}
# Extra Paid models through OpenRouter, which costs money per reply. They stay hidden until OPENROUTER_API_KEY is set.
OPENROUTER = "openrouter:"
OPENROUTER_MODELS = {
    "openrouter:anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "openrouter:anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "openrouter:openai/gpt-6.2-sol": "GPT-6.2 Sol",
    "openrouter:google/gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "openrouter:deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
}
MODELS.update(OPENROUTER_MODELS)
DEFAULT_PLAN = "free"
# ponytail: Paid is set by hand with `python _store.py set-plan <username> paid`, with no payments yet.
# Everyone shares one Groq key, so Paid can't exceed the shared limits below until that key is on a
# paid Groq plan. Add real billing and raise the shared limits together.
PLANS = {
    "free": {
        "label": "Free",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        "messages_per_minute": 6,
        "messages_per_day": 30,
        "tool_calls": 2,
        "research_tool_calls": 4,
    },
    "paid": {
        "label": "Paid",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", *OPENROUTER_MODELS],
        "messages_per_minute": 15,
        "messages_per_day": 100,
        "tool_calls": 10,
        "research_tool_calls": 15,
        # Daily limits that are higher than the ones everyone gets
        "per_day": {"research": 10, "upload": 15},
    },
}

# Each rule: (per user?, most allowed, time window in seconds, what to tell the user).
# ponytail: counts requests, not tokens. Groq's free tier allows 30 requests a minute and 200K tokens
# a day, so 150 model calls a day assumes about 1,300 tokens each. Raise these on a paid Groq plan.
LIMITS = {
    "model_call": [
        (False, 20, MINUTE, "Paradigm is busy right now. Try again in a minute."),
        (False, 150, DAY, "Paradigm has reached today's limit for everyone. Try again tomorrow."),
    ],
    "research": [(True, 5, DAY, "You've used today's 5 deep research runs. Try again tomorrow.")],
    "share": [(True, 20, DAY, "You've shared 20 chats today. Try again tomorrow.")],
    "upload": [(True, 5, DAY, "You've reached today's limit of 5 document uploads. Try again tomorrow.")],
    # Counts failed uploads too, so reading broken files over and over has a limit
    "upload_try": [(True, 20, DAY, "Too many upload attempts today. Try again tomorrow.")],
    "recovery": [(False, 30, 60 * MINUTE, "Too many password resets right now. Try again in an hour.")],
    "signup": [(False, 20, 60 * MINUTE, "Too many new accounts right now. Try again in an hour.")],
}

metadata = MetaData()
# The first five tables match the Streamlit app's, so accounts and chats carry over
users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("username", String(30), nullable=False),
    Column("username_key", String(30), nullable=False, unique=True),
    Column("salt", LargeBinary, nullable=False),
    Column("password_hash", LargeBinary, nullable=False),
    Column("failed_logins", Integer, nullable=False, default=0),
    Column("locked_until", Float, nullable=False, default=0),
    Column("identity", Text),
    Column("doc_names", Text, nullable=False, default="[]"),
    # The project chats and documents currently belong to. doc_names is only the pre-projects copy.
    Column("active_project", String(32)),
)
# A set of documents and the assistant chats about them. Deleting one deletes both.
projects = Table(
    "projects",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("name", String(60), nullable=False),
    Column("doc_names", Text, nullable=False, default="[]"),
    Column("created", Float, nullable=False),
)
conversations = Table(
    "conversations",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("mode", String(20), nullable=False),
    Column("title", Text, nullable=False),
    Column("updated", Float, nullable=False),
    Column("project_id", String(32), ForeignKey("projects.id", ondelete="CASCADE")),
    Index("conversations_by_user", "user_id", "mode", "updated"),
)
messages = Table(
    "messages",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("conversation_id", String(32), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
    Column("role", String(20), nullable=False),
    Column("content", Text, nullable=False),
    Column("sources", Text, nullable=False, default="[]"),
    Column("error", Integer, nullable=False, default=0),
    Index("messages_by_conversation", "conversation_id", "id"),
)
sessions = Table(
    "sessions",
    metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("expires", Float, nullable=False),
)
recovery_codes = Table(
    "recovery_codes",
    metadata,
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("code_hash", String(64), nullable=False),
)
plans = Table(
    "plans",
    metadata,
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("plan", String(20), nullable=False),
)
usage = Table(
    "usage",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("kind", String(20), nullable=False),
    Column("user_id", Integer),
    Column("at", Float, nullable=False),
    Index("usage_by_kind", "kind", "at"),
    Index("usage_by_user", "user_id", "kind", "at"),
)
# New: document text, searched with Postgres full-text search in place of an AI embedding model
doc_chunks = Table(
    "doc_chunks",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("project_id", String(32), ForeignKey("projects.id", ondelete="CASCADE")),
    Column("source", Text, nullable=False),
    Column("page", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("search", TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)),
    Index("doc_chunks_search", "search", postgresql_using="gin"),
)

memories = Table(
    "memories",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("content", Text, nullable=False),
    Column("created", Float, nullable=False),
)
pins = Table(
    "pins",
    metadata,
    Column("conversation_id", String(32), ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True),
)
# Every version of a regenerated reply. The messages row holds a copy of the selected one.
reply_versions = Table(
    "reply_versions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("message_id", Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("content", Text, nullable=False),
    Column("sources", Text, nullable=False),
    Column("error", Integer, nullable=False),
    Column("selected", Integer, nullable=False),
)
# A share is a snapshot, so later messages in the chat never appear on the public page
shares = Table(
    "shares",
    metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("conversation_id", String(32), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, unique=True),
    Column("title", Text, nullable=False),
    Column("snapshot", Text, nullable=False),
    Column("created", Float, nullable=False),
)


@lru_cache(maxsize=1)
def engine():
    url = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", os.environ["DATABASE_URL"])
    # pre_ping and recycle: Neon sleeps and drops idle connections. PgBouncer needs prepared statements off.
    return create_engine(
        url,
        pool_size=1,
        max_overflow=4,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={"prepare_threshold": None},
    )


# Columns added after the first release. create_all only makes missing tables, so existing ones need these.
MIGRATIONS = [
    "ALTER TABLE users ADD COLUMN IF NOT EXISTS active_project VARCHAR(32)",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS project_id VARCHAR(32) REFERENCES projects(id) ON DELETE CASCADE",
    "ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS project_id VARCHAR(32) REFERENCES projects(id) ON DELETE CASCADE",
    "CREATE INDEX IF NOT EXISTS doc_chunks_by_project ON doc_chunks (project_id)",
    "CREATE INDEX IF NOT EXISTS conversations_by_project ON conversations (project_id)",
]


def init_db():
    metadata.create_all(engine())
    with engine().begin() as db:
        for statement in MIGRATIONS:
            db.execute(text(statement))


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def _token_hash(token):
    # A plain hash is enough here: these tokens are long and random, unlike passwords
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(username, password):
    """Returns (user_id, None), or (None, a message explaining what to fix)."""
    if not USERNAME_PATTERN.fullmatch(username):
        return None, "Usernames need 3–30 letters, numbers, dots, dashes or underscores."
    if len(password) < MIN_PASSWORD_LENGTH:
        return None, f"Passwords need at least {MIN_PASSWORD_LENGTH} characters."
    salt = secrets.token_bytes(16)
    try:
        with engine().begin() as db:
            result = db.execute(
                insert(users).values(
                    username=username,
                    username_key=username.lower(),
                    salt=salt,
                    password_hash=_hash(password, salt),
                )
            )
            return result.inserted_primary_key[0], None
    except IntegrityError:
        return None, "That username is taken."


def verify_user(username, password):
    """Returns (id, username), or None. Repeated wrong passwords lock the account briefly."""
    with engine().begin() as db:
        user = db.execute(select(users).where(users.c.username_key == username.lower())).mappings().first()
        if user is None:
            _hash(password, b"\0" * 16)  # same work as a real check, so timing doesn't reveal usernames
            return None
        matches = hmac.compare_digest(_hash(password, user["salt"]), user["password_hash"])
        if user["locked_until"] > time.time():
            return None
        this_user = update(users).where(users.c.id == user["id"])
        if matches:
            db.execute(this_user.values(failed_logins=0))
            return user["id"], user["username"]
        failed = user["failed_logins"] + 1
        if failed >= MAX_FAILED_LOGINS:
            db.execute(this_user.values(failed_logins=0, locked_until=time.time() + LOCK_SECONDS))
        else:
            db.execute(this_user.values(failed_logins=failed))
        return None


def create_session(user_id):
    token = secrets.token_urlsafe(32)
    now = time.time()
    with engine().begin() as db:
        db.execute(delete(sessions).where(sessions.c.expires < now))
        db.execute(insert(sessions).values(token_hash=_token_hash(token), user_id=user_id, expires=now + SESSION_SECONDS))
    return token


def user_from_session(token):
    """Returns the (id, username) a login token belongs to, or None."""
    with engine().connect() as db:
        row = db.execute(
            select(users.c.id, users.c.username)
            .join(sessions, sessions.c.user_id == users.c.id)
            .where(sessions.c.token_hash == _token_hash(token), sessions.c.expires > time.time())
        ).first()
    return (row[0], row[1]) if row else None


def end_session(token):
    with engine().begin() as db:
        db.execute(delete(sessions).where(sessions.c.token_hash == _token_hash(token)))


def new_recovery_code(user_id):
    code = secrets.token_urlsafe(18)
    with engine().begin() as db:
        db.execute(delete(recovery_codes).where(recovery_codes.c.user_id == user_id))
        db.execute(insert(recovery_codes).values(user_id=user_id, code_hash=_token_hash(code)))
    return code


def reset_password(username, code, new_password):
    """Returns None if the password changed, otherwise a message explaining the problem."""
    if len(new_password) < MIN_PASSWORD_LENGTH:
        return f"Passwords need at least {MIN_PASSWORD_LENGTH} characters."
    salt = secrets.token_bytes(16)
    with engine().begin() as db:
        row = db.execute(
            select(users.c.id, recovery_codes.c.code_hash)
            .join(recovery_codes, recovery_codes.c.user_id == users.c.id)
            .where(users.c.username_key == username.lower())
        ).first()
        if row is None or not hmac.compare_digest(row[1], _token_hash(code)):
            return "That username and recovery code don't match."
        db.execute(
            update(users)
            .where(users.c.id == row[0])
            .values(salt=salt, password_hash=_hash(new_password, salt), failed_logins=0, locked_until=0)
        )
        db.execute(delete(recovery_codes).where(recovery_codes.c.user_id == row[0]))
        db.execute(delete(sessions).where(sessions.c.user_id == row[0]))
    return None


def get_plan(user_id):
    with engine().connect() as db:
        plan = db.execute(select(plans.c.plan).where(plans.c.user_id == user_id)).scalar_one_or_none()
    return plan if plan in PLANS else DEFAULT_PLAN


def set_plan(username, plan):
    if plan not in PLANS:
        return False
    with engine().begin() as db:
        user_id = db.execute(select(users.c.id).where(users.c.username_key == username.lower())).scalar_one_or_none()
        if user_id is None:
            return False
        db.execute(delete(plans).where(plans.c.user_id == user_id))
        db.execute(insert(plans).values(user_id=user_id, plan=plan))
    return True


def _message_rules(plan):
    details = PLANS[plan]
    per_day = details["messages_per_day"]
    return [
        (True, details["messages_per_minute"], MINUTE, "You're sending messages quickly. Wait a minute and try again."),
        (True, per_day, DAY, f"You've reached today's limit of {per_day} messages. Try again tomorrow."),
    ]


def plan_models(plan):
    """The models this plan can use right now."""
    ready = bool(os.environ.get("OPENROUTER_API_KEY"))
    return [model for model in PLANS[plan]["models"] if ready or not model.startswith(OPENROUTER)]


def plan_summaries():
    """What each plan includes, from the same numbers the limits use."""
    return [
        {
            "label": plan["label"],
            "messages": plan["messages_per_day"],
            "research": plan.get("per_day", {}).get("research", LIMITS["research"][0][1]),
            "uploads": plan.get("per_day", {}).get("upload", LIMITS["upload"][0][1]),
            "tool_calls": plan["tool_calls"],
            "models": [MODELS[model] for model in plan_models(name)],
        }
        for name, plan in PLANS.items()
    ]


def usage_left(user_id, plan):
    """How much of today's allowance is left, for showing before anyone hits a limit."""
    limits = {
        "messages": ("message", PLANS[plan]["messages_per_day"]),
        "research": ("research", PLANS[plan].get("per_day", {}).get("research", LIMITS["research"][0][1])),
        "uploads": ("upload", PLANS[plan].get("per_day", {}).get("upload", LIMITS["upload"][0][1])),
    }
    shared = LIMITS["model_call"][1][1]  # everyone's model calls per day
    since = time.time() - DAY
    count = select(func.count()).select_from(usage).where(usage.c.at > since)
    with engine().connect() as db:
        left = {
            name: {"left": max(0, most - db.execute(count.where(usage.c.kind == kind, usage.c.user_id == user_id)).scalar()), "of": most}
            for name, (kind, most) in limits.items()
        }
        left["busy"] = shared - db.execute(count.where(usage.c.kind == "model_call")).scalar() <= shared // 5
    return left


def limit_message(kind, user_id=None, plan=None):
    """Returns what to tell the user if this action is over a limit, otherwise None."""
    now = time.time()
    rules = LIMITS.get(kind, [])
    if plan and kind == "message":
        rules = rules + _message_rules(plan)
    higher = PLANS[plan].get("per_day", {}).get(kind) if plan else None
    if higher:
        rules = [(True, higher, DAY, f"You've reached today's limit of {higher}. Try again tomorrow.")]
    with engine().connect() as db:
        for per_user, most, window, message in rules:
            query = select(func.count()).select_from(usage).where(usage.c.kind == kind, usage.c.at > now - window)
            if per_user:
                query = query.where(usage.c.user_id == user_id)
            if db.execute(query).scalar() >= most:
                return message
    return None


# ponytail: checking then recording can let a burst slip slightly over a limit. That's fine for
# protecting a quota, and Groq's own limits still apply. Use a transaction lock if limits get strict.
def record_usage(kind, user_id=None):
    now = time.time()
    with engine().begin() as db:
        db.execute(insert(usage).values(kind=kind, user_id=user_id, at=now))
        db.execute(delete(usage).where(usage.c.at < now - 2 * DAY))


def _active_project(db, user_id):
    """The id of the user's current project. Someone with none yet gets one holding what they had before projects."""
    row = db.execute(select(users.c.active_project, users.c.doc_names).where(users.c.id == user_id)).one()
    owned = db.execute(select(projects.c.id).where(projects.c.user_id == user_id).order_by(projects.c.created)).scalars().all()
    if row[0] in owned:
        return row[0]
    if owned:
        chosen = owned[0]
    else:
        # ponytail: two first requests at once could each make a project. Add a unique constraint if that ever shows up.
        chosen = uuid.uuid4().hex
        db.execute(insert(projects).values(id=chosen, user_id=user_id, name="My first project", doc_names=row[1], created=time.time()))
        db.execute(update(doc_chunks).where(doc_chunks.c.user_id == user_id).values(project_id=chosen))
        db.execute(
            update(conversations)
            .where(conversations.c.user_id == user_id, conversations.c.mode == "assistant")
            .values(project_id=chosen)
        )
    db.execute(update(users).where(users.c.id == user_id).values(active_project=chosen))
    return chosen


def load_setup(user_id):
    """Returns (identity or None if never saved, the current project's document names)."""
    with engine().begin() as db:
        identity = db.execute(select(users.c.identity).where(users.c.id == user_id)).scalar_one()
        names = db.execute(select(projects.c.doc_names).where(projects.c.id == _active_project(db, user_id))).scalar_one()
    return (json.loads(identity) if identity else None), json.loads(names)


def list_projects(user_id):
    """Returns (projects with their document names, id of the current one)."""
    with engine().begin() as db:
        current = _active_project(db, user_id)
        rows = db.execute(
            select(projects.c.id, projects.c.name, projects.c.doc_names).where(projects.c.user_id == user_id).order_by(projects.c.created)
        ).all()
    return [{"id": id, "name": name, "documents": json.loads(names)} for id, name, names in rows], current


def create_project(user_id, name):
    """Makes a project and switches to it. Returns its id, or None at the limit."""
    with engine().begin() as db:
        _active_project(db, user_id)
        count = db.execute(select(func.count()).select_from(projects).where(projects.c.user_id == user_id)).scalar_one()
        if count >= MAX_PROJECTS:
            return None
        project_id = uuid.uuid4().hex
        db.execute(insert(projects).values(id=project_id, user_id=user_id, name=name, created=time.time()))
        db.execute(update(users).where(users.c.id == user_id).values(active_project=project_id))
    return project_id


def switch_project(user_id, project_id):
    with engine().begin() as db:
        owned = db.execute(select(projects.c.id).where(projects.c.id == project_id, projects.c.user_id == user_id)).first()
        if owned:
            db.execute(update(users).where(users.c.id == user_id).values(active_project=project_id))
    return bool(owned)


def delete_project(user_id, project_id):
    """Deletes a project with its documents and chats. The last project can't be deleted."""
    with engine().begin() as db:
        _active_project(db, user_id)
        ids = db.execute(select(projects.c.id).where(projects.c.user_id == user_id)).scalars().all()
        if project_id not in ids or len(ids) < 2:
            return False
        db.execute(delete(projects).where(projects.c.id == project_id))
        db.execute(update(users).where(users.c.id == user_id, users.c.active_project == project_id).values(active_project=None))
    return True


def save_identity(user_id, identity):
    with engine().begin() as db:
        db.execute(update(users).where(users.c.id == user_id).values(identity=json.dumps(identity)))


def add_documents(user_id, names, chunks):
    """Adds documents to the current project, replacing any with the same name. Returns the names now there, or None if full.

    chunks is a list of (source, page, text).
    """
    with engine().begin() as db:
        project_id = _active_project(db, user_id)
        db.execute(delete(doc_chunks).where(doc_chunks.c.project_id == project_id, doc_chunks.c.source.in_(names)))
        stored = db.execute(select(func.count()).select_from(doc_chunks).where(doc_chunks.c.project_id == project_id)).scalar_one()
        if stored + len(chunks) > MAX_CHUNKS_PER_USER:
            return None
        db.execute(
            insert(doc_chunks),
            [{"user_id": user_id, "project_id": project_id, "source": s, "page": p, "content": c} for s, p, c in chunks],
        )
        old = json.loads(db.execute(select(projects.c.doc_names).where(projects.c.id == project_id)).scalar_one())
        every = [name for name in old if name not in names] + names
        db.execute(update(projects).where(projects.c.id == project_id).values(doc_names=json.dumps(every)))
    return every


def document_page(user_id, name, page):
    """The text of one page of a document in the current project, or None if there isn't one."""
    with engine().begin() as db:
        pieces = db.execute(
            select(doc_chunks.c.content)
            .where(doc_chunks.c.project_id == _active_project(db, user_id), doc_chunks.c.source == name, doc_chunks.c.page == page)
            .order_by(doc_chunks.c.id)
        ).scalars().all()
    return pieces[0] + "".join(piece[CHUNK_OVERLAP:] for piece in pieces[1:]) if pieces else None


def remove_document(user_id, name):
    """Takes one document out of the current project. Returns the names left."""
    with engine().begin() as db:
        project_id = _active_project(db, user_id)
        db.execute(delete(doc_chunks).where(doc_chunks.c.project_id == project_id, doc_chunks.c.source == name))
        old = json.loads(db.execute(select(projects.c.doc_names).where(projects.c.id == project_id)).scalar_one())
        left = [kept for kept in old if kept != name]
        db.execute(update(projects).where(projects.c.id == project_id).values(doc_names=json.dumps(left)))
    return left


def search_documents(user_id, query, limit=3):
    """Returns (text, sources) for the chunks that best match the query's words. Sources are {"label"}.

    A request about the documents as a whole, like "summarize my documents", returns the start of each one.
    """
    # Any word can match, because people ask in sentences that don't appear word for word in documents
    words = re.findall(r"\w+", query)[:30]
    if not words:
        return "", []
    asked = {word.lower() for word in words}
    if asked & OVERVIEW_SUBJECTS and asked <= OVERVIEW_SUBJECTS | OVERVIEW_FILLER:
        return _document_openings(user_id)
    terms = " OR ".join(words)
    tsquery = func.websearch_to_tsquery(literal_column("'english'"), terms)
    with engine().begin() as db:
        project_id = _active_project(db, user_id)
        rows = db.execute(
            select(doc_chunks.c.source, doc_chunks.c.page, doc_chunks.c.content)
            .where(doc_chunks.c.project_id == project_id, doc_chunks.c.search.op("@@")(tsquery))
            .order_by(func.ts_rank(doc_chunks.c.search, tsquery).desc())
            .limit(limit)
        ).all()
    return _passages(rows)


def _document_openings(user_id):
    """The first chunks of every document, sharing OVERVIEW_CHUNKS between them."""
    with engine().begin() as db:
        project_id = _active_project(db, user_id)
    each = max(1, OVERVIEW_CHUNKS // max(1, len(load_setup(user_id)[1])))
    position = func.row_number().over(partition_by=doc_chunks.c.source, order_by=doc_chunks.c.id)
    ranked = (
        select(doc_chunks.c.id, doc_chunks.c.source, doc_chunks.c.page, doc_chunks.c.content, position.label("position"))
        .where(doc_chunks.c.project_id == project_id)
        .subquery()
    )
    with engine().connect() as db:
        rows = db.execute(
            select(ranked.c.source, ranked.c.page, ranked.c.content).where(ranked.c.position <= each).order_by(ranked.c.id)
        ).all()
    return _passages(rows)


def _passages(rows):
    sources = []
    for source, page, _ in rows:
        label = {"label": f"{source} (page {page})"}
        if label not in sources:
            sources.append(label)
    return "\n\n".join(row[2] for row in rows), sources


def create_conversation(user_id, mode, title):
    conversation_id = uuid.uuid4().hex
    with engine().begin() as db:
        # Assistant chats belong to the current project. General chats belong to none.
        project_id = _active_project(db, user_id) if mode == "assistant" else None
        db.execute(
            insert(conversations).values(
                id=conversation_id, user_id=user_id, mode=mode, title=title, updated=time.time(), project_id=project_id
            )
        )
    return conversation_id


def list_conversations(user_id, mode, limit=50):
    """Pinned chats come first, then the most recently used."""
    pinned = pins.c.conversation_id.isnot(None)
    with engine().begin() as db:
        # Assistant chats are listed per project
        in_project = conversations.c.project_id == _active_project(db, user_id) if mode == "assistant" else true()
        rows = db.execute(
            select(conversations.c.id, conversations.c.title, conversations.c.updated, pinned.label("pinned"))
            .select_from(conversations.outerjoin(pins, pins.c.conversation_id == conversations.c.id))
            .where(conversations.c.user_id == user_id, conversations.c.mode == mode, in_project)
            .order_by(pinned.desc(), conversations.c.updated.desc())
            .limit(limit)
        ).mappings().all()
    return [dict(row) for row in rows]


# ponytail: a plain substring scan of one user's messages. Add a trigram index if histories get large.
def search_messages(user_id, query, limit=20):
    """The user's chats whose title or messages contain the query, newest first, one result per chat."""
    query = query.strip()[:100]
    if len(query) < 2:
        return []
    hit = messages.c.content.icontains(query, autoescape=True) & (messages.c.error == 0)
    chats = (
        select(conversations.c.id, conversations.c.title, conversations.c.mode, func.min(messages.c.id).filter(hit).label("hit"))
        .select_from(conversations.outerjoin(messages, messages.c.conversation_id == conversations.c.id))
        .where(conversations.c.user_id == user_id)
        .group_by(conversations.c.id)
        .having(func.bool_or(hit) | conversations.c.title.icontains(query, autoescape=True))
        .order_by(conversations.c.updated.desc())
        .limit(limit)
    )
    results = []
    with engine().connect() as db:
        for chat in db.execute(chats).mappings().all():
            snippet = ""
            if chat["hit"] is not None:
                text = db.execute(select(messages.c.content).where(messages.c.id == chat["hit"])).scalar_one()
                text = " ".join(text.split())
                start = max(0, text.lower().find(" ".join(query.lower().split())) - 40)
                snippet = ("…" if start else "") + text[start : start + 120] + ("…" if len(text) > start + 120 else "")
            results.append({"id": chat["id"], "title": chat["title"], "mode": chat["mode"], "snippet": snippet})
    return results


def update_conversation(user_id, conversation_id, title=None, pinned=None):
    """Renames or pins a chat the user owns. Returns False if it isn't theirs."""
    if not conversation_exists(user_id, conversation_id):
        return False
    with engine().begin() as db:
        if title is not None:
            db.execute(update(conversations).where(conversations.c.id == conversation_id).values(title=title))
        if pinned is not None:
            db.execute(delete(pins).where(pins.c.conversation_id == conversation_id))
            if pinned:
                db.execute(insert(pins).values(conversation_id=conversation_id))
    return True


def truncate_messages(user_id, conversation_id, keep):
    """Deletes every message after the first `keep`, for editing and regenerating. Returns False if not theirs."""
    if not conversation_exists(user_id, conversation_id):
        return False
    kept = select(messages.c.id).where(messages.c.conversation_id == conversation_id).order_by(messages.c.id).limit(keep)
    with engine().begin() as db:
        db.execute(
            delete(messages).where(messages.c.conversation_id == conversation_id, messages.c.id.not_in(kept.scalar_subquery()))
        )
    return True


def list_memories(user_id):
    with engine().connect() as db:
        rows = db.execute(
            select(memories.c.id, memories.c.content).where(memories.c.user_id == user_id).order_by(memories.c.id)
        ).mappings().all()
    return [dict(row) for row in rows]


def add_memory(user_id, content):
    """Saves a fact about the user. Returns False if it's empty, a repeat, or the list is full."""
    content = " ".join(content.split())[:MAX_MEMORY_CHARS]
    existing = [memory["content"].lower() for memory in list_memories(user_id)]
    if not content or content.lower() in existing or len(existing) >= MAX_MEMORIES:
        return False
    with engine().begin() as db:
        db.execute(insert(memories).values(user_id=user_id, content=content, created=time.time()))
    return True


def delete_memory(user_id, memory_id=None):
    """Deletes one memory, or all of them when memory_id is None."""
    query = delete(memories).where(memories.c.user_id == user_id)
    if memory_id is not None:
        query = query.where(memories.c.id == memory_id)
    with engine().begin() as db:
        db.execute(query)


def share_conversation(user_id, conversation_id):
    """Returns a new public token for a snapshot of the chat, replacing any older link. None if not theirs."""
    if not conversation_exists(user_id, conversation_id):
        return None
    with engine().connect() as db:
        title = db.execute(select(conversations.c.title).where(conversations.c.id == conversation_id)).scalar_one()
    snapshot = [
        {"role": m["role"], "content": m["content"], "sources": m["sources"]}
        for m in load_messages(user_id, conversation_id)
        if not m["error"]
    ]
    token = secrets.token_urlsafe(16)
    with engine().begin() as db:
        db.execute(delete(shares).where(shares.c.conversation_id == conversation_id))
        db.execute(
            insert(shares).values(
                token_hash=_token_hash(token),
                conversation_id=conversation_id,
                title=title,
                snapshot=json.dumps(snapshot),
                created=time.time(),
            )
        )
    return token


def unshare_conversation(user_id, conversation_id):
    if conversation_exists(user_id, conversation_id):
        with engine().begin() as db:
            db.execute(delete(shares).where(shares.c.conversation_id == conversation_id))


def get_share(token):
    """Returns the public snapshot for a share link, or None. It never says who shared it."""
    with engine().connect() as db:
        row = db.execute(
            select(shares.c.title, shares.c.snapshot, shares.c.created).where(shares.c.token_hash == _token_hash(token))
        ).first()
    return {"title": row[0], "messages": json.loads(row[1]), "created": row[2]} if row else None


def conversation_exists(user_id, conversation_id):
    with engine().connect() as db:
        return (
            db.execute(
                select(conversations.c.id).where(conversations.c.id == conversation_id, conversations.c.user_id == user_id)
            ).first()
            is not None
        )


def delete_conversation(user_id, conversation_id):
    with engine().begin() as db:
        db.execute(delete(conversations).where(conversations.c.id == conversation_id, conversations.c.user_id == user_id))


def load_messages(user_id, conversation_id):
    """The last reply also says how many versions it has, and which one is shown."""
    with engine().connect() as db:
        rows = db.execute(
            select(messages.c.id, messages.c.role, messages.c.content, messages.c.sources, messages.c.error)
            .join(conversations, conversations.c.id == messages.c.conversation_id)
            .where(messages.c.conversation_id == conversation_id, conversations.c.user_id == user_id)
            .order_by(messages.c.id)
        ).mappings().all()
        chosen = []
        if rows and rows[-1]["role"] == "assistant":
            chosen = db.execute(
                select(reply_versions.c.selected).where(reply_versions.c.message_id == rows[-1]["id"]).order_by(reply_versions.c.id)
            ).scalars().all()
    loaded = [
        {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources"]),
            "error": bool(row["error"]),
        }
        for row in rows
    ]
    if len(chosen) > 1:
        loaded[-1].update(versions=len(chosen), version=chosen.index(1) if 1 in chosen else len(chosen) - 1)
    return loaded


def update_reply(message_id, content, sources=(), error=False, version_id=None):
    """Saves a reply as it streams in, so stopping part way keeps what was written."""
    values = {"content": content, "sources": json.dumps(list(sources)), "error": int(error)}
    with engine().begin() as db:
        db.execute(update(messages).where(messages.c.id == message_id).values(**values))
        if version_id:
            db.execute(update(reply_versions).where(reply_versions.c.id == version_id).values(**values))


def start_regenerate(user_id, conversation_id, placeholder):
    """Keeps the last reply as a version and starts a new one in its place.

    Returns {"question", "reply_id", "version_id", "versions"}, or None if the chat doesn't end with a question and reply.
    """
    with engine().begin() as db:
        owned = db.execute(
            update(conversations)
            .where(conversations.c.id == conversation_id, conversations.c.user_id == user_id)
            .values(updated=time.time())
        ).rowcount
        if not owned:
            return None
        last = db.execute(
            select(messages.c.id, messages.c.role, messages.c.content, messages.c.sources, messages.c.error)
            .where(messages.c.conversation_id == conversation_id)
            .order_by(messages.c.id.desc())
            .limit(2)
        ).all()
        if len(last) < 2 or last[0].role != "assistant" or last[1].role != "user":
            return None
        reply, question = last
        count = db.execute(select(func.count()).select_from(reply_versions).where(reply_versions.c.message_id == reply.id)).scalar()
        # The first regeneration keeps the original reply, unless it was an error
        if count == 0 and not reply.error:
            db.execute(
                insert(reply_versions).values(
                    message_id=reply.id, content=reply.content, sources=reply.sources, error=0, selected=0
                )
            )
            count = 1
        db.execute(update(reply_versions).where(reply_versions.c.message_id == reply.id).values(selected=0))
        version_id = db.execute(
            insert(reply_versions)
            .values(message_id=reply.id, content=placeholder, sources="[]", error=1, selected=1)
            .returning(reply_versions.c.id)
        ).scalar_one()
        db.execute(update(messages).where(messages.c.id == reply.id).values(content=placeholder, sources="[]", error=1))
    return {"question": question.content, "reply_id": reply.id, "version_id": version_id, "versions": count + 1}


def select_version(user_id, message_id, index):
    """Shows another version of the last reply in a chat. Returns the version, or None if that isn't possible."""
    with engine().begin() as db:
        conversation_id = db.execute(
            select(messages.c.conversation_id)
            .join(conversations, conversations.c.id == messages.c.conversation_id)
            .where(messages.c.id == message_id, conversations.c.user_id == user_id)
        ).scalar()
        if conversation_id is None:
            return None
        newest = db.execute(select(func.max(messages.c.id)).where(messages.c.conversation_id == conversation_id)).scalar()
        versions = db.execute(
            select(reply_versions).where(reply_versions.c.message_id == message_id).order_by(reply_versions.c.id)
        ).all()
        if newest != message_id or not 0 <= index < len(versions):
            return None
        chosen = versions[index]
        db.execute(update(reply_versions).where(reply_versions.c.message_id == message_id).values(selected=0))
        db.execute(update(reply_versions).where(reply_versions.c.id == chosen.id).values(selected=1))
        db.execute(
            update(messages)
            .where(messages.c.id == message_id)
            .values(content=chosen.content, sources=chosen.sources, error=chosen.error)
        )
    return {
        "content": chosen.content,
        "sources": json.loads(chosen.sources),
        "error": bool(chosen.error),
        "versions": len(versions),
        "version": index,
    }


def add_message(user_id, conversation_id, role, content, sources=(), error=False):
    with engine().begin() as db:
        owned = db.execute(
            update(conversations)
            .where(conversations.c.id == conversation_id, conversations.c.user_id == user_id)
            .values(updated=time.time())
        ).rowcount
        if not owned:
            raise PermissionError("That chat belongs to another user.")
        return db.execute(
            insert(messages)
            .values(
                conversation_id=conversation_id,
                role=role,
                content=content,
                sources=json.dumps(list(sources)),
                error=int(error),
            )
            .returning(messages.c.id)
        ).scalar_one()


def export_user_data(user_id):
    identity, doc_names = load_setup(user_id)
    with engine().connect() as db:
        username = db.execute(select(users.c.username).where(users.c.id == user_id)).scalar_one()
        rows = db.execute(
            select(conversations.c.id, conversations.c.mode, conversations.c.title).where(conversations.c.user_id == user_id)
        ).all()
    chats = [{"mode": mode, "title": title, "messages": load_messages(user_id, chat)} for chat, mode, title in rows]
    saved = [memory["content"] for memory in list_memories(user_id)]
    return {"username": username, "setup": identity, "documents": doc_names, "memories": saved, "chats": chats}


def delete_account(user_id, password):
    """Deletes the account and all its data if the password is right."""
    with engine().begin() as db:
        user = db.execute(select(users.c.salt, users.c.password_hash).where(users.c.id == user_id)).first()
        if user is None or not hmac.compare_digest(_hash(password, user[0]), user[1]):
            return False
        db.execute(delete(usage).where(usage.c.user_id == user_id))
        db.execute(delete(users).where(users.c.id == user_id))
    return True


if __name__ == "__main__":
    # python _store.py init-db
    # python _store.py set-plan <username> <free|paid>
    import sys

    if sys.argv[1:] == ["init-db"]:
        init_db()
    elif len(sys.argv) == 4 and sys.argv[1] == "set-plan":
        sys.exit(0 if set_plan(sys.argv[2], sys.argv[3]) else "No such user or plan.")
    else:
        sys.exit("Usage: python _store.py init-db | set-plan <username> <free|paid>")
