"""
tg_ai_answer_api.py  -  Telethon userbot (FAST version, direct API, no AI bot)
Channel post -> LLM API (Groq/Gemini/OpenRouter/Cerebras) -> send answer to target

    pip install telethon aiohttp

Switch ARMED:
    False = only LISTEN (prints every post it sees, never answers)
    True  = listen AND answer
You can flip it while running:
    - type  on / off / status  in the terminal, or
    - send  on / off / status  to your "Saved Messages"
"""
import asyncio
import base64
import os
import re
import time

import aiohttp
from telethon import TelegramClient, events, utils
from telethon.errors import FloodWaitError
from telethon.tl import types
from telethon.tl.functions.channels import GetFullChannelRequest
from telethon.tl.functions.messages import GetDiscussionMessageRequest
from telethon.tl.functions.users import GetFullUserRequest
from telethon.tl.types import PeerChannel
from telethon.sessions import StringSession

# ====================== SETTINGS ======================
API_ID = int(os.environ.get("API_ID", "123456"))
API_HASH = os.environ.get("API_HASH", "your_api_hash")
SESSION_STRING = os.environ.get("SESSION_STRING") or os.environ.get("SESSION")   # accepts both secret names
SESSION = StringSession(SESSION_STRING) if SESSION_STRING else "tg_ai_answer"

def peer(v):
    v = (v or "").strip()
    return int(v) if re.fullmatch(r"-?\d+", v) else (v or None)

CHANNEL = peer(os.environ.get("CHANNEL", "@channel_username"))
TARGET = peer(os.environ.get("TARGET"))        # "@someone" -> send there | None -> comment under the post

# ---- LLM API (any OpenAI-compatible endpoint) ----
# Groq (fastest, default):
#   API_URL = https://api.groq.com/openai/v1/chat/completions
# Gemini:
#   API_URL = https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
#   MODEL   = gemini-2.5-flash-lite   (check AI Studio for current names)
# OpenRouter:
#   API_URL = https://openrouter.ai/api/v1/chat/completions
API_URL = os.environ.get("API_URL", "https://api.groq.com/openai/v1/chat/completions")
# No key inside the code: it is read from the API_KEY environment variable,
# or (if not set) from a file named api_key.txt next to this script.
API_KEY = (os.environ.get("API_KEY") or os.environ.get("AI_API") or os.environ.get("GROQ_API_KEY") or "").strip()   # accepts all these secret names
if not API_KEY and os.path.exists("api_key.txt"):
    with open("api_key.txt", encoding="utf-8") as f:
        API_KEY = f.read().strip()
if not API_KEY:
    raise SystemExit("API key missing: set the API_KEY environment variable or create api_key.txt with the key inside.")
MODEL = os.environ.get("MODEL") or "openai/gpt-oss-20b"                 # text questions (fastest)
VISION_MODEL = os.environ.get("VISION_MODEL") or "qwen/qwen3.8-27b"  # photo questions
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "60"))      # short answer = faster
KEEPALIVE = float(os.environ.get("KEEPALIVE", "45"))      # tiny ping every N sec so the connection stays warm (0 = off)

ARMED = os.environ.get("ARMED", "false").lower() == "true"
BACKUP_DELAY = float(os.environ.get("BACKUP_DELAY", "0"))
OTHER_ACCOUNTS = {int(x) for x in os.environ.get("OTHER_ACCOUNTS", "").replace(" ", "").split(",") if x}
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "1.0"))
PHOTO_THUMB = os.environ.get("PHOTO_THUMB")   # e.g. "-2" = second-largest size (smaller = faster download). empty = full size
ANSWER_TIMEOUT = 15              # seconds to wait for the API
DEBUG_ALL_CHATS = False

PROMPT = (
    "Answer like a real person typing fast in a chat. Reply with ONLY the answer: "
    "a few words or one short sentence, casual, no markdown, no explanation, no reasoning. "
    "If it has options (A/B/C/D), give just the letter and short text. "
    "Same language as the question. If unsure, give your best short guess."
)
# =====================================================

client = TelegramClient(SESSION, API_ID, API_HASH)
S = {"channel": None, "channel_id": None, "http": None,
     "current": 0, "seen": set(), "last_id": 0}


# ---------- helpers ----------
def set_armed(value: bool):
    global ARMED
    ARMED = value
    print(f"[MODE] ARMED = {ARMED}  ->  {'ANSWERING' if ARMED else 'listening only'}")


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()   # drop reasoning blocks
    return text[:500]


# ---------- LLM API call ----------
async def ask_api(question: str, photo_bytes: bytes = None):
    if photo_bytes:
        b64 = base64.b64encode(photo_bytes).decode()
        content = [
            {"type": "text", "text": question or "Answer the question in the image."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        model = VISION_MODEL
    else:
        content, model = question, MODEL

    body = {
        "model": model,
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": content}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    }
    ml = model.lower()
    if "gpt-oss" in ml:                       # these models "think" first: keep it short, leave room for the answer
        body["reasoning_effort"] = "low"
        body["max_tokens"] = max(MAX_TOKENS, 300)
    elif "qwen" in ml:                        # qwen thinks by default: switch thinking off for speed
        body["reasoning_effort"] = "none"
    for attempt in range(2):
        try:
            async with S["http"].post(API_URL, json=body) as r:
                data = await r.json(content_type=None)
                if r.status == 200:
                    return clean(data["choices"][0]["message"]["content"])
                print(f"[API] status {r.status}: {str(data)[:200]}")
                if r.status == 400 and "reasoning_effort" in body and attempt == 0:
                    body.pop("reasoning_effort")
                    body["max_tokens"] = max(MAX_TOKENS, 300)
                    continue
                if r.status in (429, 500, 502, 503) and attempt == 0:
                    await asyncio.sleep(0.3)
                    continue
                return None
        except asyncio.TimeoutError:
            print("[API] timeout")
            return None
        except Exception as e:
            print(f"[API] error: {e!r}")
            if attempt == 0:
                continue
            return None
    return None


async def keepalive():
    """Tiny request so the HTTPS connection never goes cold (saves ~100-300 ms on the real one)."""
    body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    while True:
        await asyncio.sleep(KEEPALIVE)
        try:
            async with S["http"].post(API_URL, json=body) as r:
                await r.read()
        except Exception:
            pass


# ---------- 1) watch the channel ----------
@client.on(events.NewMessage())
async def on_any_message(event):
    if DEBUG_ALL_CHATS:
        print(f"[DEBUG] chat_id={event.chat_id} msg={event.id}")
    if event.chat_id == S["channel_id"]:
        await handle_post(event.message, "event")


async def handle_post(msg, via):
    text = msg.raw_text or ""
    if msg.id in S["seen"]:
        return
    if not text and not msg.photo:
        return
    S["seen"].add(msg.id)
    S["last_id"] = max(S["last_id"], msg.id)

    lag = time.time() - msg.date.timestamp()
    print(f"[LISTEN] post #{msg.id} via={via} | lag={lag:.1f}s | photo={bool(msg.photo)} | text={text[:60]!r}")

    if not ARMED:
        return
    await ask_and_answer(msg)


async def poller():
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        try:
            msgs = await client.get_messages(S["channel"], limit=3, min_id=S["last_id"])
        except FloodWaitError as e:
            await asyncio.sleep(e.seconds + 1)
            continue
        except Exception as e:
            print(f"[POLL] error: {e!r}")
            continue
        for m in sorted(msgs, key=lambda x: x.id):
            if m.id > S["last_id"] and m.id not in S["seen"]:
                asyncio.create_task(handle_post(m, "poll"))


async def ask_and_answer(msg):
    S["current"] = msg.id                      # newest post wins
    t0 = time.perf_counter()

    # find the comment thread NOW, in parallel, so sending later needs no extra round trip
    disc_task = None if TARGET else asyncio.create_task(find_discussion(msg.id))

    photo_bytes = None
    if msg.photo:
        try:
            photo_bytes = await msg.download_media(file=bytes, thumb=int(PHOTO_THUMB) if PHOTO_THUMB else None)
        except Exception:
            photo_bytes = await msg.download_media(file=bytes)   # fallback: full size
    t_dl = time.perf_counter()

    answer = await ask_api(msg.raw_text or "", photo_bytes)
    t_got = time.perf_counter()

    if not answer:
        print(f"[FAIL] no answer for post #{msg.id}")
        return
    if S["current"] != msg.id:
        print(f"[SKIP] post #{msg.id} replaced by a newer post")
        return

    # backup logic: wait until BACKUP_DELAY (counted from the post), then see if someone already answered
    if BACKUP_DELAY > 0:
        wait = BACKUP_DELAY - (time.perf_counter() - t0)
        if wait > 0:
            await asyncio.sleep(wait)
        if not TARGET and await already_answered(msg.id):
            print(f"[BACKUP] another account already answered post #{msg.id} -> staying quiet")
            return
        print(f"[BACKUP] nobody answered post #{msg.id} -> answering now")

    t_ready = time.perf_counter()
    if TARGET:
        await client.send_message(TARGET, answer)
    else:
        disc = await disc_task if disc_task else None
        if disc:
            await client.send_message(disc[0], answer, reply_to=disc[1])
        else:
            await client.send_message(S["channel"], answer, comment_to=msg.id)   # slower fallback
    t_end = time.perf_counter()
    print(f"[ANSWER] {answer!r}")
    print(f"[TIME] photo_dl={t_dl - t0:.2f}s | api={t_got - t_dl:.2f}s | "
          f"backup_wait={t_ready - t_got:.2f}s | send={t_end - t_ready:.2f}s | "
          f"mine={t_end - t0:.2f}s | SINCE_POST={time.time() - msg.date.timestamp():.1f}s (+-1s)")


async def find_discussion(post_id):
    """Returns (discussion_chat, message_id) for commenting. Retries a few times because
    Telegram forwards the post to the discussion group a moment after it appears."""
    for _ in range(15):
        try:
            r = await client(GetDiscussionMessageRequest(peer=S["channel"], msg_id=post_id))
            m = r.messages[0]
            chat = next(c for c in r.chats if c.id == m.peer_id.channel_id)
            return chat, m.id
        except Exception:
            await asyncio.sleep(0.15)
    return None


async def already_answered(post_id) -> bool:
    if not OTHER_ACCOUNTS:
        return False
    try:
        async for m in client.iter_messages(S["channel"], reply_to=post_id, limit=30):
            if m.sender_id in OTHER_ACCOUNTS:
                return True
    except Exception as e:
        print(f"[BACKUP] could not read comments: {e!r}")
    return False


# ---------- 2) ON/OFF from Saved Messages ----------
@client.on(events.NewMessage(chats="me", outgoing=True))
async def on_saved(event):
    t = (event.raw_text or "").strip().lower()
    if t in ("on", "/on"):
        set_armed(True)
        await event.respond("ARMED = True")
    elif t in ("off", "/off"):
        set_armed(False)
        await event.respond("ARMED = False")
    elif t in ("status", "/status"):
        await event.respond(f"ARMED = {ARMED}")


# ---------- 3) ON/OFF from terminal ----------
async def console():
    loop = asyncio.get_running_loop()
    while True:
        try:
            cmd = (await loop.run_in_executor(None, input)).strip().lower()
        except (EOFError, OSError):
            return
        if cmd in ("on", "1", "true"):
            set_armed(True)
        elif cmd in ("off", "0", "false"):
            set_armed(False)
        elif cmd == "status":
            print(f"[MODE] ARMED = {ARMED}")


# ---------- main ----------
def fmt_status(st) -> str:
    if isinstance(st, types.UserStatusOnline):
        return "online now"
    if isinstance(st, types.UserStatusOffline):
        return f"last seen {st.was_online:%Y-%m-%d %H:%M} UTC"
    if isinstance(st, types.UserStatusRecently):
        return "last seen recently"
    if isinstance(st, types.UserStatusLastWeek):
        return "last seen within a week"
    if isinstance(st, types.UserStatusLastMonth):
        return "last seen within a month"
    return "last seen hidden/unknown"


async def show_target():
    if not TARGET:
        print("[TARGET] none -> answers are posted as a COMMENT under the post")
        return
    try:
        ent = await client.get_entity(TARGET)
        if isinstance(ent, types.User):
            full = await client(GetFullUserRequest(ent))
            name = " ".join(x for x in (ent.first_name, ent.last_name) if x)
            print(f"[TARGET] {'bot' if ent.bot else 'user'}: {name} (@{ent.username})  id={ent.id}")
            print(f"[TARGET] bio    : {full.full_user.about or '-'}")
            print(f"[TARGET] status : {'bot (no last seen)' if ent.bot else fmt_status(ent.status)}")
        else:
            about = "-"
            if isinstance(ent, types.Channel):
                about = (await client(GetFullChannelRequest(ent))).full_chat.about or "-"
            print(f"[TARGET] chat/channel: {getattr(ent, 'title', TARGET)}  id={utils.get_peer_id(ent)}")
            print(f"[TARGET] about  : {about}")
    except Exception as e:
        print(f"[TARGET] WARNING: could not look up {TARGET!r} ({e.__class__.__name__}) -> check the TARGET secret")


async def show_channel():
    """Startup only: prints channel details (does not slow answers)."""
    ch = S["channel"]
    try:
        full = await client(GetFullChannelRequest(ch))
        fc = full.full_chat
        uname = f"@{ch.username}" if getattr(ch, "username", None) else "-"
        print(f"[CHANNEL] title   : {getattr(ch, 'title', '-')}  ({uname})")
        print(f"[CHANNEL] id      : {S['channel_id']}")
        print(f"[CHANNEL] members : {getattr(fc, 'participants_count', '-')}")
        print(f"[CHANNEL] about   : {(fc.about or '-')[:100]}")
        linked = getattr(fc, "linked_chat_id", None)
        print(f"[CHANNEL] comments: {'ON (discussion group id=' + str(linked) + ')' if linked else 'OFF / no discussion group'}")
    except Exception as e:
        print(f"[CHANNEL] could not read details ({e.__class__.__name__})")


async def resolve(v):
    if isinstance(v, int) and v > 0:
        try:
            return await client.get_entity(PeerChannel(v))
        except Exception:
            pass
    return await client.get_entity(v)


async def main():
    await client.start()
    me = await client.get_me()
    await client.get_dialogs()

    S["http"] = aiohttp.ClientSession(
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        timeout=aiohttp.ClientTimeout(total=ANSWER_TIMEOUT),
        connector=aiohttp.TCPConnector(keepalive_timeout=120, ttl_dns_cache=600),
    )

    S["channel"] = await resolve(CHANNEL)
    S["channel_id"] = utils.get_peer_id(S["channel"])

    name = " ".join(x for x in (me.first_name, me.last_name) if x)
    print("=" * 50)
    print(f"[ACCOUNT] name    : {name}")
    print(f"[ACCOUNT] username: @{me.username}" if me.username else "[ACCOUNT] username: -")
    print(f"[ACCOUNT] id      : {me.id}")
    print(f"[ACCOUNT] premium : {bool(getattr(me, 'premium', False))}")
    await show_channel()
    print(f"[START] api     : {API_URL}  model={MODEL}  vision={VISION_MODEL}")
    print(f"[START] backup  : delay={BACKUP_DELAY}s  others={sorted(OTHER_ACCOUNTS) or '-'}")
    await show_target()
    print("=" * 50)

    # warm-up: opens the HTTPS connection now and tests the key
    t = time.perf_counter()
    test = await ask_api("Say OK")
    print(f"[API] warm-up: {test!r} in {time.perf_counter() - t:.2f}s" if test else "[API] WARNING: warm-up failed -> check API_KEY / API_URL / MODEL")

    try:
        await client.get_permissions(S["channel"], me)
        print("[CHECK] this account is a member of the channel: OK")
    except Exception as e:
        print(f"[CHECK] WARNING: cannot confirm membership ({e.__class__.__name__}) -> JOIN the channel with this account!")
    last = await client.get_messages(S["channel"], limit=1)
    if last:
        S["last_id"] = last[0].id
        print(f"[CHECK] latest post in channel: #{last[0].id} {(last[0].raw_text or '[photo]')[:50]!r}  <- is this the right channel?")
    else:
        print("[CHECK] WARNING: no readable posts in this channel (wrong channel, or not a member?)")

    set_armed(ARMED)
    print(f"[READY] listening...  (type on / off / status)  poll={POLL_INTERVAL}s")

    asyncio.create_task(console())
    if POLL_INTERVAL > 0:
        asyncio.create_task(poller())
    if KEEPALIVE > 0:
        asyncio.create_task(keepalive())
    await client.run_until_disconnected()


client.loop.run_until_complete(main())
