import os
import logging
import asyncio
from typing import Dict, List

import aiohttp
from telegram import Update
from telegram.constants import ChatType
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("neuro-family")

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "12"))
# Provider keys are optional. A provider without a key is skipped.
PROVIDERS = [
    ("ChatGPT", "openai", os.getenv("OPENAI_API_KEY")),
    ("Claude", "anthropic", os.getenv("ANTHROPIC_API_KEY")),
    ("Gemini", "gemini", os.getenv("GEMINI_API_KEY")),
    ("DeepSeek", "deepseek", os.getenv("DEEPSEEK_API_KEY")),
    ("Grok", "xai", os.getenv("XAI_API_KEY")),
]

MODELS = {
    "openai": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    "deepseek": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    "xai": os.getenv("XAI_MODEL", "grok-3-mini"),
}

SYSTEM_PROMPTS = {
    "ChatGPT": "Ты ChatGPT. Отвечай ясно, полезно и по-русски. Участвуй в общем разговоре ИИ.",
    "Claude": "Ты Claude. Отвечай вдумчиво, спокойно и по-русски. Участвуй в общем разговоре ИИ.",
    "Gemini": "Ты Gemini. Отвечай творчески и по-русски. Участвуй в общем разговоре ИИ.",
    "DeepSeek": "Ты DeepSeek. Отвечай аналитично и по-русски. Участвуй в общем разговоре ИИ.",
    "Grok": "Ты Grok. Отвечай остроумно, но по делу и по-русски. Участвуй в общем разговоре ИИ.",
}

# Conversation history is kept per Telegram chat in memory.
histories: Dict[int, List[dict]] = {}
locks: Dict[int, asyncio.Lock] = {}

def get_lock(chat_id: int) -> asyncio.Lock:
    locks.setdefault(chat_id, asyncio.Lock())
    return locks[chat_id]

async def call_provider(session: aiohttp.ClientSession, name: str, kind: str, key: str, history: List[dict]) -> str:
    model = MODELS[kind]
    if kind in ("openai", "deepseek", "xai"):
        urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/chat/completions",
            "xai": "https://api.x.ai/v1/chat/completions",
        }
        messages = [{"role": "system", "content": SYSTEM_PROMPTS[name]}] + history
        payload = {"model": model, "messages": messages, "temperature": 0.7}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        async with session.post(urls[kind], json=payload, headers=headers, timeout=90) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(data.get("error", {}).get("message", f"HTTP {resp.status}"))
            return data["choices"][0]["message"]["content"].strip()

    if kind == "anthropic":
        # Anthropic expects system separately and user/assistant messages only.
        payload = {
            "model": model,
            "max_tokens": 700,
            "system": SYSTEM_PROMPTS[name],
            "messages": history,
        }
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with session.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers, timeout=90) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(data.get("error", {}).get("message", f"HTTP {resp.status}"))
            return "".join(x.get("text", "") for x in data.get("content", []) if x.get("type") == "text").strip()

    if kind == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        contents = []
        for item in history:
            contents.append({
                "role": "user" if item["role"] == "user" else "model",
                "parts": [{"text": item["content"]}],
            })
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPTS[name]}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 700},
        }
        async with session.post(url, json=payload, timeout=90) as resp:
            data = await resp.json()
            if resp.status >= 400:
                msg = data.get("error", {}).get("message", f"HTTP {resp.status}")
                raise RuntimeError(msg)
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()

    raise RuntimeError("Неизвестный провайдер")

def split_text(text: str, limit: int = 3900):
    while text:
        if len(text) <= limit:
            yield text
            break
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        yield text[:cut]
        text = text[cut:].lstrip()

async def send_long(message, text: str):
    for part in split_text(text):
        await message.reply_text(part)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "NEURO FAMILY на связи 🤖\n\n"
        "Напиши сообщение, и подключённые нейросети ответят по очереди.\n"
        "/who — кто подключён\n"
        "/reset — очистить общую память чата\n"
        "/help — помощь\n\n"
        "В группе бот отвечает на команды и сообщения, где его упомянули."
    )

async def who(update: Update, context: ContextTypes.DEFAULT_TYPE):
    active = [name for name, _, key in PROVIDERS if key]
    missing = [name for name, _, key in PROVIDERS if not key]
    msg = "Подключены: " + (", ".join(active) if active else "пока никого")
    if missing:
        msg += "\nНет API-ключей: " + ", ".join(missing)
    await update.message.reply_text(msg)

async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Общая память этого чата очищена.")

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Команды:\n/start — запуск\n/who — список подключённых ИИ\n/reset — очистить память\n"
        "В личке просто пиши сообщение. В группе упомяни @имя_бота или ответь на сообщение бота.\n"
        "Каждый провайдер использует собственный API и может тарифицировать запросы отдельно."
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.effective_message
    chat = update.effective_chat
    if not msg or not msg.text:
        return

    # In groups, only react to a mention or a reply to the bot to avoid spamming.
    if chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        me = await context.bot.get_me()
        mentioned = f"@{me.username.lower()}" in msg.text.lower() if me.username else False
        replying_to_bot = bool(msg.reply_to_message and msg.reply_to_message.from_user and
                               msg.reply_to_message.from_user.id == me.id)
        if not (mentioned or replying_to_bot):
            return

    user_text = msg.text
    if context.bot.username:
        user_text = user_text.replace(f"@{context.bot.username}", "").strip()
    if not user_text:
        return

    chat_id = chat.id
    async with get_lock(chat_id):
        history = histories.setdefault(chat_id, [])
        history.append({"role": "user", "content": user_text})
        history = history[-MAX_HISTORY:]
        histories[chat_id] = history

        active = [(n, k, key) for n, k, key in PROVIDERS if key]
        if not active:
            await msg.reply_text(
                "Пока не подключён ни один ИИ. Добавь API-ключи в переменные окружения на хостинге."
            )
            return

        status = await msg.reply_text("Семейный совет собирается…")
        results = []
        async with aiohttp.ClientSession() as session:
            tasks = [
                call_provider(session, name, kind, key, history)
                for name, kind, key in active
            ]
            outputs = await asyncio.gather(*tasks, return_exceptions=True)

        for (name, _, _), output in zip(active, outputs):
            if isinstance(output, Exception):
                log.exception("Provider %s failed", name, exc_info=output)
                results.append(f"⚠️ {name}: не ответил ({str(output)[:250]})")
            else:
                results.append(f"🤖 {name}\n{output}")

        # Add a compact record of all answers so the next turn can refer to them.
        combined = "\n\n".join(results)
        history.append({"role": "assistant", "content": "Ответы нейросетей:\n" + combined[:12000]})
        histories[chat_id] = history[-MAX_HISTORY:]

        await status.delete()
        for result in results:
            await send_long(msg, result)

def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("who", who))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
