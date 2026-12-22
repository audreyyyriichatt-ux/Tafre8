#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flow | تفريغ المحاضرات — بوت تلجرام (نسختك الخاصة)
نفس فكرة @flowaubot:
  تبعت فويس نوت / ريكورد محاضرة -> تفريغ صوت لنص (Whisper)
  -> مذكرة منظمة + الأسئلة المهمة اللي الدكتور أكد عليها -> PDF عربي

التشغيل:
  1) انسخ .env.example إلى .env وحط التوكن والمفتاح
  2) pip install -r requirements.txt
  3) python bot.py

مهم: عمرك ما تحط التوكن أو المفتاح جوه الكود ده وتشاركه مع حد.
"""

import os
import re
import json
import logging
import asyncio
from pathlib import Path

import httpx
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ---------------------------------------------------------------- config
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
AI_PROVIDER = os.getenv("AI_PROVIDER", "groq").strip().lower()   # groq | openai
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
AI_MODEL = os.getenv("AI_MODEL", "").strip()                     # اختياري
WHISPER_MODE = os.getenv("WHISPER_MODE", "api").strip().lower()  # api | local
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small").strip()      # للوضع local
SUPPORT_USERNAME = os.getenv("SUPPORT_USERNAME", "").strip().lstrip("@")
BOT_NAME = os.getenv("BOT_NAME", "تفريغ محاضرات")

BASE_DIR = Path(__file__).resolve().parent
NOTES_FILE = BASE_DIR / "notes_store.json"
FONTS_DIR = BASE_DIR / "fonts"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("flow-bot")

if AI_PROVIDER == "groq":
    API_BASE = "https://api.groq.com/openai/v1"
    DEFAULT_CHAT_MODEL = "llama-3.3-70b-versatile"
    DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
else:
    API_BASE = "https://api.openai.com/v1"
    DEFAULT_CHAT_MODEL = "gpt-4o-mini"
    DEFAULT_WHISPER_MODEL = "whisper-1"

CUES = ["مهم", "ركز", "ركّز", "الامتحان", "بييجي", "بيجي", "هييجي", "أكد", "اكد", "أكّد",
        "لازم", "انتبه", "خد بالك", "خدوا بالكو", "سؤال", "متوقع", "احفظ", "احفظوا",
        "أهم حاجة", "اهم حاجة", "مش هتخرج", "مش هيخرج", "لا يخرج", "افتكروا", "افتكر",
        "اوعى", "احذر", "ده مهم", "دي مهمة", "نقطة مهمة"]


# ---------------------------------------------------------------- notes store
def load_store():
    try:
        return json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_note(user_id, entry):
    store = load_store()
    lst = store.setdefault(str(user_id), [])
    lst.insert(0, entry)
    store[str(user_id)] = lst[:30]          # آخر 30 مذكرة لكل طالب
    NOTES_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


def get_notes(user_id):
    return load_store().get(str(user_id), [])


# ---------------------------------------------------------------- emphasis
def extract_emphasis(transcript, limit=20):
    text = re.sub(r"\s+", " ", transcript or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!؟?؛])\s+|\n+", text) if s.strip()]
    hits = []
    for s in sentences:
        if any(c in s for c in CUES) and s not in hits:
            hits.append(s)
    return hits[:limit]


# ---------------------------------------------------------------- transcription
_local_model = None


def _get_local_model():
    global _local_model
    if _local_model is None:
        from faster_whisper import WhisperModel  # pip install faster-whisper
        _local_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _local_model


async def transcribe_api(audio_bytes: bytes, filename: str) -> str:
    """تفريغ عبر Groq/OpenAI Whisper API."""
    if not AI_API_KEY:
        raise RuntimeError("AI_API_KEY مش موجود في .env")
    url = f"{API_BASE}/audio/transcriptions"
    model = DEFAULT_WHISPER_MODEL
    files = {"file": (filename or "voice.ogg", audio_bytes, "application/octet-stream")}
    data = {"model": model, "language": "ar", "response_format": "json"}
    headers = {"Authorization": f"Bearer {AI_API_KEY}"}
    async with httpx.AsyncClient(timeout=600) as client:
        r = await client.post(url, files=files, data=data, headers=headers)
        r.raise_for_status()
        return (r.json().get("text") or "").strip()


async def transcribe_local(audio_bytes: bytes, filename: str) -> str:
    """تفريغ محلي بـ faster-whisper (من غير أي API، محتاج: pip install faster-whisper)."""
    tmp = BASE_DIR / ("_tmp_" + re.sub(r"[^A-Za-z0-9._-]", "_", filename or "voice.ogg"))
    tmp.write_bytes(audio_bytes)
    try:
        def _run(path):
            segments, _info = _get_local_model().transcribe(path, language="ar", vad_filter=True)
            return "".join(seg.text for seg in segments).strip()
        return await asyncio.to_thread(_run, str(tmp))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


async def transcribe(audio_bytes: bytes, filename: str) -> str:
    if WHISPER_MODE == "local":
        return await transcribe_local(audio_bytes, filename)
    return await transcribe_api(audio_bytes, filename)


# ---------------------------------------------------------------- AI organize
async def ai_organize(transcript: str, meta: dict) -> str:
    if not AI_API_KEY:
        raise RuntimeError("AI_API_KEY مش موجود في .env")
    instruction = (
        "أنت مساعد مذكرات جامعية متخصص في تحويل تفريغ المحاضرات الصوتية إلى مذكرات منظمة للمذاكرة.\n"
        "اكتب بالعربية الفصحى المبسطة مع الحفاظ على المصطلحات العلمية. استخدم ## و### ونقاط (-).\n"
        "انتبه لجمل تأكيد المحاضر (مهم، ركّزوا، بييجي في الامتحان، أكد الدكتور) وحوّل كل تأكيد إلى سؤال متوقع مع إجابته.\n"
        "لا تضف معلومات غير موجودة في التفريغ.\n\n"
        f"<LECTURE>\n{transcript[:24000]}\n</LECTURE>\n\n"
        f"<META>\nالعنوان: {meta.get('title','')}\nالمادة: {meta.get('subject','')}\nالدكتور: {meta.get('doctor','')}\n</META>\n\n"
        "TASK: اكتب الناتج هكذا فقط:\n"
        "## 📖 المذكرة المنظمة\n"
        "### (عناوين فرعية ونقاط مركزة)\n"
        "## 🎯 الأسئلة المهمة اللي الدكتور أكد عليها\n"
        "(أسئلة مرقمة + الإجابة النموذجية تحت كل سؤال في سطرين كحد أقصى)\n"
        "## ⚡ مراجعة سريعة قبل الامتحان\n"
        "(٥-٨ نقاط حفظ سريعة)\n"
    )
    payload = {
        "model": AI_MODEL or DEFAULT_CHAT_MODEL,
        "messages": [{"role": "user", "content": instruction}],
        "temperature": 0.3,
    }
    headers = {"Authorization": f"Bearer {AI_API_KEY}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=600) as client:
        r = await client.post(f"{API_BASE}/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def split_result(md: str):
    m = re.search(r"(^|\n)##\s.*(أسئلة|الأسئلة).*", md)
    if m:
        return md[:m.start()].strip(), md[m.start():].strip()
    return md.strip(), ""


def local_organize(transcript: str, meta: dict) -> str:
    paras = [p.strip() for p in re.split(r"\n+", transcript) if p.strip()]
    emph = extract_emphasis(transcript)
    md = f"## 📖 المذكرة المنظمة — {meta.get('title') or 'المحاضرة'}\n"
    if meta.get("subject"):
        md += f"المادة: {meta['subject']}\n"
    if meta.get("doctor"):
        md += f"الدكتور: {meta['doctor']}\n"
    md += "\n### أهم النقاط\n"
    for p in paras[:14]:
        md += "- " + (p[:260] + "…" if len(p) > 260 else p) + "\n"
    if emph:
        md += "\n## 🎯 الأسئلة المهمة اللي الدكتور أكد عليها\n"
        for i, s in enumerate(emph, 1):
            md += f"{i}. **ليه دي مهمة؟** {s}\n"
    md += "\n## ⚡ مراجعة سريعة قبل الامتحان\n- راجع جمل تأكيد الدكتور أولاً.\n- ذاكر كل «مهم / ركّز / بييجي في الامتحان» بتفاصيلها.\n"
    return md


# ---------------------------------------------------------------- PDF (Arabic)
def ensure_arabic_font() -> Path:
    """يدوّر على خط عربي، ولو مش موجود بيحاول ينزّل Cairo من Google Fonts."""
    FONTS_DIR.mkdir(exist_ok=True)
    candidates = list(FONTS_DIR.glob("*.ttf"))
    for c in candidates:
        if "cairo" in c.name.lower() or "noto" in c.name.lower() or "arab" in c.name.lower():
            return c
    system_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
    ]
    for p in system_paths:
        if Path(p).exists():
            return Path(p)
    # محاولة تنزيل خط Cairo الثابت من مستودع google/fonts
    urls = [
        "https://github.com/google/fonts/raw/main/ofl/cairo/static/Cairo-Regular.ttf",
        "https://github.com/google/fonts/raw/main/ofl/cairo/static/Cairo%5Bwght%5D.ttf",
    ]
    target = FONTS_DIR / "Cairo-Regular.ttf"
    for u in urls:
        try:
            with httpx.Client(timeout=30, follow_redirects=True) as client:
                r = client.get(u)
                r.raise_for_status()
                target.write_bytes(r.content)
                log.info("نزّلت خط عربي: %s", target)
                return target
        except Exception as e:
            log.warning("فشل تنزيل الخط من %s: %s", u, e)
    if candidates:
        return candidates[0]
    raise RuntimeError("ما لقيناش خط عربي. حط Cairo-Regular.ttf في مجلد fonts/ (شوف README).")


def _ar(text: str) -> str:
    """تشكيل عربي صحيح للـ PDF: reshaper + bidi."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text or ""))
    except Exception:
        return text or ""


def make_pdf(meta: dict, notes_md: str, questions_md: str, emphasis: list, transcript: str) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, PageBreak

    font_path = ensure_arabic_font()
    pdfmetrics.registerFont(TTFont("ArabicFont", str(font_path)))

    out = BASE_DIR / ("_" + re.sub(r"[^\w\u0600-\u06FF-]+", "_", meta.get("title") or "lecture")[:40] + ".pdf")
    doc = SimpleDocTemplate(str(out), pagesize=A4,
                            leftMargin=15 * mm, rightMargin=15 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=meta.get("title") or "مذكرة المحاضرة", author=BOT_NAME)

    def st(name, **kw):
        base = dict(fontName="ArabicFont", alignment=TA_RIGHT, leading=20, fontSize=12, textColor="#22313d")
        base.update(kw)
        return ParagraphStyle(name, **base)

    s_title = st("t", fontSize=22, leading=30, textColor="#0f5b6b")
    s_h2 = st("h2", fontSize=17, leading=26, textColor="#0f5b6b", spaceBefore=14, spaceAfter=6)
    s_h3 = st("h3", fontSize=14, leading=22, textColor="#155e75", spaceBefore=10, spaceAfter=4)
    s_body = st("b")
    s_bullet = st("bul", leftIndent=0, firstLineIndent=0, spaceAfter=3)
    s_meta = st("m", fontSize=10, textColor="#5b7a8c", leading=16)

    story = []
    def add_md(md_text):
        for raw in (md_text or "").splitlines():
            t = raw.strip()
            if not t:
                continue
            t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
            if t.startswith("### "):
                story.append(Paragraph(_ar(t[4:]), s_h3))
            elif t.startswith("## "):
                story.append(Paragraph(_ar(t[3:]), s_h2)); story.append(HRFlowable(width="100%", thickness=1.2, color="#14b8a6"))
            elif t.startswith("# "):
                story.append(Paragraph(_ar(t[2:]), s_h2))
            elif re.match(r"^[-•*]\s+", t):
                story.append(Paragraph(_ar("• " + re.sub(r"^[-•*]\s+", "", t)), s_bullet))
            else:
                story.append(Paragraph(_ar(t), s_body))

    story.append(Paragraph(_ar("🎧 " + (meta.get("title") or "مذكرة المحاضرة")), s_title))
    meta_line = BOT_NAME
    if meta.get("subject"): meta_line += " · المادة: " + meta["subject"]
    if meta.get("doctor"): meta_line += " · الدكتور: " + meta["doctor"]
    story.append(Paragraph(_ar(meta_line), s_meta))
    story.append(Spacer(1, 8))

    add_md(notes_md)
    if questions_md:
        add_md(questions_md)
    if emphasis:
        story.append(Paragraph(_ar("🎯 جمل تأكيد الدكتور (اتستخرجت من كلامه)"), s_h2))
        story.append(HRFlowable(width="100%", thickness=1.2, color="#14b8a6"))
        for i, s in enumerate(emphasis, 1):
            story.append(Paragraph(_ar(f"{i}. {s}"), s_bullet))

    story.append(PageBreak())
    story.append(Paragraph(_ar("📝 التفريغ الكامل للمحاضرة"), s_h2))
    for p in [x.strip() for x in re.split(r"\n+", transcript) if x.strip()]:
        story.append(Paragraph(_ar(p), s_body))
        story.append(Spacer(1, 4))

    doc.build(story)
    return out


# ---------------------------------------------------------------- telegram UI
def main_keyboard():
    rows = [
        [InlineKeyboardButton("🎧 ريكورد / محاضرة جديدة", callback_data="new")],
        [InlineKeyboardButton("📚 مذكراتي السابقة", callback_data="mynotes")],
    ]
    if SUPPORT_USERNAME:
        rows.append([InlineKeyboardButton("⬅️ الإبلاغ عن مشكلة / الدعم", url=f"https://t.me/{SUPPORT_USERNAME}")])
    return InlineKeyboardMarkup(rows)


WELCOME = (
    f"🎧 أهلاً بيك في <b>{BOT_NAME}</b> ✨\n\n"
    "ابعت <b>فويس نوت</b> أو <b>ملف صوتي</b> لريكورد المحاضرة، وهفرّغهولك نص "
    "وأرجّعلك <b>مذكرة PDF منظمة</b> + <b>الأسئلة المهمة اللي الدكتور أكد عليها</b> 🎯\n\n"
    "📩 ابعت الريكورد دلوقتي…"
)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME, reply_markup=main_keyboard(), parse_mode=ParseMode.HTML)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🎧 <b>إزاي تستخدم البوت؟</b>\n\n"
        "1️⃣ ابعت فويس نوت أو ملف صوتي (MP3/OGG/M4A/WAV) — الريكورد ممكن يكون من محاضرة كاملة\n"
        "2️⃣ استنى رسائل «جاري التفريغ… جاري التنظيم…»\n"
        "3️⃣ هيوصلك PDF منظم + ملخص الأسئلة المهمة في الشات\n\n"
        "الأوامر:\n"
        "/start — بداية\n/mynotes — مذكراتي السابقة\n/help — المساعدة\n\n"
        (f"الدعم: @{SUPPORT_USERNAME}" if SUPPORT_USERNAME else "ابعت ريكورد محاضرة وأنا هفرّغهولك 🎧"),
        parse_mode=ParseMode.HTML)


async def cmd_mynotes(update: Update, context: ContextTypes.DEFAULT_TYPE):
    notes = get_notes(update.effective_user.id)
    if not notes:
        await update.message.reply_text("📚 لسه مفيش مذكرات محفوظة. ابعت أول ريكورد 🎧")
        return
    kb = [[InlineKeyboardButton(f"📄 {n.get('title') or 'مذكرة'} — {n.get('date','')}", callback_data=f"open:{i}")]
          for i, n in enumerate(notes[:15])]
    await update.message.reply_text("📚 <b>مذكراتي السابقة</b> — دوس على أي مذكرة عشان أبعتها لهم تاني:", reply_markup=InlineKeyboardMarkup(kb), parse_mode=ParseMode.HTML)


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    data = q.data or ""
    if data == "new":
        await q.message.reply_text("🎧 تمام! ابعت فويس نوت أو ملف الريكورد بتاع المحاضرة دلوقتي 📩")
    elif data == "mynotes":
        await cmd_mynotes(update, context)
    elif data.startswith("open:"):
        try:
            idx = int(data.split(":", 1)[1])
            n = get_notes(q.from_user.id)[idx]
        except Exception:
            await q.message.reply_text("⚠️ المذكرة دي مش موجودة.")
            return
        meta = {"title": n.get("title"), "subject": n.get("subject"), "doctor": n.get("doctor")}
        try:
            pdf = await asyncio.to_thread(make_pdf, meta, n.get("notes_md", ""), n.get("questions_md", ""), n.get("emphasis", []), n.get("transcript", ""))
            with open(pdf, "rb") as f:
                await q.message.reply_document(document=f, filename=pdf.name, caption=f"📄 {meta.get('title') or ''}")
            pdf.unlink(missing_ok=True)
        except Exception as e:
            log.exception("pdf reopen failed")
            await q.message.reply_text(f"⚠️ حصلت مشكلة في إرسال الـPDF: {e}")
    else:
        await q.message.reply_text(WELCOME, reply_markup=main_keyboard(), parse_mode=ParseMode.HTML)


async def handle_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    file_obj = msg.voice or msg.audio or msg.document
    if file_obj is None:
        await msg.reply_text("🎧 ابعت فويس نوت أو ملف صوتي لريكورد المحاضرة، وهبدأ على طول ✨")
        return

    if msg.document is not None:
        mime = (getattr(msg.document, "mime_type", "") or "")
        name = (getattr(msg.document, "file_name", "") or "").lower()
        if not mime.startswith("audio") and not name.endswith((".mp3", ".ogg", ".opus", ".m4a", ".wav", ".webm")):
            await msg.reply_text("🎧 النوع ده مش صوت… ابعت فويس نوت أو ملف صوتي (MP3/M4A/OGG/WAV) لريكورد المحاضرة ✨")
            return

    size_mb = (getattr(file_obj, "file_size", 0) or 0) / 1048576
    if size_mb > 20:
        await msg.reply_text("⚠️ الملف أكبر من 20MB — دي حدود تيليجرام للبوتات في تنزيل الملفات. "
                             "قسم الريكورد لنصين أو ضغط الصوت، أو شغّل البوت بـ Bot API Local Server (شوف README).")
        return

    status = await msg.reply_text("⏳ <b>استلمت الريكورد… جاري التفريغ</b> 🎧", parse_mode=ParseMode.HTML)
    try:
        tg_file = await context.bot.get_file(file_obj.file_id)
        audio_bytes = bytes(await tg_file.download_as_bytearray())
        fname = getattr(file_obj, "file_name", None) or (getattr(file_obj, "mime_type", "voice.ogg") or "voice.ogg")
        if "." not in fname:
            fname += ".ogg"

        await status.edit_text("📝 <b>جاري تفريغ الصوت لنص…</b> (Whisper)", parse_mode=ParseMode.HTML)
        transcript = await transcribe(audio_bytes, fname)
        if not transcript.strip():
            raise RuntimeError("التفريغ طلع فاضي — الصوت مش واضح؟ جرّب ريكورد أوضح.")

        emphasis = extract_emphasis(transcript)
        await status.edit_text(f"🎯 لقينا <b>{len(emphasis)} جملة تأكيد</b> من الدكتور… "
                               "جاري تنظيم المذكرة ✨", parse_mode=ParseMode.HTML)

        meta = {"title": f"محاضرة {msg.message_date.strftime('%Y-%m-%d')}" if msg else "محاضرة",
                "subject": "", "doctor": ""}
        try:
            md = await ai_organize(transcript, meta)
            notes_md, questions_md = split_result(md)
            if len(notes_md) < 50:
                raise RuntimeError("AI output too short")
        except Exception as e:
            log.warning("AI organize failed, fallback local: %s", e)
            md = local_organize(transcript, meta)
            notes_md, questions_md = split_result(md)

        await status.edit_text("🎨 <b>جاري إنشاء PDF…</b>", parse_mode=ParseMode.HTML)
        pdf = await asyncio.to_thread(make_pdf, meta, notes_md, questions_md, emphasis, transcript)

        import datetime as _dt
        entry = {
            "title": meta["title"], "subject": meta["subject"], "doctor": meta["doctor"],
            "date": _dt.date.today().isoformat(),
            "transcript": transcript, "notes_md": notes_md,
            "questions_md": questions_md, "emphasis": emphasis,
        }
        save_note(update.effective_user.id, entry)

        with open(pdf, "rb") as f:
            await msg.reply_document(
                document=f, filename=pdf.name,
                caption="🎉 <b>مذكرتك جاهزة!</b> PDF منظم + أسئلة الدكتور المهمة 🎯\n"
                        "محفوظة في «مذكراتي» — /mynotes",
                parse_mode=ParseMode.HTML)
        pdf.unlink(missing_ok=True)

        summary = ("🎯 <b>الأسئلة المهمة اللي الدكتور أكد عليها:</b>\n\n" +
                   ("\n".join(f"{i+1}. {s}" for i, s in enumerate(emphasis[:8])) if emphasis else "ما لقيناش جمل تأكيد واضحة في الريكورد ده."))
        await msg.reply_text(summary[:3900], parse_mode=ParseMode.HTML)
        await status.edit_text("✅ خلصنا! ابعت ريكورد تاني وقت ما تحب 🎧", reply_markup=main_keyboard())

    except Exception as e:
        log.exception("processing failed")
        support_line = f" أو كلمنا: @{SUPPORT_USERNAME}" if SUPPORT_USERNAME else ""
        await status.edit_text(f"⚠️ حصلت مشكلة: {e}\nجرّب تاني، أو ابعت الريكورد من غير ضوضاء.{support_line}")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error("Update error: %s", context.error)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🎧 ابعت فويس نوت أو ملف صوتي لريكورد المحاضرة وهفرّغهولك ✨\nأو /help للمساعدة")


def main():
    if not BOT_TOKEN:
        raise SystemExit("حط BOT_TOKEN في .env الأول (من @BotFather) — شوف README.")
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("mynotes", cmd_mynotes))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, handle_audio))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    log.info("Bot %s شغال… (provider=%s whisper=%s)", BOT_NAME, AI_PROVIDER, WHISPER_MODE)
    app.run_polling()


if __name__ == "__main__":
    main()
