import sys
import signal
import json
import base64
import subprocess
import time
import re
import numpy as np
import os
import sqlite3
from datetime import datetime, timedelta, timezone
import urllib.request
import urllib.error
import pyautogui

from urllib.parse import urlparse, quote_plus
from io import BytesIO

import sounddevice as sd
import mlx_whisper
import mss

from PIL import Image
from scipy.io.wavfile import write

from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QLineEdit, QTextEdit
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QPixmap


# ==========================================
# CONFIGURATION — PHASE 6/7 BUILD
# ==========================================

MODEL = "gemma3:4b"

# AAIRA avatar is embedded so this remains a single-file application.
AAIRA_AVATAR_B64 = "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"
API_URL = "http://localhost:11434/api/chat"
WHISPER_MODEL = "mlx-community/whisper-base-mlx"

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.3

SYSTEM_PROMPT = """
You are AAIRA, a helpful desktop AI assistant.
Understand English and Hindi. Reply in the same language.
Be friendly, intelligent and clear. Explain technical topics simply.
PHASE 8 — ADVANCED SCREEN VISION:
When a screen image is attached, inspect it carefully. Identify visible applications,
windows, interface regions, readable text, buttons, menus, dialogs, icons and layout.
Answer questions about the screenshot using only what is actually visible. If text is
small, unclear, hidden or ambiguous, say so instead of guessing. Distinguish visible
facts from likely interpretations. Use supplied active-application/window context
when available, but do not treat it as proof of anything not visible in the image.
For visual tasks, explain safe steps and, when useful, estimate where an on-screen
control is located. Clearly label estimated coordinates as approximate. Never click
or perform an action merely because you identified an element visually.

Only claim to see screen content when an image is actually attached.
Computer actions only happen after a clear, explicit user command.
Never independently open, close, click, type, move the mouse, or modify files.
Never claim an action succeeded unless the computer-control system reports success.
Never execute arbitrary Terminal commands.
Never access passwords or payment information.
Never perform destructive or sensitive actions.
Conversation memory stores text-only chat locally in SQLite and expires after 30 days.
Do not claim to remember anything that is not in the supplied conversation context.
AAIRA can create Apple Notes notes and Apple Reminders reminders when explicitly asked,
search indexed local files without modifying them, and create Calendar events only when
the user supplies a date and time as YYYY-MM-DD at HH:MM. Its window stays above other
windows while open; this is not a separate login item or guaranteed system service.
Voice listening runs only while AAIRA is open and listening is enabled. Screen capture is
a user-triggered snapshot, not continuous monitoring.
"""

# Phase 6B: the model may return either one action or a sequence.
# Every returned action is validated locally before execution.
COMMAND_PROMPT = """
You are the command interpreter for AAIRA.
Understand English and Hindi.
Return ONLY one valid JSON object. No Markdown or explanation.

For one action, use this schema:
{
  "intent": "open_app",
  "target": "WhatsApp",
  "x": null,
  "y": null,
  "amount": null
}

For multiple actions, use this schema:
{
  "intent": "sequence",
  "actions": [
    {
      "intent": "open_app",
      "target": "Google Chrome",
      "x": null,
      "y": null,
      "amount": null
    },
    {
      "intent": "search",
      "target": "Python tutorials",
      "x": null,
      "y": null,
      "amount": null
    },
    {
      "intent": "open_app",
      "target": "WhatsApp",
      "x": null,
      "y": null,
      "amount": null
    }
  ]
}

Supported action intents:
open_app, close_app, search, website, scroll,
mouse_position, move_mouse, click, double_click, right_click

Rules:
- Only choose actions when the user clearly and directly instructs you to do them now.
- Questions, examples, quoted commands, hypothetical requests, and discussion
  about an action are chat, not commands.
- If uncertain, choose chat.
- Keep actions in the exact order requested.
- Do not invent, add, or infer extra actions.
- Maximum 6 actions in a sequence.
- Open and close only an application named by the user.
- Search only when the user explicitly asks to search.
- A website action must contain a website address or domain.
- Never invent mouse coordinates. Mouse actions need explicit coordinates.
- Scroll amount must be an integer between -10 and 10, and not zero.
- Do not interpret typing text, deleting files, sending messages, purchases,
  changing settings, Terminal commands, or other sensitive actions as supported.
- If a request contains any unsupported action, return chat.
- If only one action is requested, return the single-action schema.
"""


# ==========================================
# PHASE 6C: LOCAL 30-DAY CONVERSATION MEMORY
# ==========================================

class ConversationMemory:
    """Stores text-only conversation turns locally; expires them after 30 days."""

    def __init__(self):
        base = os.path.dirname(os.path.abspath(__file__))
        self.path = os.path.join(base, "jarvis_memory.sqlite3")
        self.lock = __import__("threading").RLock()
        self.enabled = True
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize(self):
        with self.lock, self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations(created_at)")
            db.commit()
        self.cleanup()

    def cleanup(self):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM conversations WHERE created_at < ?", (cutoff,))
            db.commit()

    def save_turn(self, user_text, assistant_text):
        if not self.enabled:
            return
        now = datetime.now(timezone.utc).isoformat()
        rows = [("user", str(user_text)), ("assistant", str(assistant_text))]
        with self.lock, self._connect() as db:
            db.executemany("INSERT INTO conversations(role, content, created_at) VALUES(?,?,?)", [(r, c, now) for r, c in rows])
            db.commit()
        self.cleanup()

    def recent(self, limit=12):
        self.cleanup()
        with self.lock, self._connect() as db:
            rows = db.execute("SELECT role, content FROM conversations ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        rows.reverse()
        return [{"role": role, "content": content} for role, content in rows]

    def clear(self):
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM conversations")
            db.commit()


# ==========================================
# AI WORKER
# ==========================================

class AIWorker(QThread):
    finished_response = Signal(str)
    failed = Signal(str)

    def __init__(self, messages):
        super().__init__()
        self.messages = messages

    def run(self):
        try:
            payload = {
                "model": MODEL,
                "messages": self.messages,
                "stream": False,
                "options": {"temperature": 0.7}
            }
            data = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                API_URL, data=data,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))

            answer = result.get("message", {}).get("content", "")
            if not answer.strip():
                self.failed.emit("Empty AI response.")
                return
            self.finished_response.emit(answer)

        except urllib.error.URLError as error:
            self.failed.emit(
                "Cannot connect to Ollama. Check whether Ollama is running.\n"
                + str(error)
            )
        except Exception as error:
            self.failed.emit(str(error))


# ==========================================
# NATURAL-LANGUAGE COMMAND WORKER
# ==========================================

class CommandUnderstandingWorker(QThread):
    understood = Signal(str)
    failed = Signal(str)

    def __init__(self, message):
        super().__init__()
        self.message = message

    def run(self):
        try:
            payload = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": COMMAND_PROMPT},
                    {"role": "user", "content": self.message}
                ],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0}
            }
            request = urllib.request.Request(
                API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(response.read().decode("utf-8"))

            answer = result.get("message", {}).get("content", "")
            if not answer.strip():
                self.failed.emit(
                    "The command interpreter returned an empty result."
                )
                return
            self.understood.emit(answer)

        except Exception as error:
            self.failed.emit(str(error))


# ==========================================
# COMPUTER CONTROL WORKER
# ==========================================

class LocalProductivity:
    """Local macOS productivity actions explicitly requested by the user."""
    @staticmethod
    def run_osascript(script, args=(), timeout=25):
        result = subprocess.run(["osascript", "-", *[str(x) for x in args]],
            input=script, text=True, capture_output=True, check=True, timeout=timeout)
        return (result.stdout or "").strip()

    @classmethod
    def create_note(cls, body):
        script = """on run argv
set noteBody to item 1 of argv
tell application \"Notes\"
activate
make new note at folder \"Notes\" with properties {body:noteBody}
end tell
return \"Created a note in Apple Notes.\"
end run"""
        return cls.run_osascript(script, [body])

    @classmethod
    def create_reminder(cls, title):
        script = """on run argv
set reminderTitle to item 1 of argv
tell application \"Reminders\"
activate
tell list 1
make new reminder with properties {name:reminderTitle}
end tell
end tell
return \"Created reminder: \" & reminderTitle
end run"""
        return cls.run_osascript(script, [title])

    @classmethod
    def create_event(cls, title, start_text, end_text):
        script = """on run argv
set eventTitle to item 1 of argv
set startDate to date (item 2 of argv)
set endDate to date (item 3 of argv)
tell application \"Calendar\"
activate
tell calendar 1
make new event with properties {summary:eventTitle, start date:startDate, end date:endDate}
end tell
end tell
return \"Created calendar event: \" & eventTitle
end run"""
        return cls.run_osascript(script, [title, start_text, end_text])

    @staticmethod
    def find_files(query):
        query = query.replace('"', ' ').strip()[:160]
        if not query:
            raise ValueError("Tell me the file name or search phrase.")
        result = subprocess.run(["mdfind", "-name", query], capture_output=True, text=True,
                                timeout=20, check=True)
        paths = [line for line in result.stdout.splitlines() if line.strip()]
        if not paths:
            return "I couldn't find matching files in Spotlight's indexed locations."
        return "Files I found (no files were opened or changed):\n" + "\n".join(paths[:12])


class ComputerActionWorker(QThread):
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, action_type, target):
        super().__init__()
        self.action_type = action_type
        self.target = target

    def run(self):
        try:
            if self.action_type == "whatsapp_send_lookup":
                recipient = str(self.target["recipient"]).strip()
                body = str(self.target["message"]).strip()
                if not recipient or not body:
                    raise ValueError("A contact name and message are required.")

                subprocess.run(
                    ["open", "-a", "WhatsApp"], check=True, timeout=25,
                    capture_output=True, text=True
                )
                time.sleep(2.0)

                # Search WhatsApp, open the first result in its Chats section,
                # and verify that keyboard focus is in a message text field
                # before typing. If the UI differs, abort instead of typing
                # into the search box or another control.
                apple_script = r'''on run argv
    set wanted to item 1 of argv
    set messageText to item 2 of argv

    tell application "WhatsApp" to activate
    delay 1

    tell application "System Events"
        tell process "WhatsApp"
            set frontmost to true
            if not (exists window 1) then error "WhatsApp window is unavailable."

            -- Open in-app search and enter the requested contact/chat name.
            keystroke "f" using {command down}
            delay 0.7
            keystroke "a" using {command down}
            keystroke wanted
            delay 2.0

            -- WhatsApp displays Chats before Contacts and Common Groups.
            -- Select the top Chats result and open it.
            key code 125
            delay 0.4
            key code 36
            delay 1.8

            -- Confirm the focused control is a text-entry field before typing.
            set focusedElement to value of attribute "AXFocusedUIElement" of process "WhatsApp"
            if focusedElement is missing value then
                error "WhatsApp chat opened, but no focused message field was detected. Nothing was sent."
            end if
            set focusedRole to value of attribute "AXRole" of focusedElement
            if focusedRole is not "AXTextField" and focusedRole is not "AXTextArea" and focusedRole is not "AXComboBox" then
                error "WhatsApp did not focus the message composer. Nothing was sent."
            end if

            keystroke messageText
            delay 0.3
            key code 36
        end tell
    end tell
end run'''
                try:
                    subprocess.run(
                        ["osascript", "-", recipient, body],
                        input=apple_script, check=True, timeout=30,
                        capture_output=True, text=True
                    )
                except subprocess.TimeoutExpired as error:
                    raise TimeoutError(
                        "WhatsApp automation timed out. AAIRA cannot confirm whether "
                        "the message was sent; check the chat before retrying."
                    ) from error
                except subprocess.CalledProcessError as error:
                    details = (error.stderr or error.stdout or str(error)).strip()
                    raise RuntimeError(
                        "WhatsApp could not verify the chat/message field, so it stopped "
                        "without intentionally sending. Details: " + details
                    ) from error

                self.completed.emit(
                    "WhatsApp submitted the message to the selected Chats result for '"
                    + recipient + "'. Check WhatsApp to confirm delivery."
                )
                return

            if self.action_type == "whatsapp_send":
                phone = re.sub(r"\D", "", str(self.target["phone"]))
                body = str(self.target["message"]).strip()
                if not (8 <= len(phone) <= 15) or not body:
                    raise ValueError("Invalid WhatsApp recipient or message.")

                # Launch WhatsApp, then open the chat URL separately.
                subprocess.run(
                    ["open", "-a", "WhatsApp"],
                    check=True, timeout=25, capture_output=True, text=True
                )
                time.sleep(1.5)

                chat_url = (
                    "whatsapp://send?phone=" + phone
                    + "&text=" + quote_plus(body)
                )
                subprocess.run(
                    ["open", chat_url],
                    check=True, timeout=25, capture_output=True, text=True
                )
                time.sleep(4.0)

                # Submit the prefilled message in the active WhatsApp chat.
                # macOS Accessibility permission is required for AAIRA's host app.
                apple_script = "\n".join([
                    'tell application "WhatsApp" to activate',
                    'delay 1.5',
                    'tell application "System Events"',
                    'tell process "WhatsApp"',
                    'set frontmost to true',
                    'if not (exists window 1) then error "WhatsApp window is unavailable."',
                    'keystroke return',
                    'end tell',
                    'end tell'
                ])
                subprocess.run(
                    ["osascript", "-"], input=apple_script,
                    check=True, timeout=20, capture_output=True, text=True
                )
                self.completed.emit(
                    "WhatsApp send action was submitted for +" + phone
                    + ". Check the conversation to confirm delivery."
                )
                return

            if self.action_type == "whatsapp_call_lookup":
                recipient = str(self.target["recipient"]).strip()
                kind = str(self.target["kind"]).lower()
                if not recipient or kind not in ("voice", "video"):
                    raise ValueError("A valid WhatsApp contact and call type are required.")
                subprocess.run(["open", "-a", "WhatsApp"], check=True, timeout=25, capture_output=True, text=True)
                time.sleep(2.0)
                call_label = "video call" if kind == "video" else "voice call"
                apple_script = r'''on run argv
    set wanted to item 1 of argv
    set callKind to item 2 of argv
    tell application "WhatsApp" to activate
    delay 1
    tell application "System Events"
        tell process "WhatsApp"
            set frontmost to true
            if not (exists window 1) then error "WhatsApp window is unavailable."
            keystroke "f" using {command down}
            delay 0.3
            keystroke "a" using {command down}
            keystroke wanted
            delay 1.5
            set matches to {}
            ignoring case
                repeat with elementRef in (entire contents of window 1)
                    set candidate to ""
                    try
                        set candidate to name of elementRef as text
                    end try
                    if candidate is "" then
                        try
                            set candidate to description of elementRef as text
                        end try
                    end if
                    if candidate is "" then
                        try
                            set candidate to value of elementRef as text
                        end try
                    end if
                    if candidate is wanted then set end of matches to elementRef
                end repeat
            end ignoring
            if (count of matches) is not 1 then error "Could not verify one unique exact WhatsApp contact. No call was started."
            click item 1 of matches
            delay 1.5
            set callButtons to {}
            ignoring case
                repeat with elementRef in (entire contents of window 1)
                    set candidate to ""
                    try
                        set candidate to description of elementRef as text
                    end try
                    if candidate is "" then
                        try
                            set candidate to name of elementRef as text
                        end try
                    end if
                    if candidate contains callKind then set end of callButtons to elementRef
                end repeat
            end ignoring
            if (count of callButtons) is not 1 then error "Could not identify one unique call control. No call was started."
            click item 1 of callButtons
        end tell
    end tell
end run'''
                subprocess.run(["osascript", "-", recipient, call_label], input=apple_script, check=True, timeout=40, capture_output=True, text=True)
                self.completed.emit("Started a WhatsApp " + kind + " call with the uniquely matched contact '" + recipient + "'.")
                return

            if self.action_type == "whatsapp_call":
                phone = self.target["phone"]
                kind = self.target["kind"]
                if not (8 <= len(phone) <= 15):
                    raise ValueError("Invalid WhatsApp phone number.")
                subprocess.run(["open", "-a", "WhatsApp"], check=True, timeout=20, capture_output=True, text=True)
                time.sleep(1.0)
                subprocess.run(["open", "https://wa.me/" + phone], check=True, timeout=25, capture_output=True, text=True)
                time.sleep(5.0)
                label = "Video call" if kind == "video" else "Voice call"
                apple_script = "\n".join([
                    "on run argv", "set wanted to item 1 of argv",
                    "tell application \"WhatsApp\" to activate", "delay 1",
                    "tell application \"System Events\"", "tell process \"WhatsApp\"",
                    "set frontmost to true", "if not (exists window 1) then error \"WhatsApp chat window unavailable.\"",
                    "set foundButton to false",
                    "repeat with elementRef in (entire contents of window 1)",
                    "try", "set elementDescription to description of elementRef as text",
                    "if elementDescription contains wanted then click elementRef", "set foundButton to true", "exit repeat", "end if", "end try",
                    "try", "set elementName to name of elementRef as text",
                    "if elementName contains wanted then click elementRef", "set foundButton to true", "exit repeat", "end if", "end try", "end repeat",
                    "if not foundButton then error \"Could not find call control; check Accessibility permission.\"",
                    "end tell", "end tell", "end run"
                ])
                subprocess.run(["osascript", "-", label], input=apple_script, check=True, timeout=30, capture_output=True, text=True)
                self.completed.emit("WhatsApp " + kind + " call control activated for +" + phone + ".")
                return

            if self.action_type == "note_text":
                self.completed.emit(LocalProductivity.create_note(str(self.target).strip()) or "Created a note in Apple Notes.")
                return
            if self.action_type == "reminder":
                self.completed.emit(LocalProductivity.create_reminder(str(self.target).strip()) or "Created a reminder in Apple Reminders.")
                return
            if self.action_type == "calendar_event":
                d = self.target
                self.completed.emit(LocalProductivity.create_event(d["title"], d["start"], d["end"]) or "Created a Calendar event.")
                return
            if self.action_type == "find_file":
                self.completed.emit(LocalProductivity.find_files(str(self.target)))
                return

            if self.action_type == "mouse_position":
                position = pyautogui.position()
                self.completed.emit(
                    f"Mouse position: X={position.x}, Y={position.y}"
                )
                return

            if self.action_type == "move_mouse":
                x, y = self.target["x"], self.target["y"]
                width, height = pyautogui.size()
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError("Coordinates are outside the screen.")
                pyautogui.moveTo(x, y, duration=0.5)
                self.completed.emit(f"Mouse moved to X={x}, Y={y}.")
                return

            if self.action_type in ("click", "double_click", "right_click"):
                x, y = self.target["x"], self.target["y"]
                width, height = pyautogui.size()
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError("Invalid screen coordinates.")

                if self.action_type == "click":
                    pyautogui.click(x, y)
                    message = f"Clicked at X={x}, Y={y}."
                elif self.action_type == "double_click":
                    pyautogui.doubleClick(x, y)
                    message = f"Double-clicked at X={x}, Y={y}."
                else:
                    pyautogui.rightClick(x, y)
                    message = f"Right-clicked at X={x}, Y={y}."

                self.completed.emit(message)
                return

            if self.action_type == "scroll":
                amount = int(self.target)
                if abs(amount) > 10:
                    raise ValueError("Scroll amount is too large.")
                pyautogui.scroll(amount)
                self.completed.emit("Scrolling completed.")
                return

            if self.action_type == "type_text":
                text = self.target
                subprocess.run(
                    ["pbcopy"], input=text.encode("utf-8"),
                    check=True, timeout=10
                )
                pyautogui.hotkey("command", "v")
                self.completed.emit("Text entered successfully.")
                return

            if self.action_type == "app":
                subprocess.run(
                    ["open", "-a", self.target],
                    check=True, timeout=20,
                    capture_output=True, text=True
                )
                self.completed.emit(f"Opened {self.target}.")
                return

            if self.action_type == "close_app":
                app_name = self.target
                if app_name.lower() in ("project jarvis", "jarvis"):
                    raise ValueError(
                        "I won't close AAIRA using this command."
                    )

                apple_script = """
on run argv
    set appName to item 1 of argv
    tell application appName to quit
end run
"""
                subprocess.run(
                    ["osascript", "-", app_name],
                    input=apple_script, check=True, timeout=20,
                    capture_output=True, text=True
                )
                self.completed.emit(f"Closed {app_name}.")
                return

            if self.action_type == "search":
                # Search in the browser explicitly named by the user.
                # Plain searches retain Chrome as the default browser.
                if isinstance(self.target, dict):
                    query = str(self.target.get("query", "")).strip()
                    browser = str(self.target.get("browser", "Google Chrome")).strip()
                else:
                    query = str(self.target).strip()
                    browser = "Google Chrome"

                allowed_browsers = {"Safari", "Google Chrome"}
                if browser not in allowed_browsers:
                    raise ValueError("AAIRA only supports Safari or Google Chrome for this search command.")
                if not query:
                    raise ValueError("Tell me what to search for.")

                search_url = "https://www.google.com/search?q=" + quote_plus(query)
                subprocess.run(
                    ["open", "-a", browser, search_url],
                    check=True, timeout=20, capture_output=True, text=True
                )
                self.completed.emit(
                    "Searching for " + query + " in " + browser + "."
                )
                return

            if self.action_type == "website":
                parsed = urlparse(self.target)
                if (
                    parsed.scheme not in ("http", "https")
                    or not parsed.netloc
                    or parsed.username
                    or parsed.password
                ):
                    raise ValueError("Invalid website address.")
                subprocess.run(
                    ["open", self.target], check=True, timeout=20
                )
                self.completed.emit("Opening " + self.target)
                return

            if self.action_type == "note_text":
                app_name = "Notes"
                body_text = self.target
                apple_script = """on run argv
    set targetApp to item 1 of argv
    set bodyText to item 2 of argv
    tell application targetApp to activate
    delay 0.8
    tell application "System Events"
        keystroke "n" using {command down}
        delay 0.5
        keystroke bodyText
    end tell
end run
"""
                subprocess.run(
                    ["osascript", "-", app_name, body_text],
                    input=apple_script, check=True, timeout=45,
                    capture_output=True, text=True
                )
                self.completed.emit("Note created successfully.")
                return

            raise ValueError("Unsupported computer action.")

        except pyautogui.FailSafeException:
            self.failed.emit(
                "Mouse failsafe activated. Computer action stopped."
            )
        except subprocess.CalledProcessError as error:
            details = (error.stderr or error.stdout or str(error)).strip()
            self.failed.emit("Computer action failed: " + details)
        except Exception as error:
            self.failed.emit(str(error))


# ==========================================
# MICROPHONE AND WHISPER
# ==========================================

class ListenWorker(QThread):
    transcribed = Signal(str)
    status_update = Signal(str)
    failed = Signal(str)

    def run(self):
        try:
            sample_rate = 16000
            duration = 6
            self.status_update.emit("LISTENING: Speak now...")

            recording = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16"
            )
            sd.wait()
            write("jarvis_voice.wav", sample_rate, recording)

            self.status_update.emit("UNDERSTANDING YOUR VOICE...")
            result = mlx_whisper.transcribe(
                "jarvis_voice.wav",
                path_or_hf_repo=WHISPER_MODEL,
                language=None
            )
            text = result.get("text", "").strip()

            if not text:
                self.failed.emit("I could not recognise your speech.")
                return
            self.transcribed.emit(text)

        except Exception as error:
            self.failed.emit("Microphone or Whisper error: " + str(error))


class BargeInWorker(QThread):
    """Watch for an explicit English STOP command while AAIRA is speaking.

    Important: this worker never pauses TTS merely because it hears sound.
    It only sends a command to the UI after Whisper recognises a short,
    allow-listed stop phrase with a reasonable decoder confidence.
    """
    speech_started = Signal()
    transcribed = Signal(str)
    failed = Signal(str)

    STOP_PHRASES = {
        "stop",
        "aaira stop",
        "aira stop",
        "aa ira stop",
        "hey aaira stop",
        "hey aira stop",
        "aaira please stop",
        "aira please stop",
        "aa ira please stop",
        "please stop",
        "stop aaira",
        "stop aira",
    }

    def __init__(self):
        super().__init__()
        self.stop_requested = False

    def stop(self):
        self.stop_requested = True

    @staticmethod
    def normalise_command(value):
        value = re.sub(r"[^a-z0-9 ]", " ", (value or "").lower())
        value = re.sub(r"\s+", " ", value).strip()
        # Whisper may split the assistant's name differently.
        value = re.sub(r"\baa\s+ira\b", "aaira", value)
        return value

    @classmethod
    def is_stop_command(cls, value):
        command = cls.normalise_command(value)
        words = command.split()
        if not words or words[-1] != "stop":
            return False
        # Accept a bare STOP, or STOP preceded only by a short wake phrase.
        prefix = " ".join(words[:-1])
        return prefix in {
            "", "aaira", "aira", "hey aaira", "hey aira",
            "please", "aaira please", "aira please", "hey aaira please"
        }

    def run(self):
        sample_rate = 16000
        block_size = 1024
        max_blocks = int(2.8 * sample_rate / block_size)
        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_size
            ) as stream:
                # Calibrate briefly against room noise. AAIRA may already be
                # speaking, so calibration is only a baseline, not a classifier.
                noise_levels = []
                for _ in range(10):
                    if self.stop_requested:
                        return
                    data, _ = stream.read(block_size)
                    level = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                    noise_levels.append(level)

                noise_floor = float(np.median(noise_levels)) if noise_levels else 100.0
                # Lower adaptive threshold: the previous 900 RMS floor was
                # too insensitive for some built-in Mac microphones.
                threshold = max(300.0, noise_floor * 1.9)

                while not self.stop_requested:
                    # Detect a sustained sound segment, but do NOT pause AAIRA.
                    onset = []
                    loud_blocks = 0
                    while not self.stop_requested and loud_blocks < 4:
                        data, _ = stream.read(block_size)
                        level = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                        if level >= threshold:
                            loud_blocks += 1
                            onset.append(data.copy())
                        else:
                            loud_blocks = 0
                            onset = []
                    if self.stop_requested:
                        return

                    chunks = list(onset)
                    silence_blocks = 0
                    captured_blocks = len(chunks)
                    minimum_blocks = int(0.55 * sample_rate / block_size)

                    while not self.stop_requested and captured_blocks < max_blocks:
                        data, _ = stream.read(block_size)
                        chunks.append(data.copy())
                        captured_blocks += 1
                        level = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                        if level < threshold * 0.55:
                            silence_blocks += 1
                        else:
                            silence_blocks = 0
                        if captured_blocks >= minimum_blocks and silence_blocks >= 7:
                            break

                    if self.stop_requested:
                        return

                    audio = np.concatenate(chunks, axis=0)
                    if len(audio) < int(0.45 * sample_rate):
                        continue

                    clip_path = "aaira_stop_listen.wav"
                    write(clip_path, sample_rate, audio)
                    result = mlx_whisper.transcribe(
                        clip_path,
                        path_or_hf_repo=WHISPER_MODEL,
                        language="en",
                        task="transcribe",
                        temperature=0.0,
                        condition_on_previous_text=False
                    )

                    recognised = self.normalise_command(result.get("text", ""))
                    segments = result.get("segments", []) or []
                    # Reject weak/no-speech hallucinations. Some MLX-Whisper
                    # builds omit these fields, so phrase matching remains the
                    # mandatory gate when confidence metadata is unavailable.
                    avg_logprobs = [
                        float(seg.get("avg_logprob", -0.3))
                        for seg in segments if isinstance(seg, dict)
                    ]
                    no_speech = [
                        float(seg.get("no_speech_prob", 0.0))
                        for seg in segments if isinstance(seg, dict)
                    ]
                    confidence_ok = (
                        (not avg_logprobs or max(avg_logprobs) >= -0.85)
                        and (not no_speech or min(no_speech) <= 0.65)
                    )

                    if not self.stop_requested and self.is_stop_command(recognised) and confidence_ok:
                        self.transcribed.emit(recognised)
                        return

        except Exception as error:
            if not self.stop_requested:
                self.failed.emit("Voice interruption error: " + str(error))


class BackgroundVoiceWorker(QThread):
    """Background microphone listener with adaptive voice detection and diagnostics."""
    recognised = Signal(str)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.stop_requested = False
        self.enabled = True
        self._lock = __import__("threading").RLock()

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)

    def stop(self):
        with self._lock:
            self.stop_requested = True

    def is_enabled(self):
        with self._lock:
            return self.enabled

    def run(self):
        sample_rate = 16000
        block_size = 1024
        try:
            # Use the current macOS default input device and report its name.
            default_input = sd.default.device[0]
            device = default_input if isinstance(default_input, int) and default_input >= 0 else None
            device_name = "System default microphone"
            try:
                info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
                device_name = info.get("name", device_name)
            except Exception:
                pass

            with sd.InputStream(
                device=device, samplerate=sample_rate, channels=1,
                dtype="int16", blocksize=block_size
            ) as stream:
                noise_samples = []
                for _ in range(16):
                    if self.stop_requested:
                        return
                    data, _ = stream.read(block_size)
                    level = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                    noise_samples.append(level)
                noise_floor = float(np.median(noise_samples)) if noise_samples else 50.0
                # Lower floor than the previous 180 RMS gate, with a cap so a
                # noisy room cannot make normal speech impossible to detect.
                threshold = min(500.0, max(75.0, noise_floor * 1.55))

                from collections import deque
                pre_roll = deque(maxlen=8)
                while not self.stop_requested:
                    if not self.is_enabled():
                        time.sleep(0.08)
                        continue
                    data, _ = stream.read(block_size)
                    level = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                    pre_roll.append(data.copy())
                    if level < threshold:
                        continue

                    # Keep a short pre-roll so the first word is not clipped.
                    chunks = list(pre_roll)
                    silence_blocks = 0
                    total_blocks = len(chunks)
                    peak_level = level
                    max_blocks = int(8.0 * sample_rate / block_size)
                    while not self.stop_requested and total_blocks < max_blocks:
                        block, _ = stream.read(block_size)
                        chunks.append(block.copy())
                        total_blocks += 1
                        block_level = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
                        peak_level = max(peak_level, block_level)
                        if block_level < max( max(45.0, threshold * 0.48), noise_floor * 1.25 ):
                            silence_blocks += 1
                        else:
                            silence_blocks = 0
                        if total_blocks >= 12 and silence_blocks >= 12:
                            break
                    pre_roll.clear()
                    if self.stop_requested:
                        return
                    if not self.is_enabled():
                        continue

                    audio = np.concatenate(chunks, axis=0)
                    if len(audio) < int(0.35 * sample_rate):
                        continue
                    import tempfile
                    import os as _os
                    fd, clip_path = tempfile.mkstemp(prefix="aaira_voice_", suffix=".wav")
                    _os.close(fd)
                    try:
                        write(clip_path, sample_rate, audio)
                        result = mlx_whisper.transcribe(
                            clip_path, path_or_hf_repo=WHISPER_MODEL, language=None,
                            task="transcribe", temperature=0.0,
                            condition_on_previous_text=False
                        )
                        phrase = (result.get("text") or "").strip()
                    finally:
                        try:
                            _os.remove(clip_path)
                        except OSError:
                            pass
                    if phrase and self.is_enabled() and not self.stop_requested:
                        self.recognised.emit(phrase)
        except Exception as error:
            if not self.stop_requested:
                self.failed.emit("Background microphone listener error: " + str(error))


# ==========================================
# SCREEN CAPTURE
# ==========================================

class ScreenCaptureWorker(QThread):
    captured = Signal(str, str)
    failed = Signal(str)

    @staticmethod
    def active_window_context():
        """Read frontmost app/window title only; never interacts with it."""
        script = '''on run
    tell application "System Events"
        set frontApp to name of first application process whose frontmost is true
        set frontWindow to ""
        try
            tell process frontApp
                if (count of windows) > 0 then set frontWindow to name of front window
            end tell
        end try
        return frontApp & linefeed & frontWindow
    end tell
end run
'''
        try:
            result = subprocess.run(
                ["osascript", "-"], input=script, text=True,
                capture_output=True, timeout=4, check=True
            )
            parts = result.stdout.strip().splitlines()
            app = parts[0].strip() if parts else "Unknown"
            window = parts[1].strip() if len(parts) > 1 else ""
            return "Active application: " + (app or "Unknown") + ("\nActive window: " + window if window else "")
        except Exception:
            return "Active application/window context unavailable (macOS permission or query issue)."

    def run(self):
        try:
            context = self.active_window_context()
            with mss.mss() as screen:
                monitor = screen.monitors[1]
                shot = screen.grab(monitor)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                original_size = image.size
                image.thumbnail((2200, 2200))

                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=88, optimize=True)
                encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
                context += "\nCaptured display resolution: %s x %s." % original_size
                self.captured.emit(encoded, context)

        except Exception as error:
            self.failed.emit(
                "Screen capture failed. Check Screen Recording permission.\n" + str(error)
            )


# ==========================================
# TEXT TO SPEECH
# ==========================================

class VoiceWorker(QThread):
    finished_speaking = Signal()
    failed = Signal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.process = None
        self._stop_requested = False

    def pause(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.kill(self.process.pid, signal.SIGSTOP)
            except Exception:
                pass

    def resume(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.kill(self.process.pid, signal.SIGCONT)
            except Exception:
                pass

    def stop(self):
        self._stop_requested = True
        if self.process is not None and self.process.poll() is None:
            try:
                # A paused macOS say process must be continued before it can
                # exit cleanly after receiving terminate().
                os.kill(self.process.pid, signal.SIGCONT)
            except Exception:
                pass
            try:
                self.process.terminate()
                try:
                    self.process.wait(timeout=0.6)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            except Exception:
                pass

    def run(self):
        try:
            self.process = subprocess.Popen(["say", "-v", "Samantha", "-r", "185", self.text])
            return_code = self.process.wait(timeout=180)
            if self._stop_requested:
                self.finished_speaking.emit()
            elif return_code == 0:
                self.finished_speaking.emit()
            else:
                self.failed.emit("macOS speech process exited with code " + str(return_code))
        except subprocess.TimeoutExpired:
            self.stop()
            self.failed.emit("Speech timed out and was stopped.")
        except Exception as error:
            self.failed.emit(str(error))


# ==========================================
# ROBOT ANIMATION
# ==========================================

class Robot(QWidget):
    """Displays the user's chosen AAIRA anime avatar with a subtle cyan glow."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(210, 250)
        self.animation = 0
        self.avatar = QPixmap()
        self.avatar.loadFromData(base64.b64decode(AAIRA_AVATAR_B64))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(80)

    def animate(self):
        self.animation += 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Soft cyan aura, matching AAIRA's chosen colour theme.
        pulse = 28 + int(10 * (0.5 + 0.5 * __import__("math").sin(self.animation / 12)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 220, 255, pulse))
        painter.drawEllipse(18, 12, 174, 224)

        if not self.avatar.isNull():
            fitted = self.avatar.scaled(
                190, 238,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            x = (self.width() - fitted.width()) // 2
            y = (self.height() - fitted.height()) // 2
            painter.drawPixmap(x, y, fitted)
        else:
            painter.setPen(QPen(QColor("#00DFFF"), 2))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "AAIRA avatar unavailable")


# ==========================================
# MAIN AAIRA APPLICATION
# ==========================================

class Aaira(QWidget):

    ALLOWED_APPS = {
        "safari": "Safari",
        "chrome": "Google Chrome",
        "google": "Google Chrome",
        "google chrome": "Google Chrome",
        "whatsapp": "WhatsApp",
        "whats app": "WhatsApp",
        "notes": "Notes",
        "calculator": "Calculator",
        "calendar": "Calendar",
        "finder": "Finder",
        "vs code": "Visual Studio Code",
        "visual studio code": "Visual Studio Code",
        "textedit": "TextEdit",
        "text edit": "TextEdit",
        "music": "Music",
        "photos": "Photos",
        "settings": "System Settings",
        "system settings": "System Settings",
        "terminal": "Terminal"
    }

    def __init__(self):
        super().__init__()

        self.setWindowTitle("AAIRA")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.old_position = None
        self.history = []
        self.memory = ConversationMemory()
        self.last_opened_app = None

        self.ai_worker = None
        self.command_worker = None
        self.listen_worker = None
        self.background_voice_worker = None
        self.background_listening_requested = True
        self.voice_request_pending = False
        self.current_request_from_voice = False
        self.voice_request_cancelled = False
        self.voice_worker = None
        self.barge_in_worker = None
        self.screen_worker = None
        self.computer_worker = None

        self.ai_active = False
        self.listen_active = False
        self.speaking = False
        self.barge_in_capturing = False
        self.speech_cancelled = False
        self.capture_active = False
        self.cancel_capture = False
        self.pending_screen_image = None
        self.pending_screen_context = None
        self.pending_voice_screen_question = None

        # Phase 6B sequence state
        self.sequence_actions = []
        self.sequence_index = 0
        self.sequence_active = False
        self.sequence_result = None

        self.setStyleSheet("""
            QWidget { color: white; font-family: Arial; }
            QLabel { color: #00DFFF; }
            QPushButton {
                background: #07364A;
                border: 1px solid #00DFFF;
                border-radius: 8px;
                padding: 8px;
            }
            QPushButton:hover { background: #09536B; }
            QPushButton:disabled { color: #777777; }
            QLineEdit {
                background: #102D42;
                border: 1px solid #00DFFF;
                border-radius: 8px;
                padding: 8px;
            }
            QTextEdit {
                background: #071925;
                border: 1px solid #126078;
                border-radius: 8px;
                padding: 8px;
            }
        """)

        main = QVBoxLayout(self)
        header = QHBoxLayout()
        title = QLabel("AAIRA")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")

        close_button = QPushButton("X")
        close_button.setFixedWidth(35)
        close_button.clicked.connect(self.close)

        header.addWidget(title)
        header.addStretch()
        header.addWidget(close_button)

        self.robot = Robot()
        robot_layout = QHBoxLayout()
        robot_layout.addStretch()
        robot_layout.addWidget(self.robot)
        robot_layout.addStretch()

        self.status = QLabel("AAIRA: READY")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setFixedHeight(150)
        self.chat.append(
            "AAIRA: Ready. I will listen while you use other apps. "
            "Use Stop Listening to pause voice control and Start Listening to resume."
        )

        self.input = QLineEdit()
        self.input.setPlaceholderText(
            "Try: open WhatsApp | close it | "
            "ask about the visible screen after See Screen | "
            "move mouse to 500,300 | type: Hello"
        )
        self.input.returnPressed.connect(self.send_message)

        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)

        self.listen_button = QPushButton("Stop Listening 🎤")
        self.listen_button.setToolTip("Click to pause or resume background voice control")
        self.listen_button.clicked.connect(self.toggle_background_listening)

        self.stop_speech_button = QPushButton("Stop Speaking")
        self.stop_speech_button.clicked.connect(self.stop_speaking)

        self.memory_button = QPushButton("Memory: ON")
        self.memory_button.clicked.connect(self.toggle_memory)
        self.clear_memory_button = QPushButton("Clear Memory")
        self.clear_memory_button.clicked.connect(self.clear_memory)

        input_layout = QHBoxLayout()
        input_layout.addWidget(self.input)
        input_layout.addWidget(self.send_button)
        input_layout.addWidget(self.listen_button)
        input_layout.addWidget(self.stop_speech_button)

        self.see_screen_button = QPushButton("See Screen 🖥️")
        self.see_screen_button.clicked.connect(self.capture_screen)

        self.stop_screen_button = QPushButton("Stop Screen")
        self.stop_screen_button.clicked.connect(self.stop_screen_access)

        screen_layout = QHBoxLayout()
        screen_layout.addWidget(self.see_screen_button)
        screen_layout.addWidget(self.stop_screen_button)

        memory_layout = QHBoxLayout()
        memory_layout.addWidget(self.memory_button)
        memory_layout.addWidget(self.clear_memory_button)

        main.addLayout(header)
        main.addLayout(robot_layout)
        main.addWidget(self.status)
        main.addWidget(self.chat)
        main.addLayout(input_layout)
        main.addLayout(screen_layout)
        main.addLayout(memory_layout)

        self.resize(420, 550)
        self.update_controls()
        QTimer.singleShot(1200, self.start_background_voice_listener)

    # ======================================
    # BUSY STATE
    # ======================================

    def update_controls(self):
        busy = (
            self.ai_active or self.listen_active or self.speaking
            or self.capture_active or self.sequence_active
            or (self.computer_worker is not None
                and self.computer_worker.isRunning())
        )
        self.input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        # Keep this toggle available even while AAIRA is processing a command.
        self.listen_button.setEnabled(True)
        self.listen_button.setText(
            "Stop Listening 🎤" if self.background_listening_requested else "Start Listening 🎤"
        )
        self.stop_speech_button.setEnabled(self.speaking)
        self.see_screen_button.setEnabled(not busy)
        self.stop_screen_button.setEnabled(True)

    # ======================================
    # SCREEN VISION
    # ======================================

    def capture_screen(self):
        if (
            self.ai_active or self.listen_active or self.speaking
            or self.capture_active or self.sequence_active
        ):
            return

        self.cancel_capture = False
        self.capture_active = True
        self.pending_screen_image = None
        self.pending_screen_context = None
        self.status.setText("AAIRA: CAPTURING SCREEN...")
        self.chat.append("AAIRA: Capturing your screen...")
        self.update_controls()

        self.screen_worker = ScreenCaptureWorker()
        self.screen_worker.captured.connect(self.screen_captured)
        self.screen_worker.failed.connect(self.screen_capture_error)
        self.screen_worker.finished.connect(self.screen_capture_finished)
        self.screen_worker.start()

    def screen_captured(self, image_data, context):
        if self.cancel_capture:
            return
        self.pending_screen_image = image_data
        self.pending_screen_context = context
        self.status.setText("AAIRA: SCREEN READY — VISION ACTIVE")
        self.chat.append("AAIRA: Screen captured. I can inspect visible text, controls and layout.")
        self.chat.append("SCREEN CONTEXT: " + context.replace("\n", " | "))
        if self.pending_voice_screen_question:
            question = self.pending_voice_screen_question
            self.pending_voice_screen_question = None
            QTimer.singleShot(150, lambda q=question: self.start_ai_response(q))

    def screen_capture_error(self, error):
        self.chat.append("SCREEN ERROR: " + error)
        self.status.setText("AAIRA: SCREEN CAPTURE ERROR")

    def screen_capture_finished(self):
        self.capture_active = False
        self.screen_worker = None
        if self.pending_screen_image is None and not self.cancel_capture:
            self.status.setText("AAIRA: READY")
        self.update_controls()

    def stop_screen_access(self):
        self.cancel_capture = True
        self.pending_screen_image = None
        self.pending_screen_context = None
        self.status.setText("AAIRA: SCREEN IMAGE CLEARED")
        self.chat.append("AAIRA: Screen image cleared.")
        self.update_controls()

    # ======================================
    # EXACT COMMAND RECOGNITION
    # ======================================

    def parse_computer_command(self, message):
        text = message.strip()
        lower = text.lower().strip()

        if lower in ("clear memory", "delete jarvis memory", "forget our chats"):
            self.memory.clear()
            self.history.clear()
            return ("invalid", "AAIRA conversation memory has been cleared.")

        # Local productivity commands; explicit requests only.
        for prefix in ("create a reminder ", "remind me to ", "add reminder "):
            if lower.startswith(prefix):
                title = text[len(prefix):].strip().rstrip(".!?")
                return ("reminder", title) if title else ("invalid", "What should I remind you about?")

        for prefix in ("find file ", "search files for ", "find files named ", "look for file "):
            if lower.startswith(prefix):
                query = text[len(prefix):].strip().rstrip(".!?")
                return ("find_file", query) if query else ("invalid", "What file should I look for?")

        event_match = re.fullmatch(r"(?:create|add|schedule) (?:a )?(?:calendar )?event (.+?) on (\d{4}-\d{2}-\d{2}) at (\d{1,2}:\d{2})", text, re.IGNORECASE)
        if event_match:
            title, day, clock = event_match.groups()
            try:
                start_dt = datetime.strptime(day + " " + clock, "%Y-%m-%d %H:%M")
                end_dt = start_dt + timedelta(hours=1)
                return ("calendar_event", {"title": title.strip(), "start": start_dt.strftime("%B %d, %Y %I:%M:%S %p"), "end": end_dt.strftime("%B %d, %Y %I:%M:%S %p")})
            except ValueError:
                return ("invalid", "Use: create event Project meeting on 2026-12-20 at 14:30")

        # Deterministic browser routing: use the browser the user names.
        # These rules run before the language-model planner so it cannot
        # silently substitute Chrome for Safari (or another requested app).
        browser_search_patterns = [
            (r"(?:please\s+)?(?:open\s+)?safari\s+(?:and|then)\s+search\s+(?:for\s+)?(.+?)[.!]?", "Safari"),
            (r"(?:please\s+)?(?:open\s+)?(?:chrome|google\s+chrome)\s+(?:and|then)\s+search\s+(?:for\s+)?(.+?)[.!]?", "Google Chrome"),
            (r"search\s+(?:for\s+)?(.+?)\s+(?:using|in)\s+safari[.!]?", "Safari"),
            (r"search\s+(?:for\s+)?(.+?)\s+(?:using|in)\s+(?:chrome|google\s+chrome)[.!]?", "Google Chrome"),
        ]
        for pattern, browser_name in browser_search_patterns:
            match = re.fullmatch(pattern, text, re.IGNORECASE)
            if match:
                query = match.group(1).strip()
                if query:
                    return ("search", {"query": query, "browser": browser_name})
                return ("invalid", "What should I search for?")

        # WhatsApp messages are routed directly to the WhatsApp worker.
        # Do not send a generic 'send ... to ...' phrase unless WhatsApp is
        # explicitly part of the request.
        whatsapp_message_text = re.sub(
            r"^(?:please\s+)?open\s+whats\s*app\s+(?:and|then)\s+",
            "", text, flags=re.IGNORECASE
        ).strip()
        whatsapp_context = bool(re.search(r"whats\s*app", text, re.IGNORECASE))
        send_match = None
        if whatsapp_context:
            send_match = re.fullmatch(
                r"(?:please\s+)?(?:send|message)\s+(.+?)\s+to\s+(.+?)(?:\s+(?:on\s+)?whats\s*app)?[.!]?",
                whatsapp_message_text, re.IGNORECASE
            )
            if send_match is None:
                send_match = re.fullmatch(
                    r"(?:please\s+)?(?:open\s+)?whats\s*app\s+(?:and|then)\s+(?:send|message)\s+(.+?)\s+to\s+(.+?)[.!]?",
                    text, re.IGNORECASE
                )
        if send_match:
            body = send_match.group(1).strip().strip("\"'")
            recipient = send_match.group(2).strip().strip("\"'")
            phone_match = re.fullmatch(r"\+?[0-9][0-9 ()-]{7,20}", recipient)
            if body and recipient and phone_match:
                phone = re.sub(r"\D", "", recipient)
                if 8 <= len(phone) <= 15:
                    return ("whatsapp_send", {"phone": phone, "message": body})
                return ("invalid", "I couldn't read the WhatsApp number.")
            if body and recipient:
                return ("whatsapp_send_lookup", {"recipient": recipient, "message": body})
            return ("invalid", "I couldn't read the message or contact name.")

        # Direct Google/Chrome search without a separately named browser.
        combined_search = re.fullmatch(
            r"(?:please\s+)?(?:open\s+)?(?:google|chrome|google\s+chrome)\s+(?:and|then)?\s*(?:search|look\s+up)\s+(?:for\s+)?(.+?)[.!]?",
            text, re.IGNORECASE
        )
        if combined_search:
            query = combined_search.group(1).strip()
            if query:
                return ("search", {"query": query, "browser": "Google Chrome"})
            return ("invalid", "What should I search for?")

        # Open YouTube directly, or search YouTube for a requested topic.
        yt_search = re.fullmatch(r"(?:search\s+)?youtube\s+for\s+(.+?)[.!]?", text, re.IGNORECASE)
        if yt_search and yt_search.group(1).strip():
            return ("website", "https://www.youtube.com/results?search_query=" + quote_plus(yt_search.group(1).strip()))
        if lower in ("open youtube", "launch youtube"):
            return ("website", "https://www.youtube.com")

        named_call_match = re.fullmatch(
            r"(video\s+call|voice\s+call|call)\s+(.+?)\s+(?:on\s+)?whatsapp[.!]?",
            text, re.IGNORECASE
        )
        if named_call_match:
            kind = "video" if named_call_match.group(1).lower().startswith("video") else "voice"
            recipient = named_call_match.group(2).strip().strip("\"'")
            if recipient and not re.fullmatch(r"\+?[0-9][0-9 ()-]{7,20}", recipient):
                return ("whatsapp_call_lookup", {"recipient": recipient, "kind": kind})

        call_match = re.fullmatch(
            r"(video\s+call|voice\s+call|call)\s+(\+?[0-9][0-9 ()-]{7,20})\s+(?:on\s+)?whatsapp[.!]?",
            text, re.IGNORECASE
        )
        if call_match:
            kind = "video" if call_match.group(1).lower().startswith("video") else "voice"
            phone = re.sub(r"\D", "", call_match.group(2))
            if 8 <= len(phone) <= 15:
                return ("whatsapp_call", {"phone": phone, "kind": kind})
            return ("invalid", "Use an international WhatsApp number.")

        if lower in ("where is my mouse", "mouse position"):
            return ("mouse_position", None)

        if lower.startswith("move mouse to "):
            try:
                coordinates = lower.replace(
                    "move mouse to ", "", 1
                ).replace(" ", "").split(",")
                if len(coordinates) != 2:
                    raise ValueError()
                x, y = int(coordinates[0]), int(coordinates[1])
                width, height = pyautogui.size()
                if not (0 <= x < width and 0 <= y < height):
                    return (
                        "invalid",
                        "Coordinates are outside your screen."
                    )
                return ("move_mouse", {"x": x, "y": y})
            except ValueError:
                return ("invalid", "Use: move mouse to 500,300")

        for prefix, action in (
            ("double click at ", "double_click"),
            ("right click at ", "right_click"),
            ("click at ", "click")
        ):
            if lower.startswith(prefix):
                try:
                    coordinates = lower[len(prefix):].replace(
                        " ", ""
                    ).split(",")
                    if len(coordinates) != 2:
                        raise ValueError()
                    x, y = int(coordinates[0]), int(coordinates[1])
                    width, height = pyautogui.size()
                    if not (0 <= x < width and 0 <= y < height):
                        raise ValueError()
                    return (action, {"x": x, "y": y})
                except ValueError:
                    return ("invalid", "Use coordinates like 500,300.")

        if lower in ("scroll up", "scroll down"):
            return ("scroll", 5 if lower == "scroll up" else -5)

        if lower.startswith("type:"):
            body = text[5:].strip()
            return ("type_text", body) if body else (
                "invalid", "Tell me what to type."
            )

        for prefix in ("create note ", "write note ", "make a note "):
            if lower.startswith(prefix):
                body = text[len(prefix):].strip()
                return ("note_text", body) if body else (
                    "invalid", "Please provide note text."
                )

        for prefix in (
            "search web for ", "search google for ", "google search "
        ):
            if lower.startswith(prefix):
                query = text[len(prefix):].strip()
                return ("search", query) if query else (
                    "invalid", "What should I search for?"
                )

        # If the user first opened Safari/Chrome and then says "search for ...",
        # keep using that browser instead of silently switching to Chrome.
        if lower.startswith("search for "):
            query = text[len("search for "):].strip()
            browser_name = self.last_opened_app
            if browser_name not in ("Safari", "Google Chrome"):
                browser_name = "Google Chrome"
            return ("search", {"query": query, "browser": browser_name}) if query else (
                "invalid", "What should I search for?"
            )

        for prefix in ("open website ", "go to ", "visit ", "open url "):
            if lower.startswith(prefix):
                address = text[len(prefix):].strip().rstrip(".!?,")
                if "://" not in address:
                    address = "https://" + address
                parsed = urlparse(address)
                if (
                    parsed.scheme in ("http", "https")
                    and parsed.netloc
                    and not parsed.username
                    and not parsed.password
                ):
                    return ("website", address)
                return ("invalid", "Provide a valid website address.")

        if lower in ("close it", "close the app", "close last app"):
            if self.last_opened_app:
                return ("close_app", self.last_opened_app)
            return (
                "invalid",
                "I don't know which application to close."
            )

        if lower.startswith("close "):
            name = text[6:].strip().rstrip(".!?")
            if not name:
                return ("invalid", "Which app should I close?")
            app_name = self.ALLOWED_APPS.get(name.lower())
            if not app_name:
                # Let the natural-language interpreter handle it.
                return None
            return ("close_app", app_name)

        for prefix in ("open app ", "launch app ", "open ", "launch "):
            if lower.startswith(prefix):
                name = text[len(prefix):].strip().rstrip(".!?")
                if not name:
                    return ("invalid", "Which app should I open?")

                # Important Phase 6B fix:
                # If this is not a single approved app, return None.
                # This lets multi-action requests reach the AI planner.
                if "." in name and " " not in name:
                    address = name if "://" in name else "https://" + name
                    parsed = urlparse(address)
                    if (
                        parsed.scheme in ("http", "https")
                        and parsed.netloc
                        and not parsed.username
                        and not parsed.password
                    ):
                        return ("website", address)

                app_name = self.ALLOWED_APPS.get(name.lower())
                if not app_name:
                    return None
                return ("app", app_name)

        return None

    # ======================================
    # PHASE 6B: VALIDATE AND RUN SEQUENCES
    # ======================================

    def validate_planned_action(self, item):
        if not isinstance(item, dict):
            return None

        intent = item.get("intent")
        target = str(item.get("target") or "").strip()

        if intent == "open_app":
            app_name = self.ALLOWED_APPS.get(target.lower())
            return ("app", app_name) if app_name else None

        if intent == "close_app":
            app_name = self.ALLOWED_APPS.get(target.lower())
            if app_name and app_name.lower() not in (
                "project jarvis", "jarvis"
            ):
                return ("close_app", app_name)
            return None

        if intent == "search":
            if target and len(target) <= 300:
                return ("search", target)
            return None

        if intent == "website":
            address = target
            if address and "://" not in address:
                address = "https://" + address
            parsed = urlparse(address)
            if (
                parsed.scheme in ("http", "https")
                and parsed.netloc
                and not parsed.username
                and not parsed.password
            ):
                return ("website", address)
            return None

        if intent == "scroll":
            amount = item.get("amount")
            if (
                not isinstance(amount, int)
                or isinstance(amount, bool)
                or amount == 0
                or abs(amount) > 10
            ):
                return None
            return ("scroll", amount)

        if intent == "mouse_position":
            return ("mouse_position", None)

        if intent in (
            "move_mouse", "click", "double_click", "right_click"
        ):
            x, y = item.get("x"), item.get("y")
            if (
                not isinstance(x, int) or isinstance(x, bool)
                or not isinstance(y, int) or isinstance(y, bool)
            ):
                return None

            width, height = pyautogui.size()
            if not (0 <= x < width and 0 <= y < height):
                return None
            return (intent, {"x": x, "y": y})

        return None

    def command_understood(self, raw_result):
        if self.current_request_from_voice and (
            self.voice_request_cancelled or not self.background_listening_requested
        ):
            self.ai_active = False
            self.current_request_from_voice = False
            self.status.setText("AAIRA: LISTENING PAUSED")
            self.update_controls()
            return
        try:
            data = json.loads(raw_result)
            if not isinstance(data, dict):
                raise ValueError("Invalid command data.")

            intent = data.get("intent", "chat")

            if intent == "chat":
                self.start_ai_response(self.current_message)
                return

            if intent == "sequence":
                actions = data.get("actions")
                if (
                    not isinstance(actions, list)
                    or not 2 <= len(actions) <= 6
                ):
                    self.start_ai_response(self.current_message)
                    return

                validated_actions = []
                for item in actions:
                    action = self.validate_planned_action(item)
                    if action is None:
                        self.chat.append(
                            "AAIRA: I found an unsupported or invalid "
                            "step. Nothing in this sequence was executed."
                        )
                        self.ai_active = False
                        self.status.setText("AAIRA: READY")
                        self.update_controls()
                        return
                    validated_actions.append(action)

                self.ai_active = False
                self.start_sequence(validated_actions)
                return

            action = self.validate_planned_action(data)
            if action is None:
                self.start_ai_response(self.current_message)
                return

            self.ai_active = False
            self.update_controls()
            self.start_computer_action(*action)

        except Exception as error:
            self.chat.append(
                "AAIRA: Command interpretation error: " + str(error)
            )
            self.start_ai_response(self.current_message)

    def start_sequence(self, actions):
        self.sequence_actions = actions
        self.sequence_index = 0
        self.sequence_active = True
        self.sequence_result = None

        self.chat.append(
            "AAIRA: Starting a task with "
            + str(len(actions)) + " steps."
        )
        self.update_controls()
        self.execute_next_sequence_step()

    def execute_next_sequence_step(self):
        if not self.sequence_active:
            return

        if self.sequence_index >= len(self.sequence_actions):
            total = len(self.sequence_actions)
            self.sequence_active = False
            self.sequence_actions = []
            self.sequence_result = None
            self.announce_computer_result(
                "All " + str(total)
                + " steps have been completed successfully."
            )
            return

        action_type, target = self.sequence_actions[self.sequence_index]
        step_number = self.sequence_index + 1
        self.sequence_result = None

        self.chat.append(
            "AAIRA: Executing step "
            + str(step_number) + " of "
            + str(len(self.sequence_actions)) + ": "
            + action_type.replace("_", " ")
        )
        self.status.setText(
            "AAIRA: EXECUTING STEP " + str(step_number)
        )

        if action_type == "app":
            self.last_opened_app = target

        self.computer_worker = ComputerActionWorker(action_type, target)
        self.computer_worker.completed.connect(
            self.sequence_action_succeeded
        )
        self.computer_worker.failed.connect(
            self.sequence_action_failed
        )
        self.computer_worker.finished.connect(
            self.computer_action_finished
        )
        self.update_controls()
        self.computer_worker.start()

    def sequence_action_succeeded(self, message):
        self.sequence_result = ("success", message)

    def sequence_action_failed(self, message):
        self.sequence_result = ("failed", message)

    def command_interpretation_failed(self, error):
        if self.current_request_from_voice and (
            self.voice_request_cancelled or not self.background_listening_requested
        ):
            self.ai_active = False
            self.current_request_from_voice = False
            self.status.setText("AAIRA: LISTENING PAUSED")
            self.update_controls()
            return
        self.chat.append("AAIRA COMMAND UNDERSTANDING: " + str(error))
        self.start_ai_response(self.current_message)

    def command_worker_finished(self):
        self.command_worker = None
        if (
            not self.ai_active and not self.speaking
            and not self.sequence_active
        ):
            self.status.setText("AAIRA: READY")
        self.update_controls()

    # ======================================
    # EXECUTE ONE COMPUTER ACTION
    # ======================================

    def start_computer_action(self, action_type, target):
        if action_type == "invalid":
            self.announce_computer_result(target)
            return

        if (
            self.ai_active or self.listen_active or self.speaking
            or self.capture_active or self.sequence_active
            or (self.computer_worker is not None
                and self.computer_worker.isRunning())
        ):
            return

        if action_type == "app":
            self.last_opened_app = target

        self.status.setText("AAIRA: EXECUTING...")
        self.computer_worker = ComputerActionWorker(action_type, target)
        self.computer_worker.completed.connect(
            self.announce_computer_result
        )
        self.computer_worker.failed.connect(
            self.announce_computer_error
        )
        self.computer_worker.finished.connect(
            self.computer_action_finished
        )
        self.update_controls()
        self.computer_worker.start()

    def announce_computer_result(self, message):
        self.chat.append("AAIRA: " + message)
        try:
            if (getattr(self, "current_message", None)
                    and self.current_message.strip().lower() not in (
                        "clear memory", "delete jarvis memory", "forget our chats"
                    )):
                self.memory.save_turn(self.current_message, message)
        except Exception as memory_error:
            self.chat.append("MEMORY WARNING: " + str(memory_error))
        self.start_speech_with_stop_listener(message)

    def announce_computer_error(self, message):
        self.chat.append("AAIRA CONTROL ERROR: " + message)
        self.status.setText("AAIRA: ACTION FAILED")

    def computer_action_finished(self):
        self.computer_worker = None

        if self.sequence_active:
            result = self.sequence_result
            self.sequence_result = None

            if result is None or result[0] == "failed":
                failed_step = self.sequence_index + 1
                error_message = (
                    result[1] if result else "No result was returned."
                )
                self.sequence_active = False
                self.sequence_actions = []

                message = (
                    "Task stopped at step " + str(failed_step)
                    + ". " + error_message
                )
                self.chat.append("AAIRA: " + message)
                self.announce_computer_result(message)
                return

            self.chat.append("AAIRA: " + result[1])
            self.sequence_index += 1
            QTimer.singleShot(300, self.execute_next_sequence_step)
            self.update_controls()
            return

        if not self.speaking:
            self.status.setText("AAIRA: LISTENING IN BACKGROUND" if self.background_listening_requested else "AAIRA: LISTENING PAUSED")
        self.update_controls()

    # ======================================
    # SEND MESSAGE
    # ======================================

    def send_message(self):
        message = self.input.text().strip()
        if not message:
            return

        self.current_request_from_voice = bool(self.voice_request_pending)
        self.voice_request_pending = False
        self.voice_request_cancelled = False

        if (
            self.ai_active or self.listen_active or self.speaking
            or self.capture_active or self.sequence_active
            or (self.computer_worker is not None
                and self.computer_worker.isRunning())
        ):
            return

        # Exact app/browser/WhatsApp commands take priority. Explicitly named
        # app requests are kept out of the generic model planner when they are
        # compound but unsupported, preventing it from substituting another app.
        computer_command = self.parse_computer_command(message)
        if computer_command is not None:
            self.chat.append("YOU: " + message)
            self.current_message = message
            self.input.clear()
            self.start_computer_action(*computer_command)
            return

        self.chat.append("YOU: " + message)
        self.input.clear()
        self.current_message = message
        self.ai_active = True
        self.status.setText("AAIRA: UNDERSTANDING COMMAND...")
        self.update_controls()

        self.command_worker = CommandUnderstandingWorker(message)
        self.command_worker.understood.connect(self.command_understood)
        self.command_worker.failed.connect(
            self.command_interpretation_failed
        )
        self.command_worker.finished.connect(self.command_worker_finished)
        self.command_worker.start()

    # ======================================
    # NORMAL AI RESPONSE
    # ======================================

    def start_ai_response(self, message):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Persistent text-only context, automatically pruned after 30 days.
        messages.extend(self.memory.recent(limit=12))

        user_message = {"role": "user", "content": message}
        screen_image = self.pending_screen_image

        if screen_image:
            screen_context = self.pending_screen_context or "Screen context unavailable."
            user_message["content"] = (
                "The user asks: " + message + "\n\n"
                "PHASE 8 SCREEN ANALYSIS CONTEXT:\n" + screen_context + "\n\n"
                "Inspect the attached screenshot. Describe visible interface elements accurately. "
                "If asked how to interact with something, give safe step-by-step guidance. "
                "Do not claim to click or change anything."
            )
            user_message["images"] = [screen_image]
            self.chat.append("AAIRA: Using captured screen and active-window context.")
            self.pending_screen_image = None
            self.pending_screen_context = None

        messages.append(user_message)
        self.current_message = message
        self.ai_active = True
        self.status.setText("AAIRA: THINKING...")
        self.update_controls()

        self.ai_worker = AIWorker(messages)
        self.ai_worker.finished_response.connect(self.show_response)
        self.ai_worker.failed.connect(self.show_error)
        self.ai_worker.finished.connect(self.ai_finished)
        self.ai_worker.start()

    def show_response(self, answer):
        self.chat.append("AAIRA: " + answer)
        self.history.append(
            {"role": "user", "content": self.current_message}
        )
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-12:]
        try:
            self.memory.save_turn(self.current_message, answer)
        except Exception as memory_error:
            self.chat.append("MEMORY WARNING: " + str(memory_error))

        self.start_speech_with_stop_listener(answer)

    def toggle_memory(self):
        self.memory.enabled = not self.memory.enabled
        self.memory_button.setText("Memory: ON" if self.memory.enabled else "Memory: OFF")
        state = "enabled" if self.memory.enabled else "paused"
        self.chat.append("AAIRA: Conversation memory is " + state + ".")

    def clear_memory(self):
        try:
            self.memory.clear()
            self.history.clear()
            self.chat.append("AAIRA: Local conversation memory cleared.")
        except Exception as error:
            self.chat.append("MEMORY ERROR: " + str(error))

    def start_speech_with_stop_listener(self, spoken_text):
        """Start the microphone listener before TTS so calibration hears room noise,
        not AAIRA's own voice. A short delay lets the listener finish calibration.
        """
        self.speech_cancelled = False
        self.speaking = True
        self.barge_in_capturing = False
        self.status.setText("AAIRA: STARTING VOICE...")
        self.update_controls()

        # Stop any stale listener before creating a fresh one.
        if self.barge_in_worker is not None and self.barge_in_worker.isRunning():
            self.barge_in_worker.stop()

        if self.background_voice_worker is not None and self.background_voice_worker.isRunning():
            self.background_voice_worker.set_enabled(False)

        self.barge_in_worker = BargeInWorker()
        self.barge_in_worker.transcribed.connect(self.barge_in_transcribed)
        self.barge_in_worker.failed.connect(self.barge_in_failed)
        self.barge_in_worker.start()

        def launch_voice():
            if self.speech_cancelled or not self.speaking:
                return
            self.status.setText("AAIRA: SPEAKING...")
            self.voice_worker = VoiceWorker(spoken_text)
            self.voice_worker.finished_speaking.connect(self.speech_finished)
            self.voice_worker.failed.connect(self.speech_error)
            self.voice_worker.start()

        # Eight 1024-sample blocks at 16 kHz take about half a second.
        QTimer.singleShot(650, launch_voice)

    def stop_speaking(self):
        self.speech_cancelled = True
        worker = self.voice_worker
        if worker is not None and worker.isRunning():
            worker.stop()
            self.chat.append("AAIRA: Speech stopped.")
        if self.barge_in_worker is not None and self.barge_in_worker.isRunning():
            self.barge_in_worker.stop()
        self.speaking = False
        self.barge_in_capturing = False
        self.status.setText("AAIRA: LISTENING IN BACKGROUND" if self.background_listening_requested else "AAIRA: LISTENING PAUSED")
        self.sync_background_listener_state()
        self.update_controls()

    def barge_in_started(self):
        # Deliberately do not pause TTS on microphone activity. Only a
        # fully recognised allow-listed STOP phrase can interrupt speech.
        return

    def barge_in_transcribed(self, text):
        command = BargeInWorker.normalise_command(text)
        self.chat.append("STOP COMMAND RECOGNISED: " + command)
        if BargeInWorker.is_stop_command(command):
            self.stop_speaking()

    def barge_in_failed(self, message):
        self.barge_in_capturing = False
        self.listen_active = False
        self.chat.append("VOICE INPUT: " + message)
        self.barge_in_worker = None
        if not self.ai_active and not self.speaking:
            self.status.setText("AAIRA: LISTENING IN BACKGROUND" if self.background_listening_requested else "AAIRA: LISTENING PAUSED")
        if not self.speaking:
            self.sync_background_listener_state()
        self.update_controls()

    def speech_finished(self):
        self.speaking = False
        self.speech_cancelled = False
        if self.barge_in_worker is not None and self.barge_in_worker.isRunning():
            self.barge_in_worker.stop()
        self.barge_in_capturing = False
        self.status.setText("AAIRA: LISTENING IN BACKGROUND" if self.background_listening_requested else "AAIRA: LISTENING PAUSED")
        self.sync_background_listener_state()
        self.update_controls()

    def speech_error(self, error):
        self.speaking = False
        self.status.setText("AAIRA: READY — VOICE ERROR")
        self.chat.append("VOICE ERROR: " + error)
        self.sync_background_listener_state()
        self.update_controls()

    def ai_finished(self):
        self.ai_active = False
        self.ai_worker = None
        if not self.speaking:
            self.status.setText("AAIRA: READY")
        self.update_controls()

    def show_error(self, error):
        self.chat.append("AAIRA ERROR: " + error)
        self.status.setText("AAIRA: CONNECTION ERROR")

    # ======================================
    # PHASE 9: ALWAYS-AVAILABLE VOICE
    # ======================================

    @staticmethod
    def normalise_voice_phrase(value):
        value = re.sub(r"[^a-z0-9 ]", " ", (value or "").lower())
        value = re.sub(r"\s+", " ", value).strip()
        value = re.sub(r"\baa\s+ira\b", "aaira", value)
        value = re.sub(r"\baira\b", "aaira", value)
        return value

    def start_background_voice_listener(self):
        if self.background_voice_worker is not None and self.background_voice_worker.isRunning():
            return
        self.background_voice_worker = BackgroundVoiceWorker()
        self.background_voice_worker.recognised.connect(self.background_voice_recognised)
        self.background_voice_worker.failed.connect(self.background_voice_error)
        self.background_voice_worker.start()
        self.background_voice_worker.set_enabled(self.background_listening_requested)
        self.listen_button.setText(
            "Stop Listening 🎤" if self.background_listening_requested else "Start Listening 🎤"
        )
        if self.background_listening_requested:
            self.status.setText("AAIRA: LISTENING IN BACKGROUND")
        else:
            self.status.setText("AAIRA: LISTENING PAUSED")

    def sync_background_listener_state(self):
        """Respect the user's listening toggle; pause during AAIRA's own speech."""
        if self.background_voice_worker is not None and self.background_voice_worker.isRunning():
            self.background_voice_worker.set_enabled(
                self.background_listening_requested and not self.speaking
            )

    def toggle_background_listening(self):
        self.background_listening_requested = not self.background_listening_requested
        self.sync_background_listener_state()
        self.listen_button.setText(
            "Stop Listening 🎤" if self.background_listening_requested else "Start Listening 🎤"
        )
        if self.background_listening_requested:
            if self.background_voice_worker is None or not self.background_voice_worker.isRunning():
                self.start_background_voice_listener()
            else:
                if not self.speaking:
                    self.status.setText("AAIRA: LISTENING IN BACKGROUND")
        else:
            if self.current_request_from_voice and self.ai_active:
                self.voice_request_cancelled = True
            # Do not start any further steps in an active multi-step task. A
            # computer action already in progress is allowed to finish safely.
            if self.sequence_active:
                self.sequence_active = False
                self.sequence_actions = []
                self.sequence_result = None
                self.chat.append("AAIRA: Voice control paused. Remaining steps cancelled.")
            else:
                self.chat.append("AAIRA: Voice control paused.")
            self.status.setText("AAIRA: LISTENING PAUSED")

    def background_voice_recognised(self, phrase):
        command = self.normalise_voice_phrase(phrase)
        if not command:
            return

        # No wake/sleep phrase is required. Every recognised utterance is treated
        # as a command while the user's background-listening toggle is ON.
        if not self.background_listening_requested:
            return
        if self.ai_active or self.speaking or self.listen_active or self.capture_active or self.sequence_active:
            return
        if self.computer_worker is not None and self.computer_worker.isRunning():
            return

        self.chat.append("YOU (VOICE): " + phrase)
        command = re.sub(r"^(hey )?aaira\s+", "", command).strip()
        if command:
            self.route_background_command(command)

    def route_background_command(self, command):
        if self.ai_active or self.speaking or self.listen_active or self.capture_active or self.sequence_active:
            return
        if self.computer_worker is not None and self.computer_worker.isRunning():
            return
        screen_question = any(term in command for term in (
            "what can you see", "what do you see", "look at my screen",
            "what is on my screen", "read my screen", "describe my screen",
            "screen par kya hai", "screen pe kya hai", "kya dikh raha hai"
        ))
        if screen_question:
            self.pending_voice_screen_question = command
            self.capture_screen()
            return
        self.voice_request_pending = True
        self.input.setText(command)
        self.send_message()

    def background_voice_error(self, message):
        self.chat.append("VOICE INPUT: " + message)
        self.status.setText("AAIRA: BACKGROUND MIC ERROR")

    # ======================================
    # MICROPHONE
    # ======================================

    def start_listening(self):
        # Backward-compatible entry point: the Listen button now toggles the
        # persistent background listener instead of starting a one-shot recording.
        self.toggle_background_listening()

    def voice_status(self, message):
        self.status.setText("AAIRA: " + message)

    def voice_error(self, message):
        self.chat.append("VOICE INPUT: " + message)
        self.status.setText("AAIRA: READY")

    def voice_recognised(self, text):
        self.chat.append("YOU (VOICE): " + text)
        self.input.setText(text)
        self.listen_active = False
        self.send_message()

    def listen_finished(self):
        self.listen_active = False
        self.listen_worker = None
        self.sync_background_listener_state()
        if not self.ai_active and not self.speaking:
            self.status.setText("AAIRA: READY")
        self.update_controls()

    # ======================================
    # DRAG WINDOW
    # ======================================

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.old_position = event.globalPosition().toPoint()

    def mouseMoveEvent(self, event):
        if self.old_position is not None:
            new_position = event.globalPosition().toPoint()
            difference = new_position - self.old_position
            self.move(self.pos() + difference)
            self.old_position = new_position

    def mouseReleaseEvent(self, event):
        self.old_position = None

    # ======================================
    # CLOSE AAIRA
    # ======================================

    def closeEvent(self, event):
        workers = [
            self.ai_worker,
            self.command_worker,
            self.listen_worker,
            self.background_voice_worker,
            self.voice_worker,
            self.barge_in_worker,
            self.screen_worker,
            self.computer_worker
        ]
        if self.background_voice_worker is not None and self.background_voice_worker.isRunning():
            self.background_voice_worker.stop()
        if self.voice_worker is not None and self.voice_worker.isRunning():
            self.voice_worker.stop()
        if self.barge_in_worker is not None and self.barge_in_worker.isRunning():
            self.barge_in_worker.stop()
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.wait()
        event.accept()


# ==========================================
# START AAIRA
# ==========================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Aaira()

    screen = app.primaryScreen().availableGeometry()
    window.move(
        screen.width() - window.width() - 40,
        screen.height() - window.height() - 60
    )

    window.show()
    sys.exit(app.exec())
