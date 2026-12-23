import sys
import json
import base64
import subprocess
import urllib.request
import urllib.error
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
from PySide6.QtGui import QPainter, QColor, QPen, QBrush


MODEL = "gemma3:4b"
API_URL = "http://localhost:11434/api/chat"
WHISPER_MODEL = "mlx-community/whisper-base-mlx"

SYSTEM_PROMPT = """
You are JARVIS, a helpful desktop AI assistant.
Understand English and Hindi. Reply in the same language as the user.
Be friendly, intelligent and clear. Explain technical topics simply.
If an image is attached, use it to answer questions about the visible screen.
Only claim to see screen content when an image is actually attached to the message.
You cannot control the computer unless an approved computer-control tool is provided.
"""


# --------------------------------
# AI RESPONSE WORKER
# --------------------------------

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
                API_URL,
                data=data,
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
                "Cannot connect to Ollama. Please check that Ollama is running.\n"
                + str(error)
            )
        except Exception as error:
            self.failed.emit(str(error))


# --------------------------------
# MICROPHONE AND WHISPER WORKER
# --------------------------------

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
                self.failed.emit("I could not recognise your speech. Try again.")
                return
            self.transcribed.emit(text)

        except Exception as error:
            self.failed.emit("Microphone or Whisper error: " + str(error))


# --------------------------------
# SCREEN CAPTURE WORKER
# Captures only after the user presses See Screen.
# --------------------------------

class ScreenCaptureWorker(QThread):
    captured = Signal(str)
    failed = Signal(str)

    def run(self):
        try:
            with mss.mss() as screen:
                # Monitor 1 is the primary display. Use monitor 0 for all displays.
                monitor = screen.monitors[1]
                shot = screen.grab(monitor)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                image.thumbnail((1600, 1600))

                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=75)
                encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
                self.captured.emit(encoded)

        except Exception as error:
            self.failed.emit(
                "Screen capture failed. Check macOS Screen Recording permission.\n"
                + str(error)
            )


# --------------------------------
# TEXT TO SPEECH WORKER
# --------------------------------

class VoiceWorker(QThread):
    finished_speaking = Signal()
    failed = Signal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            subprocess.run(["say", self.text], check=True, timeout=180)
            self.finished_speaking.emit()
        except Exception as error:
            self.failed.emit(str(error))


# --------------------------------
# ROBOT ANIMATION
# --------------------------------

class Robot(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(190, 190)
        self.animation = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(80)

    def animate(self):
        self.animation += 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(QColor(0, 220, 255, 35)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(15, 15, 160, 160)
        painter.setBrush(QColor("#102D42"))
        painter.setPen(QPen(QColor("#00DFFF"), 3))
        painter.drawRoundedRect(35, 35, 120, 115, 35, 35)
        painter.setBrush(QColor("#00E5FF"))
        painter.setPen(Qt.PenStyle.NoPen)
        blink = self.animation % 45 < 2
        if blink:
            painter.drawRoundedRect(65, 83, 22, 4, 3, 3)
            painter.drawRoundedRect(105, 83, 22, 4, 3, 3)
        else:
            painter.drawEllipse(65, 73, 22, 22)
            painter.drawEllipse(105, 73, 22, 22)
        painter.setPen(QPen(QColor("#00E5FF"), 3))
        painter.drawLine(95, 35, 95, 20)
        painter.drawEllipse(89, 10, 12, 12)
        painter.setBrush(QColor("#00DFFF"))
        painter.drawRoundedRect(65, 125, 60, 5, 3, 3)


# --------------------------------
# MAIN JARVIS APPLICATION
# --------------------------------

class Jarvis(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Project JARVIS")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self.old_position = None
        self.history = []
        self.ai_worker = None
        self.listen_worker = None
        self.voice_worker = None
        self.screen_worker = None

        self.ai_active = False
        self.listen_active = False
        self.speaking = False
        self.capture_active = False
        self.cancel_capture = False
        self.pending_screen_image = None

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
        title = QLabel("PROJECT JARVIS")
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

        self.status = QLabel("JARVIS: READY")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setFixedHeight(150)
        self.chat.append("JARVIS: Hello! My AI and voice systems are ready.")

        self.input = QLineEdit()
        self.input.setPlaceholderText("Type your message...")
        self.input.returnPressed.connect(self.send_message)

        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)
        self.listen_button = QPushButton("Listen 🎤")
        self.listen_button.clicked.connect(self.start_listening)

        input_layout = QHBoxLayout()
        input_layout.addWidget(self.input)
        input_layout.addWidget(self.send_button)
        input_layout.addWidget(self.listen_button)

        self.see_screen_button = QPushButton("See Screen 🖥️")
        self.see_screen_button.clicked.connect(self.capture_screen)
        self.stop_screen_button = QPushButton("Stop Screen")
        self.stop_screen_button.clicked.connect(self.stop_screen_access)

        screen_layout = QHBoxLayout()
        screen_layout.addWidget(self.see_screen_button)
        screen_layout.addWidget(self.stop_screen_button)

        main.addLayout(header)
        main.addLayout(robot_layout)
        main.addWidget(self.status)
        main.addWidget(self.chat)
        main.addLayout(input_layout)
        main.addLayout(screen_layout)

        self.resize(420, 550)
        self.update_controls()

    # --------------------------------
    # BUSY STATE / CONTROL MANAGEMENT
    # --------------------------------

    def update_controls(self):
        busy = (
            self.ai_active or self.listen_active or
            self.speaking or self.capture_active
        )
        self.input.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        self.listen_button.setEnabled(not busy)
        self.see_screen_button.setEnabled(not busy)
        # Stop Screen remains available so a pending image can be cleared.
        self.stop_screen_button.setEnabled(True)

    # --------------------------------
    # CAPTURE SCREEN ON DEMAND
    # --------------------------------

    def capture_screen(self):
        if (self.ai_active or self.listen_active or self.speaking
                or self.capture_active):
            return

        self.cancel_capture = False
        self.capture_active = True
        self.pending_screen_image = None
        self.status.setText("JARVIS: CAPTURING SCREEN...")
        self.chat.append("JARVIS: Capturing the screen once for your next question...")
        self.update_controls()

        self.screen_worker = ScreenCaptureWorker()
        self.screen_worker.captured.connect(self.screen_captured)
        self.screen_worker.failed.connect(self.screen_capture_error)
        self.screen_worker.finished.connect(self.screen_capture_finished)
        self.screen_worker.start()

    def screen_captured(self, image_data):
        if self.cancel_capture:
            return
        self.pending_screen_image = image_data
        self.status.setText("JARVIS: SCREEN READY — ASK A QUESTION")
        self.chat.append(
            "JARVIS: Screen captured. Your next text or voice question will include this image."
        )

    def screen_capture_error(self, error):
        self.chat.append("SCREEN ERROR: " + error)
        self.status.setText("JARVIS: SCREEN CAPTURE ERROR")

    def screen_capture_finished(self):
        self.capture_active = False
        self.screen_worker = None
        if self.pending_screen_image is None and not self.cancel_capture:
            self.status.setText("JARVIS: READY")
        self.update_controls()

    def stop_screen_access(self):
        self.cancel_capture = True
        self.pending_screen_image = None
        self.status.setText("JARVIS: SCREEN IMAGE CLEARED")
        self.chat.append("JARVIS: Screen access stopped. No screenshot is attached to the next question.")
        self.update_controls()

    # --------------------------------
    # SEND MESSAGE TO AI
    # --------------------------------

    def send_message(self):
        message = self.input.text().strip()
        if not message:
            return
        if self.ai_active or self.listen_active or self.speaking or self.capture_active:
            return

        self.chat.append("YOU: " + message)
        self.input.clear()

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.history[-10:])

        user_message = {"role": "user", "content": message}
        screen_image = self.pending_screen_image
        if screen_image:
            user_message["images"] = [screen_image]
            self.chat.append("JARVIS: Using the captured screen for this question.")
            self.pending_screen_image = None

        messages.append(user_message)
        self.current_message = message

        self.ai_active = True
        self.status.setText("JARVIS: THINKING...")
        self.update_controls()

        self.ai_worker = AIWorker(messages)
        self.ai_worker.finished_response.connect(self.show_response)
        self.ai_worker.failed.connect(self.show_error)
        self.ai_worker.finished.connect(self.ai_finished)
        self.ai_worker.start()

    # --------------------------------
    # DISPLAY AI ANSWER AND SPEAK IT
    # --------------------------------

    def show_response(self, answer):
        self.chat.append("JARVIS: " + answer)
        self.history.append({"role": "user", "content": self.current_message})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-12:]

        self.speaking = True
        self.status.setText("JARVIS: SPEAKING...")
        self.update_controls()

        self.voice_worker = VoiceWorker(answer)
        self.voice_worker.finished_speaking.connect(self.speech_finished)
        self.voice_worker.failed.connect(self.speech_error)
        self.voice_worker.start()

    def speech_finished(self):
        self.speaking = False
        self.status.setText("JARVIS: READY")
        self.update_controls()

    def speech_error(self, error):
        self.speaking = False
        self.status.setText("JARVIS: READY — VOICE ERROR")
        self.chat.append("VOICE ERROR: " + error)
        self.update_controls()

    # --------------------------------
    # AI WORKER FINISHED
    # --------------------------------

    def ai_finished(self):
        self.ai_active = False
        self.ai_worker = None
        if not self.speaking:
            self.status.setText("JARVIS: READY")
        self.update_controls()

    def show_error(self, error):
        self.chat.append("JARVIS ERROR: " + error)
        self.status.setText("JARVIS: CONNECTION ERROR")

    # --------------------------------
    # START MICROPHONE
    # --------------------------------

    def start_listening(self):
        if (self.ai_active or self.listen_active or self.speaking
                or self.capture_active):
            return

        self.listen_active = True
        self.status.setText("JARVIS: STARTING MICROPHONE...")
        self.update_controls()

        self.listen_worker = ListenWorker()
        self.listen_worker.transcribed.connect(self.voice_recognised)
        self.listen_worker.status_update.connect(self.voice_status)
        self.listen_worker.failed.connect(self.voice_error)
        self.listen_worker.finished.connect(self.listen_finished)
        self.listen_worker.start()

    def voice_status(self, message):
        self.status.setText("JARVIS: " + message)

    def voice_error(self, message):
        self.chat.append("VOICE INPUT: " + message)
        self.status.setText("JARVIS: READY")

    def voice_recognised(self, text):
        self.chat.append("YOU (VOICE): " + text)
        self.input.setText(text)
        # Transcription is complete; allow send_message to start the AI worker.
        self.listen_active = False
        self.send_message()

    def listen_finished(self):
        self.listen_active = False
        self.listen_worker = None
        if not self.ai_active and not self.speaking:
            self.status.setText("JARVIS: READY")
        self.update_controls()

    # --------------------------------
    # DRAG WINDOW
    # --------------------------------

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

    # --------------------------------
    # CLOSE APPLICATION
    # --------------------------------

    def closeEvent(self, event):
        workers = [
            self.ai_worker,
            self.listen_worker,
            self.voice_worker,
            self.screen_worker
        ]
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.wait()
        event.accept()


# --------------------------------
# START JARVIS
# --------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Jarvis()
    screen = app.primaryScreen().availableGeometry()
    window.move(
        screen.width() - window.width() - 40,
        screen.height() - window.height() - 60
    )
    window.show()
    sys.exit(app.exec())
