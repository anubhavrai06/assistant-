import base64
import json
import urllib.request
from io import BytesIO

import mss
from PIL import Image


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma3:4b"


def capture_screen():
    with mss.mss() as screen:
        monitor = screen.monitors[1]
        screenshot = screen.grab(monitor)

        image = Image.frombytes(
            "RGB",
            screenshot.size,
            screenshot.rgb
        )

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=75)

        return base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")


def ask_jarvis_about_screen():
    print("Capturing your screen...")
    image_data = capture_screen()

    question = input(
        "What should JARVIS explain about your screen? "
    )

    payload = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": question,
                "images": [image_data]
            }
        ]
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    print("\nJARVIS is examining the screen...\n")

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    print("JARVIS:", result["message"]["content"])


if __name__ == "__main__":
    try:
        ask_jarvis_about_screen()
    except Exception as error:
        print("\nERROR:", error)
