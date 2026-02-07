from sarvamai import SarvamAI
import os, pygame, base64, tempfile
from dotenv import load_dotenv

load_dotenv()

client = SarvamAI(api_subscription_key=os.getenv("SARVAM_API_KEY"))

pygame.mixer.init()

def test_sarvam_tts(text):
    audio_resp = client.text_to_speech.convert(
        text=text,
        target_language_code="hi-IN",
        speaker="anushka",
        model="bulbul:v2"
    )

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)  # IMPORTANT on Windows

    with open(path, "wb") as f:
        f.write(b"".join(base64.b64decode(chunk) for chunk in audio_resp.audios))

    pygame.mixer.music.load(path)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    os.remove(path)

test_sarvam_tts("नमस्ते! यह सरवम की TTS टेस्ट है।")
