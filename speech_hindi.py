from sarvamai import SarvamAI
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import time
import pyaudio
import wave
from vosk import Model, KaldiRecognizer
import tempfile
import json
import pygame
import base64

# Load environment variables
load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")

# Initialize services
print("🔄 Initializing services...")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.environ['GROQ_API_KEY'])
sarvam_client = SarvamAI(api_subscription_key=SARVAM_API_KEY)

# Load Vosk Hindi model
VOSK_MODEL_PATH = r"D:\audio_models\vosk-model-hi-0.22\vosk-model-hi-0.22"
vosk_model = Model(VOSK_MODEL_PATH)

# Initialize pygame for audio playback
pygame.mixer.init()

print("✅ Services initialized!\n")

def record_audio(duration=5):
    """Record audio from microphone"""
    print(f"🎤 Recording for {duration} seconds... SPEAK NOW!")
    
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 16000
    
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK)
    
    frames = []
    for _ in range(0, int(RATE / CHUNK * duration)):
        data = stream.read(CHUNK)
        frames.append(data)
    
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    wf = wave.open(temp_file.name, 'wb')
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(p.get_sample_size(FORMAT))
    wf.setframerate(RATE)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    print("✅ Recording complete!")
    return temp_file.name

def transcribe_hindi(audio_path):
    """Transcribe Hindi audio using Vosk"""
    print("📝 Transcribing Hindi audio...")
    
    recognizer = KaldiRecognizer(vosk_model, 16000)
    
    with wave.open(audio_path, "rb") as wf:
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            recognizer.AcceptWaveform(data)
    
    result = json.loads(recognizer.FinalResult())
    hindi_text = result.get("text", "")
    
    print(f"🎤 Hindi: {hindi_text}")
    return hindi_text

def translate_to_english(hindi_text):
    """Translate Hindi to English using Sarvam AI"""
    print("🔄 Translating to English...")
    
    translation = sarvam_client.text.translate(
        input=hindi_text,
        source_language_code="hi-IN",
        target_language_code="en-IN",
        speaker_gender="Male"
    )
    
    print(f"🔤 English: {translation.translated_text}")
    return translation.translated_text

def translate_to_hindi(english_text):
    """Translate English to Hindi using Sarvam AI"""
    print("🔄 Translating to Hindi...")
    
    translation = sarvam_client.text.translate(
        input=english_text,
        source_language_code="en-IN",
        target_language_code="hi-IN",
        speaker_gender="Male"
    )
    
    print(f"🔤 Hindi Response: {translation.translated_text}")
    return translation.translated_text

def text_to_speech_sarvam(text):
    """Convert Hindi text to speech using Sarvam AI - OPTIMIZED"""
    print("🔊 Generating audio with Sarvam AI...")
    
    audio_resp = sarvam_client.text_to_speech.convert(
        text=text,
        target_language_code="hi-IN",
        speaker="anushka",  # Options: "anushka", "meera", "arvind"
        model="bulbul:v2"
    )
    
    # Create temporary file
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)  # IMPORTANT on Windows
    
    # Write decoded audio
    with open(path, "wb") as f:
        f.write(b"".join(base64.b64decode(chunk) for chunk in audio_resp.audios))
    
    return path

def play_audio(file_path):
    """Play audio file"""
    print("🔊 Playing audio response...")
    
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

def process_voice_query(duration=5):
    """Process complete voice interaction pipeline"""
    
    print("\n" + "="*60)
    print("🎙️  VOICE INTERACTION STARTED")
    print("="*60 + "\n")
    
    total_start = time.time()
    timings = {}
    
    try:
        # 1. Record Audio
        record_start = time.time()
        audio_file = record_audio(duration)
        timings['Recording'] = time.time() - record_start
        
        # 2. Transcribe Hindi
        transcribe_start = time.time()
        hindi_text = transcribe_hindi(audio_file)
        timings['Transcription'] = time.time() - transcribe_start
        
        if not hindi_text.strip():
            print("❌ No speech detected. Please try again.")
            os.unlink(audio_file)
            return
        
        # 3. Translate to English
        translate_start = time.time()
        english_text = translate_to_english(hindi_text)
        timings['Translation (Hi→En)'] = time.time() - translate_start
        
        # 4. Get response from Groq
        groq_start = time.time()
        response = llm.invoke(english_text)
        english_response = response.content
        print(f"🤖 AI Response: {english_response}")
        timings['Groq Processing'] = time.time() - groq_start
        
        # 5. Translate response to Hindi
        back_translate_start = time.time()
        hindi_response = translate_to_hindi(english_response)
        timings['Translation (En→Hi)'] = time.time() - back_translate_start
        
        # 6. Text to Speech (Sarvam AI - FAST!)
        tts_start = time.time()
        audio_output = text_to_speech_sarvam(hindi_response)
        timings['Text-to-Speech (Sarvam)'] = time.time() - tts_start
        
        # 7. Play audio
        play_audio(audio_output)
        
        # Calculate total time
        total_time = time.time() - total_start
        
        # Display timing breakdown
        print("\n" + "="*60)
        print("⏱️  TIMING BREAKDOWN")
        print("="*60)
        for step, duration in timings.items():
            print(f"  {step:30s}: {duration:6.2f}s")
        print("-"*60)
        print(f"  {'TOTAL TIME':30s}: {total_time:6.2f}s")
        print("="*60 + "\n")
        
        # Calculate speedup from original gTTS
        old_tts_time = 3.86  # Your previous gTTS time
        new_tts_time = timings['Text-to-Speech (Sarvam)']
        speedup = old_tts_time - new_tts_time
        improvement_pct = (speedup / old_tts_time) * 100
        
        print(f"⚡ TTS Speedup: {speedup:.2f}s faster than gTTS ({improvement_pct:.1f}% improvement)")
        print(f"🚀 Total pipeline is now ~{speedup:.2f}s faster!\n")
        
        # Save to output file
        with open('output.txt', 'a', encoding='utf-8') as file:
            file.write(f"\n{'='*60}\n")
            file.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            file.write(f"Hindi Input: {hindi_text}\n")
            file.write(f"English Input: {english_text}\n")
            file.write(f"English Response: {english_response}\n")
            file.write(f"Hindi Response: {hindi_response}\n")
            file.write(f"Total Time: {total_time:.2f}s\n")
            file.write(f"TTS Time (Sarvam): {new_tts_time:.2f}s\n")
            file.write(f"Speedup vs gTTS: {speedup:.2f}s\n")
            file.write(f"{'='*60}\n")
        
        # Cleanup
        os.unlink(audio_file)
        os.unlink(audio_output)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

# Main loop
if __name__ == "__main__":
    # Clear output file
    with open('output.txt', 'w', encoding='utf-8') as file:
        file.write("HINDI VOICE CHATBOT LOG (SARVAM OPTIMIZED)\n")
        file.write("="*60 + "\n")
    
    print("🎙️  HINDI VOICE CHATBOT (SARVAM AI OPTIMIZED)")
    print("="*60)
    print("Features:")
    print("  ✅ Vosk Hindi Speech Recognition")
    print("  ✅ Sarvam AI Translation")
    print("  ✅ Groq LLaMA 3.3 70B Processing")
    print("  ✅ Sarvam AI Fast TTS (Bulbul v2)")
    print("  ✅ Full timing metrics")
    print("="*60)
    print("Commands:")
    print("  - Press ENTER to start voice recording")
    print("  - Type 'exit' to quit")
    print("="*60 + "\n")
    
    while True:
        user_input = input("Press ENTER to record (or type 'exit' to quit): ").strip().lower()
        
        if user_input == 'exit':
            print("\n👋 Goodbye!")
            break
        
        # Start voice interaction
        process_voice_query(duration=5)