from sarvamai import SarvamAI
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import time
import pyaudio
import wave
import tempfile
import pygame
import base64
import whisper

# Load environment variables
load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")

# Initialize services
print("🔄 Initializing services...")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.environ['GROQ_API_KEY'])
sarvam_client = SarvamAI(api_subscription_key=SARVAM_API_KEY)

# Load Whisper model (using 'base' for speed, can use 'small', 'medium', 'large' for accuracy)
print("🔄 Loading Whisper model...")
whisper_model = whisper.load_model("base")  # Options: tiny, base, small, medium, large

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

def transcribe_english_whisper(audio_path):
    """Transcribe English audio using Whisper"""
    print("📝 Transcribing English audio with Whisper...")
    
    # Transcribe using Whisper
    result = whisper_model.transcribe(audio_path, language="en")
    english_text = result["text"].strip()
    
    print(f"🎤 English: {english_text}")
    return english_text

def text_to_speech_english_sarvam(text):
    """Convert English text to speech using Sarvam AI"""
    print("🔊 Generating English audio with Sarvam AI...")
    
    audio_resp = sarvam_client.text_to_speech.convert(
        text=text,
        target_language_code="en-IN",
        speaker='anushka', 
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
        
        # 2. Transcribe English (Whisper)
        transcribe_start = time.time()
        english_text = transcribe_english_whisper(audio_file)
        timings['Speech-to-Text (Whisper)'] = time.time() - transcribe_start
        
        if not english_text.strip():
            print("❌ No speech detected. Please try again.")
            os.unlink(audio_file)
            return
        
        # 3. Get response from Groq
        groq_start = time.time()
        response = llm.invoke(english_text)
        english_response = response.content
        print(f"🤖 AI Response: {english_response}")
        timings['Groq Processing'] = time.time() - groq_start
        
        # 4. Text to Speech (Sarvam AI)
        tts_start = time.time()
        audio_output = text_to_speech_english_sarvam(english_response)
        timings['Text-to-Speech (Sarvam)'] = time.time() - tts_start
        
        # 5. Play audio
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
        
        # Save to output file
        with open('output.txt', 'a', encoding='utf-8') as file:
            file.write(f"\n{'='*60}\n")
            file.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            file.write(f"User Input: {english_text}\n")
            file.write(f"AI Response: {english_response}\n")
            file.write(f"Total Time: {total_time:.2f}s\n")
            file.write(f"STT Time: {timings['Speech-to-Text (Whisper)']:.2f}s\n")
            file.write(f"TTS Time: {timings['Text-to-Speech (Sarvam)']:.2f}s\n")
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
        file.write("ENGLISH VOICE CHATBOT LOG (WHISPER + SARVAM)\n")
        file.write("="*60 + "\n")
    
    print("🎙️  ENGLISH VOICE CHATBOT")
    print("="*60)
    print("Features:")
    print("  ✅ Whisper Speech Recognition (OpenAI)")
    print("  ✅ Groq LLaMA 3.3 70B Processing")
    print("  ✅ Sarvam AI TTS (Bulbul v2)")
    print("  ✅ Direct English - No Translation!")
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