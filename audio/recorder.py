import sounddevice as sd
import soundfile as sf
from config import SR

def record_audio(sec=7, outfile="mic.wav"):
    print(f"🎙 正在录音 {sec} 秒...")
    audio = sd.rec(int(sec * SR), samplerate=SR, channels=1)
    sd.wait()
    audio = audio[:, 0]
    sf.write(outfile, audio, SR)
    print("📁 已保存：", outfile)
    return outfile
