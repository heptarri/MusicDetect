import librosa
from config import SR

def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y
