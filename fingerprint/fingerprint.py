import numpy as np
import librosa
from audio.loader import load_audio
from fingerprint.peaks import generate_peaks
from fingerprint.hashing import generate_hashes
from config import SR

def fingerprint_file(path):
    y = load_audio(path)

    peaks = generate_peaks(y)
    hashes = generate_hashes(peaks)

    # MFCC 用于回退匹配
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    mean_mfcc = np.mean(mfcc, axis=1)

    print(f"文件: {path} -> 峰值: {len(peaks)}, 哈希: {len(hashes)}")
    return hashes, mean_mfcc
