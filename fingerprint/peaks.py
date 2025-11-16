import numpy as np
import librosa
from scipy.ndimage import maximum_filter
from config import N_FFT, HOP, PEAK_NEIGHBOR

def generate_peaks(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    threshold = np.percentile(S_db, 85)
    S_db_th = np.where(S_db >= threshold, S_db, -999)

    neighborhood = maximum_filter(S_db_th, size=PEAK_NEIGHBOR)
    peaks_mask = (S_db_th == neighborhood) & (S_db_th > -900)

    freq_idx, time_idx = np.where(peaks_mask)
    return list(zip(freq_idx, time_idx))
