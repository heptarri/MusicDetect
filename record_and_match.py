import numpy as np
import librosa
from scipy.ndimage import maximum_filter
import sounddevice as sd
import soundfile as sf
import os
import pickle
from collections import defaultdict
from math import sqrt

SR = 22050                # 采样率
N_FFT = 4096              # FFT窗口
HOP = 512                 # 帧移
PEAK_NEIGHBOR = 20        # 峰值搜索邻域
FAN_VALUE = 5             # 哈希连接数量
MIN_HASH_TIME_DELTA = 5
MAX_HASH_TIME_DELTA = 50

DB_PATH = "shazam_db.pkl"
AUDIO_DIR = "data"    # 存放你的5个对比文件


# ----------------------------
# 1) 峰值检测（动态阈值，更稳）
# ----------------------------
def generate_peaks(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    # 动态阈值：保留高能量点（例如前 15%）
    perc = 85
    threshold = np.percentile(S_db.flatten(), perc)
    S_db_th = np.copy(S_db)
    S_db_th[S_db_th < threshold] = -999  # 低于阈值的点抑制

    # 局部最大值检测
    neighborhood = maximum_filter(S_db_th, size=PEAK_NEIGHBOR)
    peaks_mask = (S_db_th == neighborhood) & (S_db_th > -900)

    freq_idx, time_idx = np.where(peaks_mask)
    peaks = list(zip(freq_idx, time_idx))
    return peaks


# ----------------------------
# 2) 生成可复现的哈希键（字符串）
# ----------------------------
def generate_hashes(peaks):
    hashes = []
    peaks = sorted(peaks, key=lambda x: x[1])  # 按时间排序

    for i in range(len(peaks)):
        f1, t1 = peaks[i]

        # fan-out
        for j in range(1, FAN_VALUE + 1):
            if i + j < len(peaks):
                f2, t2 = peaks[i + j]
                dt = t2 - t1
                if MIN_HASH_TIME_DELTA <= dt <= MAX_HASH_TIME_DELTA:
                    key = f"{f1}|{f2}|{dt}"
                    hashes.append((key, t1))
    return hashes


# ----------------------------
# 3) 指纹文件（并返回调试信息）
# ----------------------------
def fingerprint_file(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    peaks = generate_peaks(y)
    hashes = generate_hashes(peaks)

    # 额外计算一个简化版的文件特征（用于回退）
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    mean_mfcc = np.mean(mfcc, axis=1)

    print(f"文件: {path} -> 峰值: {len(peaks)}, 哈希: {len(hashes)}")
    return hashes, mean_mfcc


# ----------------------------
# 4) 建库或加载库（存哈希索引 + 每文件 MFCC）
# ----------------------------
def build_database():
    db_index = defaultdict(list)   # key -> list of (filename, time)
    meta = {}  # filename -> dict{num_hashes, mean_mfcc}

    if not os.path.exists(AUDIO_DIR):
        raise FileNotFoundError(f"音频目录不存在: {AUDIO_DIR}")

    print("📂 扫描音频数据库...")
    files = sorted([f for f in os.listdir(AUDIO_DIR) if f.endswith((".mp3", ".wav", ".flac", ".m4a"))])
    if not files:
        raise FileNotFoundError(f"{AUDIO_DIR} 目录下没有音频文件")

    for file in files:
        full = os.path.join(AUDIO_DIR, file)
        print("→ 处理:", file)
        hashes, mean_mfcc = fingerprint_file(full)
        for h, t in hashes:
            db_index[h].append((file, t))
        meta[file] = {"num_hashes": len(hashes), "mean_mfcc": mean_mfcc}

    # 保存两份数据：index + meta
    data = {"index": dict(db_index), "meta": meta}
    pickle.dump(data, open(DB_PATH, "wb"))
    print("✅ 音频指纹数据库已保存：", DB_PATH)
    return data


def load_database():
    if not os.path.exists(DB_PATH):
        return build_database()
    data = pickle.load(open(DB_PATH, "rb"))
    # 安全检查
    if "index" not in data or "meta" not in data:
        return build_database()
    print(f"📦 已加载数据库：{len(data['meta'])} 个文件，{len(data['index'])} 个哈希键")
    return data


# ----------------------------
# 5) 匹配逻辑（若为空则回退 MFCC）
# ----------------------------
def match(hashes, db_data):
    index = db_data["index"]
    meta = db_data["meta"]
    scores = defaultdict(int)

    for h, t in hashes:
        if h in index:
            for filename, _ in index[h]:
                scores[filename] += 1

    # 若没有任何指纹命中，则回退到 MFCC 余弦相似度
    if not scores:
        print("⚠️ 指纹匹配未命中，使用 MFCC 回退相似度（余弦）")
        # hashes 参数此处用于传递 mean_mfcc 作为第二元素时（来自 fingerprint_file）
        # 但我们调用时会另外传 query_mfcc
        return None  # 表示需要回退

    max_score = max(scores.values())
    results = [(k, v / max_score) for k, v in scores.items()]
    return sorted(results, key=lambda x: x[1], reverse=True)


# ----------------------------
# 6) MFCC 余弦相似度回退
# ----------------------------
def cosine_sim(a, b):
    # a, b: 1D numpy
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def match_by_mfcc(query_mfcc, db_data):
    meta = db_data["meta"]
    sims = []
    for filename, info in meta.items():
        target_mfcc = info["mean_mfcc"]
        s = cosine_sim(query_mfcc, target_mfcc)
        sims.append((filename, s))
    # normalize to [0,1] relative to max
    maxs = max([s for _, s in sims]) if sims else 1.0
    results = [(f, s / maxs if maxs != 0 else 0.0) for f, s in sims]
    return sorted(results, key=lambda x: x[1], reverse=True)


# ----------------------------
# 7) 麦克风录音
# ----------------------------
def record_audio(sec=7):
    print(f"🎙 正在录音 {sec} 秒...")
    audio = sd.rec(int(sec * SR), samplerate=SR, channels=1)
    sd.wait()
    audio = audio[:, 0]
    sf.write("mic.wav", audio, SR)
    print("📁 已保存：mic.wav")
    return "mic.wav"


# ----------------------------
# 8) 主流程
# ----------------------------
def run_compare(audio_path=None, use_mic=False):
    db_data = load_database()

    if use_mic:
        audio_path = record_audio()

    if audio_path is None:
        raise ValueError("请提供 audio_path 或 use_mic=True")

    print("🎧 计算目标音频指纹...")
    hashes, query_mfcc = fingerprint_file(audio_path)

    print("🔎 指纹匹配中...")
    results = match(hashes, db_data)

    if results is None:
        # 回退 MFCC
        results = match_by_mfcc(query_mfcc, db_data)
        print("（使用 MFCC 回退结果）")

    print("\n=== 匹配结果（从高到低） ===")
    for file, score in results:
        print(f"{file}: 相似度 {score:.3f}")

    # 若你想要保证至少显示五个条目（即便为 0），可以解除下面注释：
    # all_files = sorted(list(db_data['meta'].keys()))
    # shown = set(f for f,_ in results)
    # for f in all_files:
    #     if f not in shown:
    #         print(f"{f}: 相似度 0.000")


# ----------------------------
# 9) 入口
# ----------------------------
if __name__ == "__main__":
    # 使用本地文件对比（示例）
    # run_compare("data/1.mp3")

    # 或者使用麦克风
    run_compare(use_mic=True)
