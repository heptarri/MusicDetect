import os
from collections import defaultdict
from fingerprint.fingerprint import fingerprint_file
from config import AUDIO_DIR
from database.storage import save_db

def build_database():
    db_index = defaultdict(list)
    meta = {}

    files = sorted(
        f for f in os.listdir(AUDIO_DIR)
        if f.endswith((".mp3", ".wav", ".flac", ".m4a"))
    )

    print("📂 扫描音频库：", files)

    for file in files:
        full = os.path.join(AUDIO_DIR, file)
        hashes, mean_mfcc = fingerprint_file(full)

        for h, t in hashes:
            db_index[h].append((file, t))

        meta[file] = {"num_hashes": len(hashes), "mean_mfcc": mean_mfcc}

    data = {"index": dict(db_index), "meta": meta}
    save_db(data)
    print("✅ 数据库已构建")
    return data
