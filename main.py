from audio.recorder import record_audio
from fingerprint.fingerprint import fingerprint_file
from database.storage import load_db
from database.builder import build_database
from database.matcher import match_fingerprint, match_mfcc

def run_compare(audio_path=None, use_mic=False):
    db_data = load_db() or build_database()

    if use_mic:
        audio_path = record_audio()

    hashes, query_mfcc = fingerprint_file(audio_path)

    print("🔎 进行指纹匹配...")
    results = match_fingerprint(hashes, db_data)

    if results is None:
        print("⚠️ 指纹无命中，使用 MFCC 回退")
        results = match_mfcc(query_mfcc, db_data)

    print("\n=== 匹配结果（从高到低） ===")
    for f, s in results:
        print(f"{f}: {s:.3f}")

if __name__ == "__main__":
    run_compare(use_mic=True)
