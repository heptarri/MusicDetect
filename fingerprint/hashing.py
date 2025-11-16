from config import FAN_VALUE, MIN_HASH_TIME_DELTA, MAX_HASH_TIME_DELTA

def generate_hashes(peaks):
    peaks = sorted(peaks, key=lambda x: x[1])
    hashes = []

    for i in range(len(peaks)):
        f1, t1 = peaks[i]

        for j in range(1, FAN_VALUE + 1):
            if i + j < len(peaks):
                f2, t2 = peaks[i + j]
                dt = t2 - t1
                if MIN_HASH_TIME_DELTA <= dt <= MAX_HASH_TIME_DELTA:
                    key = f"{f1}|{f2}|{dt}"
                    hashes.append((key, t1))
    return hashes
