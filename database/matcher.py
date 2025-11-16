from collections import defaultdict
from utils.similarity import cosine_sim

def match_fingerprint(query_hashes, db_data):
    index = db_data["index"]
    scores = defaultdict(int)

    for h, t in query_hashes:
        if h in index:
            for filename, _ in index[h]:
                scores[filename] += 1

    if not scores:
        return None  # 回退 MFCC

    max_score = max(scores.values())
    return sorted(
        [(f, s / max_score) for f, s in scores.items()],
        key=lambda x: x[1], reverse=True
    )

def match_mfcc(query_mfcc, db_data):
    meta = db_data["meta"]
    sims = [(f, cosine_sim(query_mfcc, info["mean_mfcc"])) for f, info in meta.items()]
    maxs = max(s for _, s in sims)

    return sorted(
        [(f, s / maxs if maxs > 0 else 0) for f, s in sims],
        key=lambda x: x[1], reverse=True
    )
