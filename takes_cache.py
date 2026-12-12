"""On-disk cache of generated takes, so reruns can skip voice synthesis.

Layout: <cache_root>/<key>/take_NN.wav (one per take, the cleaned and loudness-matched take
before it is fitted to its slot) plus meta.json (per-take source and metrics). The key hashes
every input that affects generation; when any of them changes the key changes and the takes
are generated again. Selection-only options (verification, what to do with unverified
occurrences) are not part of the key, so changing them reuses the cached takes.
"""
import hashlib
import json
import os
import shutil

CACHE_VERSION = 1


def cache_key(params):
    """Hashes the generation parameters of one occurrence into a cache key.

    Input: JSON-serialisable dict of everything that affects generation.
    Output: 20-character hex string.
    """
    blob = json.dumps({"v": CACHE_VERSION, **params}, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def load(cache_root, key, num_takes):
    """Loads cached takes for a key.

    Inputs: cache root directory, key, expected number of takes.
    Output: (list of pydub AudioSegment, list of per-take info dicts with "source" and
    "metrics" (None when not computed)), or None when the entry is missing or incomplete.
    """
    d = os.path.join(cache_root, key)
    meta_path = os.path.join(d, "meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        from pydub import AudioSegment
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        info = meta.get("takes", [])
        if len(info) != num_takes:
            return None
        takes = [AudioSegment.from_file(os.path.join(d, t["file"])) for t in info]
    except Exception as e:
        print(f"  [Cache] unreadable entry {key}: {e}")
        return None
    return takes, info


def save(cache_root, key, takes, info):
    """Writes one occurrence's takes and their info to the cache (replacing any old entry).

    Inputs: cache root, key, list of pydub AudioSegment, list of per-take dicts (source,
    metrics, ...). The entry is written to a temporary directory and renamed, so an
    interrupted run never leaves a half-written entry. Output: the entry directory.
    """
    d = os.path.join(cache_root, key)
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    rows = []
    for j, (take, row) in enumerate(zip(takes, info)):
        name = f"take_{j + 1:02d}.wav"
        take.export(os.path.join(tmp, name), format="wav")
        rows.append({**row, "file": name})
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"version": CACHE_VERSION, "key": key, "takes": rows}, f, indent=1, default=float)
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    return d
