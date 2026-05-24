import os
import time
import hashlib
import json
from preprocess import train_and_evaluate
from register_model import register_best_model


# ── Config ────────────────────────────────────────────────────────────────────

DATA_FOLDER   = "data"
PROCESSED_LOG = "processed_files.json"
POLL_INTERVAL = 10


# ── Hashing ───────────────────────────────────────────────────────────────────

def get_file_hash(filepath):
    """Return MD5 hash of file contents."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# ── File helpers ──────────────────────────────────────────────────────────────

def get_csv_files():
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        return []
    return sorted([
        os.path.join(DATA_FOLDER, f)
        for f in os.listdir(DATA_FOLDER)
        if f.endswith(".csv")
    ])


def load_processed():
    """Load processed log — returns dict of {hash: filename}."""
    if os.path.exists(PROCESSED_LOG):
        with open(PROCESSED_LOG) as f:
            return json.load(f)
    return {}


def mark_processed(csv_path, file_hash):
    """Save hash + filename so renamed files are still recognized."""
    processed = load_processed()
    processed[file_hash] = os.path.basename(csv_path)
    with open(PROCESSED_LOG, "w") as f:
        json.dump(processed, f, indent=2)


# ── Process new files then register best ──────────────────────────────────────

def process_new_files():
    all_files = get_csv_files()
    processed = load_processed()
    new_files  = []

    for csv_path in all_files:
        file_hash = get_file_hash(csv_path)
        filename  = os.path.basename(csv_path)

        if file_hash in processed:
            original_name = processed[file_hash]
            if original_name != filename:
                print(f"  [SKIP] '{filename}' is a renamed version of "
                      f"'{original_name}' — skipping.")
        else:
            new_files.append((csv_path, filename, file_hash))

    if not new_files:
        return

    success = 0
    failed  = 0

    for i, (csv_path, filename, file_hash) in enumerate(new_files, start=1):
        print(f"\n{'=' * 55}")
        print(f"  [{i}/{len(new_files)}] New file detected: {filename}")
        print(f"  Hash: {file_hash}")
        print(f"{'=' * 55}")

        if train_and_evaluate(csv_path, filename):
            print(f"\n[OK] {filename} complete.")
            mark_processed(csv_path, file_hash)
            success += 1
        else:
            print(f"\n[FAILED] {filename} had errors. Will retry next cycle.")
            failed += 1

    if success > 0:
        print(f"\n  {success} file(s) trained. Finding best model to register...")
        register_best_model()


# ── Watcher loop ──────────────────────────────────────────────────────────────

def run_watcher():
    print("=" * 55)
    print("  IoMT Anomaly Detection — Live File Watcher")
    print("=" * 55)
    print(f"  Watching folder : {os.path.abspath(DATA_FOLDER)}/")
    print(f"  Check interval  : every {POLL_INTERVAL} seconds")
    print(f"  Duplicate check : by file hash (rename-proof)")
    print("=" * 55)
    print()
    print("  Accepts ANY CSV — columns are auto-detected.")
    print("  Drop a CSV into the data/ folder at any time.")
    print("  Press Ctrl+C to stop.")
    print()

    process_new_files()

    already_shown_waiting = False

    while True:
        time.sleep(POLL_INTERVAL)
        all_files = get_csv_files()
        processed = load_processed()
        has_new   = any(
            get_file_hash(f) not in processed
            for f in all_files
        )

        if has_new:
            already_shown_waiting = False
            process_new_files()
        else:
            if not already_shown_waiting:
                print("  Waiting for new files in data/...  (Ctrl+C to stop)")
                already_shown_waiting = True


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        run_watcher()
    except KeyboardInterrupt:
        print("\n\n  Watcher stopped.")
        print("=" * 55)
