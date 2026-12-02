from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BATCH_DIR = PROJECT_ROOT / "FOR_PAPER" / "multimodal_embeddings" / "batches"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "multimodal_embeddings"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def merge_prefix(prefix: str, out_name: str):
    files = sorted(BATCH_DIR.glob(f"{prefix}_*.npy"))
    if not files:
        print(f"[skip] no files for {prefix}")
        return

    arrs = [np.load(f) for f in files]
    merged = np.concatenate(arrs, axis=0)
    np.save(OUT_DIR / out_name, merged)
    print(f"[save] {out_name}: {merged.shape}")

merge_prefix("time_feat", "time_feat.npy")
merge_prefix("vision_feat", "vision_feat.npy")
merge_prefix("text_feat", "text_feat.npy")
