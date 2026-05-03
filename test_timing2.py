import time

# Test all 3 modes
from src.pipeline import create_pipeline

query = "We manufacture Portland Slag Cement"

for mode in ["faiss", "hybrid", "expand"]:
    if mode == "hybrid":
        p = create_pipeline(use_hybrid=True)
    elif mode == "expand":
        p = create_pipeline(use_expansion=True)
    else:
        p = create_pipeline()

    t = time.perf_counter()
    out = p.run(query)
    print(f"[{mode}] run time: {time.perf_counter()-t:.4f}s")