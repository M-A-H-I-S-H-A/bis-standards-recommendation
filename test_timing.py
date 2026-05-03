import time

t0 = time.perf_counter()
from src.pipeline import create_pipeline
print(f'import time: {time.perf_counter()-t0:.4f}s')

t1 = time.perf_counter()
p = create_pipeline(use_hybrid=True)
print(f'load time: {time.perf_counter()-t1:.4f}s')

t2 = time.perf_counter()
out = p.run('We manufacture Portland Slag Cement')
print(f'run time: {time.perf_counter()-t2:.4f}s')
print(f'total: {time.perf_counter()-t0:.4f}s')