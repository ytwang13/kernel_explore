import sys
from pathlib import Path

LAYER_BENCH_DIR = Path(__file__).resolve().parents[1]
if str(LAYER_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(LAYER_BENCH_DIR))

from benchmark_triton_int8_layer import main


if __name__ == "__main__":
    main()
