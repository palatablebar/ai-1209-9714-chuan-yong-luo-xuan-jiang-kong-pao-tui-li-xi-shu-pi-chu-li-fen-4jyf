"""Five-way numerical parity verifier and linear tracemalloc benchmark."""

from .contracts import (
    BenchMetrics,
    FiveWayParityReport,
    ParityModeResult,
)
from .service import (
    generate_synthetic_tunnel_runs,
    run_five_way_parity,
    run_linear_benchmark,
)

__all__ = [
    "BenchMetrics",
    "FiveWayParityReport",
    "ParityModeResult",
    "generate_synthetic_tunnel_runs",
    "run_five_way_parity",
    "run_linear_benchmark",
]
