"""Conservative host budget selector; no allocation or change to safety reserves."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class HostAdmission:
    total_mib: int
    model_mib: int
    sidecar_mib: int
    min_available_mib: float
    reserve_mib: int


def choose_host_budget(samples, *, minimum_mib, maximum_mib, sidecar_mib=0,
                       reserve_mib=4900, quantum_mib=128):
    """Use exactly six recent stable physical RAM observations, rounded down.

    Callers must still check GPU, temperature, process state and continuous RAM.
    `reserve_mib` includes measured overhead above the runtime hard minimum.
    Do not use RAM snapshots taken while another inference job is active.
    """
    vals = (minimum_mib, maximum_mib, sidecar_mib, reserve_mib, quantum_mib)
    if any(type(n) is not int for n in vals) or not (0 <= sidecar_mib < minimum_mib <= maximum_mib and reserve_mib >= 4900 and quantum_mib > 0):
        raise ValueError('host budget bounds')
    s = tuple(samples)
    if len(s) != 6 or any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in s):
        raise ValueError('six finite physical samples required')
    available = min(s)
    total = min(maximum_mib, int((available - reserve_mib) // quantum_mib) * quantum_mib)
    if total < minimum_mib:
        if available < minimum_mib + reserve_mib:
            raise MemoryError('physical headroom insufficient')
        total = minimum_mib
    if total + reserve_mib > available:
        raise MemoryError('reserve not satisfied')
    return HostAdmission(total, total-sidecar_mib, sidecar_mib, available, reserve_mib)
