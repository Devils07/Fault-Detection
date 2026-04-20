"""Canonical fault descriptions for the Tennessee Eastman Process.

Source: Downs & Vogel (1993), "A plant-wide industrial process control problem."
"""

FAULT_NAMES = {
    0:  "Normal operation",
    1:  "A/C feed ratio, B composition constant (step)",
    2:  "B composition, A/C ratio constant (step)",
    3:  "D feed temperature (step)",
    4:  "Reactor cooling water inlet temperature (step)",
    5:  "Condenser cooling water inlet temperature (step)",
    6:  "A feed loss (step)",
    7:  "C header pressure loss - reduced availability (step)",
    8:  "A, B, C feed composition (random variation)",
    9:  "D feed temperature (random variation)",
    10: "C feed temperature (random variation)",
    11: "Reactor cooling water inlet temperature (random variation)",
    12: "Condenser cooling water inlet temperature (random variation)",
    13: "Reaction kinetics (slow drift)",
    14: "Reactor cooling water valve (sticking)",
    15: "Condenser cooling water valve (sticking)",
    16: "Unknown",
    17: "Unknown",
    18: "Unknown",
    19: "Unknown",
    20: "Unknown",
}


# Short labels good for plot axes / tables
FAULT_SHORT = {
    0:  "Normal",
    **{i: f"Fault {i}" for i in range(1, 21)},
}


# Faults historically considered hard or near-impossible to detect (near-zero
# signal-to-noise change in sensors). Reported in most TEP literature.
HARD_FAULTS = {3, 9, 15}


def fault_name(fault_number: int, short: bool = False) -> str:
    """Return a human-readable fault name."""
    table = FAULT_SHORT if short else FAULT_NAMES
    return table.get(fault_number, f"Unknown (fault {fault_number})")
