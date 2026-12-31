"""RecallParity Lite — measure whether multi-agent memory keeps what matters."""
from __future__ import annotations

from recallparity.adapters import (
    A2AHandoffAdapter,
    BUILTIN_COMPACTORS,
    LocalStoreAdapter,
    MemoryAdapter,
    PlainFileAdapter,
    SummaryChainAdapter,
    make_command_compactor,
    resolve_compactor,
)
from recallparity.core import (
    Canary,
    CanaryVerdict,
    ProbeEvidence,
    RunReport,
    SuiteSummary,
    get_preset_canaries,
    list_presets,
    load_canaries,
    save_canaries,
)
from recallparity.extract import (
    extract_canaries_from_file,
    extract_canaries_from_text,
)
from recallparity.prober import (
    BUILTIN_READERS,
    DeterministicProber,
    make_command_judge,
    make_command_reader,
)
from recallparity.reporters import render_json, render_markdown

__version__ = "1.0.0"
EDITION = "lite"

__all__ = [
    "__version__",
    "EDITION",
    "Canary",
    "CanaryVerdict",
    "ProbeEvidence",
    "SuiteSummary",
    "RunReport",
    "list_presets",
    "get_preset_canaries",
    "load_canaries",
    "save_canaries",
    "MemoryAdapter",
    "PlainFileAdapter",
    "SummaryChainAdapter",
    "A2AHandoffAdapter",
    "LocalStoreAdapter",
    "BUILTIN_COMPACTORS",
    "make_command_compactor",
    "resolve_compactor",
    "DeterministicProber",
    "BUILTIN_READERS",
    "make_command_reader",
    "make_command_judge",
    "render_json",
    "extract_canaries_from_text",
    "extract_canaries_from_file",
    "render_markdown",
]
