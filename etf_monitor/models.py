from dataclasses import dataclass
from typing import Literal


@dataclass
class EtfConfig:
    """Configuration for a single ETF."""
    symbol: str
    name: str
    region: Literal["US", "EU", "China", "EM", "Global"]
    sector_group: str      # e.g. "Tech", "CleanTech", "EM Broad"
    theme: str             # e.g. "China/EM Internet"
    currency: str = "USD"
    active: bool = True
