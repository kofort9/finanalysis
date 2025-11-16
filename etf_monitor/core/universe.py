from pathlib import Path
from typing import List, Dict, Optional
import yaml

from ..models import EtfConfig


def load_etf_configs(config_path: Path) -> List[EtfConfig]:
    """
    Load ETF configurations from YAML file.

    Args:
        config_path: Path to etfs.yml file

    Returns:
        List of EtfConfig objects
    """
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)

    etfs = []
    for etf_dict in data.get('etfs', []):
        etf = EtfConfig(**etf_dict)
        etfs.append(etf)

    return etfs


def get_all_etfs(config_path: Path) -> List[EtfConfig]:
    """Get all active ETFs from config."""
    all_etfs = load_etf_configs(config_path)
    return [etf for etf in all_etfs if etf.active]


def get_etfs_by_region(config_path: Path, region: str) -> List[EtfConfig]:
    """Get ETFs filtered by region."""
    all_etfs = get_all_etfs(config_path)
    return [etf for etf in all_etfs if etf.region == region]


def get_etfs_by_sector(config_path: Path, sector_group: str) -> List[EtfConfig]:
    """Get ETFs filtered by sector group."""
    all_etfs = get_all_etfs(config_path)
    return [etf for etf in all_etfs if etf.sector_group == sector_group]


def get_etfs_by_theme(config_path: Path, theme: str) -> List[EtfConfig]:
    """Get ETFs filtered by theme."""
    all_etfs = get_all_etfs(config_path)
    return [etf for etf in all_etfs if etf.theme == theme]


def get_etf_lookup(config_path: Path) -> Dict[str, EtfConfig]:
    """
    Get a dictionary mapping symbol to EtfConfig for quick lookup.

    Returns:
        Dict with symbol as key and EtfConfig as value
    """
    all_etfs = get_all_etfs(config_path)
    return {etf.symbol: etf for etf in all_etfs}


def get_all_themes(config_path: Path) -> List[str]:
    """Get all unique themes from the ETF universe."""
    all_etfs = get_all_etfs(config_path)
    themes = sorted(set(etf.theme for etf in all_etfs))
    return themes


def get_all_sectors(config_path: Path) -> List[str]:
    """Get all unique sector groups from the ETF universe."""
    all_etfs = get_all_etfs(config_path)
    sectors = sorted(set(etf.sector_group for etf in all_etfs))
    return sectors
