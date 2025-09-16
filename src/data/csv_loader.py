"""
CSV Data Loader Module
Handles loading and preprocessing of market data CSV files.
"""

import pandas as pd
from pathlib import Path
from typing import Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CSVLoader:
    """Handles loading and basic preprocessing of CSV market data."""
    
    def __init__(self):
        """Initialize the CSV loader."""
        pass
    
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load CSV file and perform basic preprocessing.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Preprocessed DataFrame with datetime index
            
        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If CSV file has invalid format or missing columns
            Exception: For other loading errors
        """
        try:
            logger.info(f"Loading CSV file: {file_path}")
            
            # Load CSV
            df = pd.read_csv(file_path)
            logger.info(f"Loaded {len(df)} rows from CSV")
            
            # Validate required columns first
            required_columns = ['open', 'high', 'low', 'close', 'volume', 'average', 'barCount']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Convert date column to datetime with error handling
            try:
                df['date'] = pd.to_datetime(df['date'], errors='coerce')
            except Exception as e:
                logger.error(f"Error parsing dates: {e}")
                raise ValueError(f"Invalid date format in CSV file: {e}")
            
            # Remove rows with invalid dates
            initial_rows = len(df)
            df = df.dropna(subset=['date'])
            if len(df) < initial_rows:
                logger.warning(f"Removed {initial_rows - len(df)} rows with invalid dates")
            
            # Set date as index
            df = df.set_index('date')
            
            # Sort by date to ensure chronological order
            df = df.sort_index()
            
            # Handle duplicate timestamps by keeping the last occurrence
            if df.index.duplicated().any():
                duplicate_count = df.index.duplicated().sum()
                logger.warning(f"Found {duplicate_count} duplicate timestamps, keeping last occurrence")
                df = df[~df.index.duplicated(keep='last')]
            
            # Validate data types
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'average']
            for col in numeric_columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    logger.warning(f"Converting {col} to numeric type")
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Validate barCount is integer
            df['barCount'] = pd.to_numeric(df['barCount'], errors='coerce').astype('Int64')
            
            # Remove any rows with NaN values
            initial_rows = len(df)
            df = df.dropna()
            if len(df) < initial_rows:
                logger.warning(f"Removed {initial_rows - len(df)} rows with missing data")
            
            # Validate data quality (but don't fail on warnings)
            validation_result = self.validate_data(df)
            if not validation_result:
                logger.warning("Data validation found issues, but continuing with processing")
            
            logger.info(f"Successfully loaded and processed {len(df)} rows")
            return df
            
        except FileNotFoundError:
            logger.error(f"CSV file not found: {file_path}")
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        except ValueError as e:
            logger.error(f"Value error loading CSV file: {e}")
            raise e
        except Exception as e:
            logger.error(f"Error loading CSV file: {e}")
            raise Exception(f"Error loading CSV file: {e}")
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate the loaded data for common issues.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if data is valid, False otherwise
        """
        logger.info("Validating data quality...")
        
        # Check for empty DataFrame
        if df.empty:
            logger.error("DataFrame is empty")
            return False
        
        # Check for negative prices
        price_columns = ['open', 'high', 'low', 'close']
        for col in price_columns:
            if (df[col] <= 0).any():
                logger.warning(f"Found non-positive values in {col}")
                return False
        
        # Check for negative volume
        if (df['volume'] < 0).any():
            logger.warning("Found negative volume values")
            return False
        
        # Check OHLC consistency
        ohlc_issues = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        )
        
        if ohlc_issues.any():
            logger.warning(f"Found {ohlc_issues.sum()} OHLC consistency issues")
            return False
        
        # Check for duplicate timestamps
        if df.index.duplicated().any():
            logger.warning(f"Found {df.index.duplicated().sum()} duplicate timestamps")
            return False
        
        logger.info("Data validation passed")
        return True
    
    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """
        Get summary information about the loaded data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with data summary
        """
        if df.empty:
            return {}
        
        return {
            'total_rows': len(df),
            'date_range': {
                'start': df.index.min().isoformat(),
                'end': df.index.max().isoformat()
            },
            'price_range': {
                'min': float(df['close'].min()),
                'max': float(df['close'].max()),
                'mean': float(df['close'].mean())
            },
            'volume_stats': {
                'total': float(df['volume'].sum()),
                'mean': float(df['volume'].mean()),
                'max': float(df['volume'].max())
            }
        }
