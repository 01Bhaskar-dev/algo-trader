"""
Data Management System for Algorithmic Trading Platform
Handles historical data collection, real-time feeds, and data storage optimization
"""

import os
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import asyncio
import aiohttp
import json
import time
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor
import yfinance as yf
from threading import Lock
import pickle
import gzip
import hashlib

from ..utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class MarketData:
    """Market data structure"""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    interval: str  # '1m', '5m', '15m', '1h', '1d'
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'MarketData':
        if isinstance(data['timestamp'], str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

@dataclass
class LiveTick:
    """Live tick data structure"""
    symbol: str
    timestamp: datetime
    ltp: float
    volume: int
    bid: float
    ask: float
    bid_qty: int
    ask_qty: int
    change: float
    change_percent: float

class DataCache:
    """High-performance in-memory data cache"""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.cache: Dict[str, List[MarketData]] = {}
        self.access_times: Dict[str, float] = {}
        self.lock = Lock()
    
    def get(self, key: str) -> Optional[List[MarketData]]:
        with self.lock:
            if key in self.cache:
                self.access_times[key] = time.time()
                return self.cache[key].copy()
            return None
    
    def put(self, key: str, data: List[MarketData]):
        with self.lock:
            if len(self.cache) >= self.max_size:
                self._evict_lru()
            
            self.cache[key] = data
            self.access_times[key] = time.time()
    
    def _evict_lru(self):
        """Evict least recently used item"""
        if not self.access_times:
            return
        
        lru_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        del self.cache[lru_key]
        del self.access_times[lru_key]
    
    def clear(self):
        with self.lock:
            self.cache.clear()
            self.access_times.clear()

class DatabaseManager:
    """SQLite database manager for historical data"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.ensure_directory()
        self.init_database()
    
    def ensure_directory(self):
        """Ensure database directory exists"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
    
    def init_database(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp DATETIME NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    interval TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, timestamp, interval)
                )
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_symbol_timestamp 
                ON market_data(symbol, timestamp)
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_symbol_interval_timestamp 
                ON market_data(symbol, interval, timestamp)
            """)
            
            # Table for live ticks
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp DATETIME NOT NULL,
                    ltp REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    bid REAL,
                    ask REAL,
                    bid_qty INTEGER,
                    ask_qty INTEGER,
                    change_val REAL,
                    change_percent REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_live_symbol_timestamp 
                ON live_ticks(symbol, timestamp)
            """)
    
    def insert_market_data(self, data: List[MarketData]) -> int:
        """Insert market data with conflict resolution"""
        if not data:
            return 0
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            inserted = 0
            
            for item in data:
                try:
                    cursor.execute("""
                        INSERT OR IGNORE INTO market_data 
                        (symbol, timestamp, open, high, low, close, volume, interval)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        item.symbol, item.timestamp, item.open, item.high,
                        item.low, item.close, item.volume, item.interval
                    ))
                    if cursor.rowcount > 0:
                        inserted += 1
                except Exception as e:
                    logger.error(f"Error inserting data for {item.symbol}: {e}")
            
            conn.commit()
            return inserted
    
    def get_market_data(self, symbol: str, start_date: datetime, 
                       end_date: datetime, interval: str = '1d') -> List[MarketData]:
        """Retrieve market data from database"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT symbol, timestamp, open, high, low, close, volume, interval
                FROM market_data
                WHERE symbol = ? AND timestamp BETWEEN ? AND ? AND interval = ?
                ORDER BY timestamp ASC
            """, (symbol, start_date, end_date, interval))
            
            results = []
            for row in cursor.fetchall():
                results.append(MarketData(
                    symbol=row[0],
                    timestamp=datetime.fromisoformat(row[1]),
                    open=row[2],
                    high=row[3],
                    low=row[4],
                    close=row[5],
                    volume=row[6],
                    interval=row[7]
                ))
            
            return results
    
    def insert_live_tick(self, tick: LiveTick):
        """Insert live tick data"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO live_ticks 
                (symbol, timestamp, ltp, volume, bid, ask, bid_qty, ask_qty, change_val, change_percent)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                tick.symbol, tick.timestamp, tick.ltp, tick.volume,
                tick.bid, tick.ask, tick.bid_qty, tick.ask_qty,
                tick.change, tick.change_percent
            ))
            conn.commit()
    
    def cleanup_old_data(self, days_to_keep: int = 30):
        """Clean up old live tick data"""
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM live_ticks WHERE timestamp < ?", (cutoff_date,))
            deleted = cursor.rowcount
            conn.commit()
            
            logger.info(f"Cleaned up {deleted} old live tick records")
            return deleted

class YFinanceProvider:
    """Yahoo Finance data provider"""
    
    def __init__(self):
        self.session = None
    
    def get_historical_data(self, symbol: str, start_date: datetime, 
                          end_date: datetime, interval: str = '1d') -> List[MarketData]:
        """Get historical data from Yahoo Finance"""
        try:
            # Convert NSE symbols to Yahoo Finance format
            yf_symbol = self._convert_symbol(symbol)
            
            # Map intervals
            yf_interval = self._map_interval(interval)
            
            ticker = yf.Ticker(yf_symbol)
            data = ticker.history(
                start=start_date.strftime('%Y-%m-%d'),
                end=end_date.strftime('%Y-%m-%d'),
                interval=yf_interval,
                auto_adjust=True,
                prepost=True
            )
            
            if data.empty:
                logger.warning(f"No data found for {symbol}")
                return []
            
            results = []
            for timestamp, row in data.iterrows():
                results.append(MarketData(
                    symbol=symbol,
                    timestamp=timestamp.to_pydatetime(),
                    open=float(row['Open']),
                    high=float(row['High']),
                    low=float(row['Low']),
                    close=float(row['Close']),
                    volume=int(row['Volume']) if not pd.isna(row['Volume']) else 0,
                    interval=interval
                ))
            
            logger.info(f"Retrieved {len(results)} records for {symbol}")
            return results
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return []
    
    def _convert_symbol(self, symbol: str) -> str:
        """Convert NSE symbol to Yahoo Finance format"""
        if symbol.endswith('.NS'):
            return symbol
        return f"{symbol}.NS"
    
    def _map_interval(self, interval: str) -> str:
        """Map internal interval to Yahoo Finance interval"""
        mapping = {
            '1m': '1m',
            '5m': '5m',
            '15m': '15m',
            '30m': '30m',
            '1h': '1h',
            '1d': '1d',
            '1w': '1wk',
            '1M': '1mo'
        }
        return mapping.get(interval, '1d')

class DataManager:
    """Main data management class"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.db_path = config.get('database_path', 'data/market_data.db')
        self.cache_size = config.get('cache_size', 10000)
        
        # Initialize components
        self.db = DatabaseManager(self.db_path)
        self.cache = DataCache(self.cache_size)
        self.yf_provider = YFinanceProvider()
        
        # Thread pool for async operations
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Data update tracking
        self.last_update: Dict[str, datetime] = {}
        self.update_lock = Lock()
        
        logger.info("DataManager initialized successfully")
    
    def get_historical_data(self, symbol: str, start_date: datetime, 
                          end_date: datetime, interval: str = '1d',
                          force_refresh: bool = False) -> pd.DataFrame:
        """Get historical data with caching"""
        cache_key = f"{symbol}_{interval}_{start_date.date()}_{end_date.date()}"
        
        # Check cache first
        if not force_refresh:
            cached_data = self.cache.get(cache_key)
            if cached_data:
                logger.debug(f"Cache hit for {cache_key}")
                return self._to_dataframe(cached_data)
        
        # Check database
        db_data = self.db.get_market_data(symbol, start_date, end_date, interval)
        
        # If we have recent data in DB, use it
        if db_data and not force_refresh:
            latest_db_date = max(d.timestamp for d in db_data)
            if (datetime.now() - latest_db_date).days < 1:
                self.cache.put(cache_key, db_data)
                return self._to_dataframe(db_data)
        
        # Fetch from external provider
        logger.info(f"Fetching fresh data for {symbol}")
        fresh_data = self.yf_provider.get_historical_data(
            symbol, start_date, end_date, interval
        )
        
        if fresh_data:
            # Store in database
            inserted = self.db.insert_market_data(fresh_data)
            logger.info(f"Inserted {inserted} new records for {symbol}")
            
            # Update cache
            self.cache.put(cache_key, fresh_data)
            
            # Update tracking
            with self.update_lock:
                self.last_update[symbol] = datetime.now()
            
            return self._to_dataframe(fresh_data)
        
        # Fallback to database data if available
        if db_data:
            logger.warning(f"Using stale data for {symbol}")
            return self._to_dataframe(db_data)
        
        # Return empty DataFrame if no data available
        logger.error(f"No data available for {symbol}")
        return pd.DataFrame()
    
    def get_latest_data(self, symbols: List[str], interval: str = '1d') -> Dict[str, pd.DataFrame]:
        """Get latest data for multiple symbols"""
        results = {}
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30)  # Last 30 days
        
        for symbol in symbols:
            try:
                data = self.get_historical_data(symbol, start_date, end_date, interval)
                if not data.empty:
                    results[symbol] = data
            except Exception as e:
                logger.error(f"Error getting data for {symbol}: {e}")
        
        return results
    
    def update_data_async(self, symbols: List[str], interval: str = '1d'):
        """Update data asynchronously"""
        def update_worker():
            end_date = datetime.now()
            start_date = end_date - timedelta(days=7)  # Last week
            
            for symbol in symbols:
                try:
                    self.get_historical_data(symbol, start_date, end_date, interval, force_refresh=True)
                except Exception as e:
                    logger.error(f"Error updating {symbol}: {e}")
        
        self.executor.submit(update_worker)
    
    def store_live_tick(self, tick: LiveTick):
        """Store live tick data"""
        try:
            self.db.insert_live_tick(tick)
        except Exception as e:
            logger.error(f"Error storing live tick: {e}")
    
    def get_data_quality_report(self, symbol: str, days: int = 30) -> Dict[str, Any]:
        """Generate data quality report"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        data = self.get_historical_data(symbol, start_date, end_date)
        
        if data.empty:
            return {"symbol": symbol, "status": "no_data"}
        
        # Calculate quality metrics
        total_days = (end_date - start_date).days
        actual_records = len(data)
        expected_records = total_days  # For daily data
        
        completeness = (actual_records / expected_records) * 100 if expected_records > 0 else 0
        
        # Check for gaps
        data_sorted = data.sort_values('timestamp')
        gaps = []
        for i in range(1, len(data_sorted)):
            prev_date = data_sorted.iloc[i-1]['timestamp']
            curr_date = data_sorted.iloc[i]['timestamp']
            gap_days = (curr_date - prev_date).days
            if gap_days > 1:
                gaps.append({
                    'start': prev_date,
                    'end': curr_date,
                    'days': gap_days
                })
        
        # Check for anomalies
        price_changes = data['close'].pct_change().abs()
        anomalies = price_changes[price_changes > 0.2].count()  # >20% changes
        
        return {
            "symbol": symbol,
            "period_days": days,
            "total_records": actual_records,
            "expected_records": expected_records,
            "completeness_percent": round(completeness, 2),
            "gaps_count": len(gaps),
            "gaps": gaps[:5],  # First 5 gaps
            "anomalies_count": anomalies,
            "latest_data": data.iloc[-1]['timestamp'] if not data.empty else None,
            "status": "good" if completeness > 95 and len(gaps) < 3 else "issues"
        }
    
    def _to_dataframe(self, data: List[MarketData]) -> pd.DataFrame:
        """Convert MarketData list to DataFrame"""
        if not data:
            return pd.DataFrame()
        
        df_data = []
        for item in data:
            df_data.append({
                'timestamp': item.timestamp,
                'open': item.open,
                'high': item.high,
                'low': item.low,
                'close': item.close,
                'volume': item.volume
            })
        
        df = pd.DataFrame(df_data)
        df.set_index('timestamp', inplace=True)
        return df
    
    def cleanup_cache(self):
        """Clear cache"""
        self.cache.clear()
        logger.info("Cache cleared")
    
    def cleanup_old_data(self, days_to_keep: int = 30):
        """Clean up old data"""
        return self.db.cleanup_old_data(days_to_keep)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.cache.lock:
            return {
                "cache_size": len(self.cache.cache),
                "max_size": self.cache.max_size,
                "utilization_percent": (len(self.cache.cache) / self.cache.max_size) * 100
            }
    
    def shutdown(self):
        """Shutdown data manager"""
        self.executor.shutdown(wait=True)
        logger.info("DataManager shutdown complete")