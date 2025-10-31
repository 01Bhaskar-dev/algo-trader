"""
Tests for the risk management module.
"""
import unittest
import pandas as pd
import numpy as np
from datetime import datetime
from src.risk.risk_manager import (
    RiskManager, RiskLimits, RiskMetrics, RiskLevel,
    PositionSizer, CorrelationAnalyzer
)

class TestRiskManager(unittest.TestCase):
    """Test cases for the RiskManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.risk_limits = RiskLimits(
            max_position_size=0.05,
            max_portfolio_var=0.02,
            max_drawdown=0.15,
            max_leverage=2.0,
            max_concentration=0.2,
            min_liquidity=0.5,
            max_correlation=0.7
        )
        
        self.risk_manager = RiskManager(risk_limits=self.risk_limits)
    
    def test_calculate_position_size(self):
        """Test position size calculation."""
        # Test with Kelly Criterion
        position_size = self.risk_manager.calculate_position_size(
            symbol="AAPL",
            price=150.0,
            volatility=0.2,
            win_rate=0.6,
            win_loss_ratio=2.0,
            method="kelly"
        )
        self.assertIsInstance(position_size, float)
        self.assertLessEqual(position_size, self.risk_limits.max_position_size)
        
        # Test with fixed fractional
        position_size = self.risk_manager.calculate_position_size(
            symbol="AAPL",
            price=150.0,
            risk_per_trade=0.01,
            method="fixed"
        )
        self.assertIsInstance(position_size, float)
        self.assertLessEqual(position_size, self.risk_limits.max_position_size)
    
    def test_check_risk_limits(self):
        """Test risk limits checking."""
        # Create mock risk metrics
        risk_metrics = RiskMetrics(
            portfolio_var=0.015,
            max_drawdown=0.1,
            current_leverage=1.5,
            max_concentration=0.15,
            liquidity_ratio=0.7,
            max_correlation=0.6
        )
        
        # Test within limits
        risk_level = self.risk_manager.check_risk_limits(risk_metrics)
        self.assertEqual(risk_level, RiskLevel.LOW)
        
        # Test exceeding one limit
        risk_metrics.portfolio_var = 0.025
        risk_level = self.risk_manager.check_risk_limits(risk_metrics)
        self.assertEqual(risk_level, RiskLevel.MEDIUM)
        
        # Test exceeding multiple limits
        risk_metrics.max_drawdown = 0.2
        risk_metrics.current_leverage = 2.5
        risk_level = self.risk_manager.check_risk_limits(risk_metrics)
        self.assertEqual(risk_level, RiskLevel.HIGH)

class TestPositionSizer(unittest.TestCase):
    """Test cases for the PositionSizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.position_sizer = PositionSizer()
        self.portfolio_value = 100000.0
    
    def test_kelly_criterion(self):
        """Test Kelly Criterion position sizing."""
        position_size = self.position_sizer.kelly_criterion(
            win_rate=0.6,
            win_loss_ratio=2.0,
            portfolio_value=self.portfolio_value,
            max_position_size=0.05
        )
        self.assertIsInstance(position_size, float)
        self.assertLessEqual(position_size, 0.05 * self.portfolio_value)
        
        # Test with invalid win rate
        with self.assertRaises(ValueError):
            self.position_sizer.kelly_criterion(
                win_rate=1.2,  # Invalid win rate
                win_loss_ratio=2.0,
                portfolio_value=self.portfolio_value,
                max_position_size=0.05
            )
    
    def test_fixed_fractional(self):
        """Test fixed fractional position sizing."""
        position_size = self.position_sizer.fixed_fractional(
            risk_per_trade=0.01,
            stop_loss_percent=0.05,
            portfolio_value=self.portfolio_value
        )
        self.assertIsInstance(position_size, float)
        self.assertEqual(position_size, 0.01 * self.portfolio_value / 0.05)
    
    def test_volatility_adjusted(self):
        """Test volatility adjusted position sizing."""
        position_size = self.position_sizer.volatility_adjusted(
            volatility=0.2,
            risk_factor=1.0,
            portfolio_value=self.portfolio_value,
            max_position_size=0.05
        )
        self.assertIsInstance(position_size, float)
        expected_size = min(1.0 / 0.2, 0.05) * self.portfolio_value
        self.assertAlmostEqual(position_size, expected_size, delta=0.01)

class TestCorrelationAnalyzer(unittest.TestCase):
    """Test cases for the CorrelationAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.correlation_analyzer = CorrelationAnalyzer()
        
        # Create mock price data
        dates = pd.date_range(start='2023-01-01', periods=100)
        self.price_data = {
            'AAPL': pd.Series(np.random.normal(0, 1, 100).cumsum() + 100, index=dates),
            'MSFT': pd.Series(np.random.normal(0, 1, 100).cumsum() + 200, index=dates),
            'GOOGL': pd.Series(np.random.normal(0, 1, 100).cumsum() + 150, index=dates),
        }
    
    def test_calculate_correlation_matrix(self):
        """Test correlation matrix calculation."""
        corr_matrix = self.correlation_analyzer.calculate_correlation_matrix(self.price_data)
        self.assertIsInstance(corr_matrix, pd.DataFrame)
        self.assertEqual(corr_matrix.shape, (3, 3))
        
        # Check diagonal elements are 1
        for symbol in self.price_data.keys():
            self.assertEqual(corr_matrix.loc[symbol, symbol], 1.0)
    
    def test_get_highest_correlations(self):
        """Test getting highest correlations."""
        corr_matrix = self.correlation_analyzer.calculate_correlation_matrix(self.price_data)
        highest_corr = self.correlation_analyzer.get_highest_correlations(corr_matrix, threshold=0.0)
        
        self.assertIsInstance(highest_corr, list)
        # Should have 3 pairs for 3 symbols (excluding self-correlations)
        self.assertEqual(len(highest_corr), 3)
        
        # Each item should be a tuple of (symbol1, symbol2, correlation)
        for item in highest_corr:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 3)
            self.assertIsInstance(item[0], str)
            self.assertIsInstance(item[1], str)
            self.assertIsInstance(item[2], float)

if __name__ == '__main__':
    unittest.main()