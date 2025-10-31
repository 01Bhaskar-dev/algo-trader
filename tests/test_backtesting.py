"""
Tests for the backtesting module.
"""
import unittest
import pandas as pd
import numpy as np
from datetime import datetime
from src.backtesting.backtesting import BacktestEngine, BacktestConfig, BacktestResult
from src.backtesting.optimizer import StrategyOptimizer, OptimizationConfig, ParameterRange

class TestBacktestEngine(unittest.TestCase):
    """Test cases for the BacktestEngine class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock price data
        dates = pd.date_range(start='2023-01-01', periods=100)
        self.price_data = pd.DataFrame({
            'open': np.random.normal(100, 5, 100),
            'high': np.random.normal(105, 5, 100),
            'low': np.random.normal(95, 5, 100),
            'close': np.random.normal(100, 5, 100),
            'volume': np.random.normal(1000000, 200000, 100)
        }, index=dates)
        
        # Create backtest config
        self.config = BacktestConfig(
            symbol="TEST",
            initial_capital=10000,
            start_date=dates[0],
            end_date=dates[-1],
            commission=0.001
        )
        
        # Create backtest engine
        self.engine = BacktestEngine()
    
    def test_run_backtest(self):
        """Test running a backtest."""
        # Define a simple strategy function
        def simple_strategy(data):
            signals = pd.Series(index=data.index, data=0)
            # Buy signal when close > open
            signals[data['close'] > data['open']] = 1
            # Sell signal when close < open
            signals[data['close'] < data['open']] = -1
            return signals
        
        # Run backtest
        result = self.engine.run_backtest(
            strategy_func=simple_strategy,
            price_data=self.price_data,
            config=self.config
        )
        
        # Check result
        self.assertIsInstance(result, BacktestResult)
        self.assertEqual(result.symbol, "TEST")
        self.assertEqual(result.initial_capital, 10000)
        self.assertIsInstance(result.final_capital, float)
        self.assertIsInstance(result.total_return, float)
        self.assertIsInstance(result.trades, list)
        self.assertIsInstance(result.equity_curve, pd.Series)
    
    def test_calculate_metrics(self):
        """Test calculation of performance metrics."""
        # Create a mock equity curve
        dates = pd.date_range(start='2023-01-01', periods=100)
        equity_curve = pd.Series(
            np.random.normal(0.001, 0.01, 100).cumsum() + 1,
            index=dates
        ) * 10000
        
        # Calculate metrics
        metrics = self.engine.calculate_metrics(equity_curve)
        
        # Check metrics
        self.assertIsInstance(metrics, dict)
        self.assertIn('total_return', metrics)
        self.assertIn('annualized_return', metrics)
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('max_drawdown', metrics)
        self.assertIn('win_rate', metrics)

class TestStrategyOptimizer(unittest.TestCase):
    """Test cases for the StrategyOptimizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create mock price data
        dates = pd.date_range(start='2023-01-01', periods=200)
        self.price_data = pd.DataFrame({
            'open': np.random.normal(100, 5, 200),
            'high': np.random.normal(105, 5, 200),
            'low': np.random.normal(95, 5, 200),
            'close': np.random.normal(100, 5, 200),
            'volume': np.random.normal(1000000, 200000, 200)
        }, index=dates)
        
        # Split data into in-sample and out-of-sample
        self.in_sample_data = self.price_data.iloc[:150]
        self.out_sample_data = self.price_data.iloc[150:]
        
        # Create parameter ranges
        self.param_ranges = [
            ParameterRange(name="param1", min_value=1, max_value=5, step=1),
            ParameterRange(name="param2", min_value=10, max_value=20, step=5)
        ]
        
        # Create optimization config
        self.config = OptimizationConfig(
            symbol="TEST",
            initial_capital=10000,
            param_ranges=self.param_ranges,
            metric="sharpe_ratio",
            maximize=True
        )
        
        # Create optimizer
        self.optimizer = StrategyOptimizer()
    
    def test_grid_search(self):
        """Test grid search optimization."""
        # Define a simple strategy function with parameters
        def parameterized_strategy(data, param1, param2):
            signals = pd.Series(index=data.index, data=0)
            # Simple moving average crossover
            short_ma = data['close'].rolling(window=param1).mean()
            long_ma = data['close'].rolling(window=param2).mean()
            # Buy signal when short MA crosses above long MA
            signals[(short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))] = 1
            # Sell signal when short MA crosses below long MA
            signals[(short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))] = -1
            return signals
        
        # Run optimization
        result = self.optimizer.optimize(
            strategy_func=parameterized_strategy,
            price_data=self.in_sample_data,
            config=self.config
        )
        
        # Check result
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        
        # Check best result
        best_result = result[0]
        self.assertIsInstance(best_result, dict)
        self.assertIn('param1', best_result)
        self.assertIn('param2', best_result)
        self.assertIn('sharpe_ratio', best_result)
    
    def test_validate_parameters(self):
        """Test parameter validation on out-of-sample data."""
        # Define a simple strategy function with parameters
        def parameterized_strategy(data, param1, param2):
            signals = pd.Series(index=data.index, data=0)
            # Simple moving average crossover
            short_ma = data['close'].rolling(window=param1).mean()
            long_ma = data['close'].rolling(window=param2).mean()
            # Buy signal when short MA crosses above long MA
            signals[(short_ma > long_ma) & (short_ma.shift(1) <= long_ma.shift(1))] = 1
            # Sell signal when short MA crosses below long MA
            signals[(short_ma < long_ma) & (short_ma.shift(1) >= long_ma.shift(1))] = -1
            return signals
        
        # Run optimization
        result = self.optimizer.optimize(
            strategy_func=parameterized_strategy,
            price_data=self.in_sample_data,
            config=self.config
        )
        
        # Get best parameters
        best_params = {
            'param1': result[0]['param1'],
            'param2': result[0]['param2']
        }
        
        # Validate on out-of-sample data
        validation_result = self.optimizer.validate_parameters(
            strategy_func=parameterized_strategy,
            price_data=self.out_sample_data,
            params=best_params,
            initial_capital=10000
        )
        
        # Check validation result
        self.assertIsInstance(validation_result, dict)
        self.assertIn('sharpe_ratio', validation_result)
        self.assertIn('total_return', validation_result)
        self.assertIn('max_drawdown', validation_result)

if __name__ == '__main__':
    unittest.main()