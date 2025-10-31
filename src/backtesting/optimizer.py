"""
Strategy Optimizer with Grid Search for Algorithmic Trading Platform
Optimizes strategy parameters using various optimization techniques
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, asdict
import itertools
import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import copy
import warnings
warnings.filterwarnings('ignore')

from .backtest_engine import BacktestEngine, BacktestConfig, BacktestResult
from ..strategies.base_strategy import BaseStrategy
from ..data.data_manager import DataManager
from ..utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class ParameterRange:
    """Parameter range for optimization"""
    name: str
    min_value: Union[int, float]
    max_value: Union[int, float]
    step: Union[int, float]
    param_type: str = 'float'  # 'int', 'float', 'bool'
    
    def get_values(self) -> List[Union[int, float, bool]]:
        """Generate all values in the range"""
        if self.param_type == 'bool':
            return [True, False]
        elif self.param_type == 'int':
            return list(range(int(self.min_value), int(self.max_value) + 1, int(self.step)))
        else:  # float
            values = []
            current = self.min_value
            while current <= self.max_value:
                values.append(round(current, 6))
                current += self.step
            return values

@dataclass
class OptimizationConfig:
    """Optimization configuration"""
    parameter_ranges: List[ParameterRange]
    optimization_metric: str = 'sharpe_ratio'  # Metric to optimize
    maximize: bool = True  # True to maximize, False to minimize
    max_workers: int = None  # Number of parallel workers
    validation_split: float = 0.3  # Fraction for out-of-sample validation
    min_trades: int = 10  # Minimum trades required for valid result
    
    def __post_init__(self):
        if self.max_workers is None:
            self.max_workers = min(mp.cpu_count(), 8)

@dataclass
class OptimizationResult:
    """Single optimization result"""
    parameters: Dict[str, Any]
    in_sample_result: BacktestResult
    out_of_sample_result: Optional[BacktestResult]
    optimization_score: float
    validation_score: Optional[float]
    is_valid: bool
    
    def to_dict(self) -> Dict:
        return {
            'parameters': self.parameters,
            'in_sample_metrics': {
                'total_return': self.in_sample_result.total_return,
                'sharpe_ratio': self.in_sample_result.sharpe_ratio,
                'max_drawdown': self.in_sample_result.max_drawdown,
                'win_rate': self.in_sample_result.win_rate,
                'total_trades': self.in_sample_result.total_trades
            },
            'out_of_sample_metrics': {
                'total_return': self.out_of_sample_result.total_return,
                'sharpe_ratio': self.out_of_sample_result.sharpe_ratio,
                'max_drawdown': self.out_of_sample_result.max_drawdown,
                'win_rate': self.out_of_sample_result.win_rate,
                'total_trades': self.out_of_sample_result.total_trades
            } if self.out_of_sample_result else None,
            'optimization_score': self.optimization_score,
            'validation_score': self.validation_score,
            'is_valid': self.is_valid
        }

class StrategyOptimizer:
    """Main strategy optimizer class"""
    
    def __init__(self, data_manager: DataManager):
        self.data_manager = data_manager
        self.backtest_engine = BacktestEngine(data_manager)
    
    def optimize_strategy(self, strategy_class: type, symbols: List[str],
                         backtest_config: BacktestConfig, 
                         optimization_config: OptimizationConfig) -> List[OptimizationResult]:
        """Optimize strategy parameters using grid search"""
        
        logger.info(f"Starting optimization for {strategy_class.__name__}")
        logger.info(f"Symbols: {symbols}")
        logger.info(f"Parameter ranges: {len(optimization_config.parameter_ranges)}")
        
        # Generate all parameter combinations
        param_combinations = self._generate_parameter_combinations(optimization_config.parameter_ranges)
        logger.info(f"Total combinations to test: {len(param_combinations)}")
        
        # Split data for validation
        in_sample_config, out_of_sample_config = self._split_data_for_validation(
            backtest_config, optimization_config.validation_split
        )
        
        # Prepare arguments for parallel processing
        optimization_args = []
        for i, params in enumerate(param_combinations):
            optimization_args.append({
                'strategy_class': strategy_class,
                'parameters': params,
                'symbols': symbols,
                'in_sample_config': in_sample_config,
                'out_of_sample_config': out_of_sample_config,
                'optimization_config': optimization_config,
                'combination_id': i
            })
        
        # Run optimization in parallel
        results = []
        completed = 0
        
        with ProcessPoolExecutor(max_workers=optimization_config.max_workers) as executor:
            # Submit all jobs
            future_to_args = {
                executor.submit(self._optimize_single_combination, args): args 
                for args in optimization_args
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_args):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                    
                    completed += 1
                    if completed % 10 == 0:
                        progress = (completed / len(param_combinations)) * 100
                        logger.info(f"Optimization progress: {progress:.1f}% ({completed}/{len(param_combinations)})")
                
                except Exception as e:
                    logger.error(f"Error in optimization: {e}")
        
        # Sort results by optimization score
        results.sort(key=lambda x: x.optimization_score, reverse=optimization_config.maximize)
        
        logger.info(f"Optimization completed. Valid results: {len([r for r in results if r.is_valid])}")
        
        return results
    
    def _generate_parameter_combinations(self, parameter_ranges: List[ParameterRange]) -> List[Dict[str, Any]]:
        """Generate all parameter combinations"""
        param_names = [pr.name for pr in parameter_ranges]
        param_values = [pr.get_values() for pr in parameter_ranges]
        
        combinations = []
        for combination in itertools.product(*param_values):
            param_dict = dict(zip(param_names, combination))
            combinations.append(param_dict)
        
        return combinations
    
    def _split_data_for_validation(self, config: BacktestConfig, 
                                  validation_split: float) -> Tuple[BacktestConfig, BacktestConfig]:
        """Split data into in-sample and out-of-sample periods"""
        total_days = (config.end_date - config.start_date).days
        in_sample_days = int(total_days * (1 - validation_split))
        
        split_date = config.start_date + timedelta(days=in_sample_days)
        
        in_sample_config = BacktestConfig(
            start_date=config.start_date,
            end_date=split_date,
            initial_capital=config.initial_capital,
            commission=config.commission,
            slippage=config.slippage,
            max_positions=config.max_positions,
            position_size=config.position_size,
            risk_free_rate=config.risk_free_rate,
            benchmark_symbol=config.benchmark_symbol
        )
        
        out_of_sample_config = BacktestConfig(
            start_date=split_date + timedelta(days=1),
            end_date=config.end_date,
            initial_capital=config.initial_capital,
            commission=config.commission,
            slippage=config.slippage,
            max_positions=config.max_positions,
            position_size=config.position_size,
            risk_free_rate=config.risk_free_rate,
            benchmark_symbol=config.benchmark_symbol
        )
        
        return in_sample_config, out_of_sample_config
    
    @staticmethod
    def _optimize_single_combination(args: Dict[str, Any]) -> Optional[OptimizationResult]:
        """Optimize a single parameter combination (for parallel processing)"""
        try:
            # Extract arguments
            strategy_class = args['strategy_class']
            parameters = args['parameters']
            symbols = args['symbols']
            in_sample_config = args['in_sample_config']
            out_of_sample_config = args['out_of_sample_config']
            optimization_config = args['optimization_config']
            
            # Create data manager for this process
            from ..data.data_manager import DataManager
            data_manager = DataManager({'database_path': 'data/market_data.db'})
            backtest_engine = BacktestEngine(data_manager)
            
            # Create strategy instance with parameters
            strategy = strategy_class()
            
            # Update strategy parameters
            for param_name, param_value in parameters.items():
                if hasattr(strategy.config, param_name):
                    setattr(strategy.config, param_name, param_value)
            
            # Run in-sample backtest
            in_sample_result = backtest_engine.run_backtest(
                strategy, symbols, in_sample_config
            )
            
            # Check if result is valid
            is_valid = in_sample_result.total_trades >= optimization_config.min_trades
            
            if not is_valid:
                return OptimizationResult(
                    parameters=parameters,
                    in_sample_result=in_sample_result,
                    out_of_sample_result=None,
                    optimization_score=float('-inf') if optimization_config.maximize else float('inf'),
                    validation_score=None,
                    is_valid=False
                )
            
            # Get optimization score
            optimization_score = getattr(in_sample_result, optimization_config.optimization_metric)
            
            # Run out-of-sample validation
            out_of_sample_result = None
            validation_score = None
            
            try:
                # Create new strategy instance for out-of-sample test
                validation_strategy = strategy_class()
                for param_name, param_value in parameters.items():
                    if hasattr(validation_strategy.config, param_name):
                        setattr(validation_strategy.config, param_name, param_value)
                
                out_of_sample_result = backtest_engine.run_backtest(
                    validation_strategy, symbols, out_of_sample_config
                )
                validation_score = getattr(out_of_sample_result, optimization_config.optimization_metric)
                
            except Exception as e:
                logger.warning(f"Out-of-sample validation failed: {e}")
            
            return OptimizationResult(
                parameters=parameters,
                in_sample_result=in_sample_result,
                out_of_sample_result=out_of_sample_result,
                optimization_score=optimization_score,
                validation_score=validation_score,
                is_valid=is_valid
            )
            
        except Exception as e:
            logger.error(f"Error optimizing combination {args.get('combination_id', 'unknown')}: {e}")
            return None
    
    def analyze_optimization_results(self, results: List[OptimizationResult]) -> Dict[str, Any]:
        """Analyze optimization results"""
        valid_results = [r for r in results if r.is_valid]
        
        if not valid_results:
            return {"error": "No valid results found"}
        
        # Best result
        best_result = valid_results[0]
        
        # Parameter sensitivity analysis
        param_sensitivity = {}
        if len(valid_results) > 1:
            # Get all parameter names
            param_names = list(valid_results[0].parameters.keys())
            
            for param_name in param_names:
                param_values = [r.parameters[param_name] for r in valid_results]
                scores = [r.optimization_score for r in valid_results]
                
                # Calculate correlation between parameter and score
                if len(set(param_values)) > 1:  # Only if parameter varies
                    correlation = np.corrcoef(param_values, scores)[0, 1]
                    param_sensitivity[param_name] = {
                        'correlation': correlation,
                        'best_value': best_result.parameters[param_name],
                        'value_range': [min(param_values), max(param_values)]
                    }
        
        # Robustness analysis
        top_10_percent = max(1, len(valid_results) // 10)
        top_results = valid_results[:top_10_percent]
        
        robustness_metrics = {
            'top_10_percent_count': len(top_results),
            'score_std': np.std([r.optimization_score for r in top_results]),
            'parameter_consistency': {}
        }
        
        # Check parameter consistency in top results
        for param_name in param_names:
            top_values = [r.parameters[param_name] for r in top_results]
            robustness_metrics['parameter_consistency'][param_name] = {
                'std': np.std(top_values),
                'range': [min(top_values), max(top_values)]
            }
        
        # Overfitting analysis
        overfitting_analysis = {}
        if best_result.out_of_sample_result:
            in_sample_score = best_result.optimization_score
            out_of_sample_score = best_result.validation_score
            
            overfitting_analysis = {
                'in_sample_score': in_sample_score,
                'out_of_sample_score': out_of_sample_score,
                'performance_degradation': (in_sample_score - out_of_sample_score) / in_sample_score if in_sample_score != 0 else 0,
                'is_overfitted': out_of_sample_score < in_sample_score * 0.7  # 30% degradation threshold
            }
        
        return {
            'total_combinations': len(results),
            'valid_combinations': len(valid_results),
            'best_parameters': best_result.parameters,
            'best_score': best_result.optimization_score,
            'parameter_sensitivity': param_sensitivity,
            'robustness_metrics': robustness_metrics,
            'overfitting_analysis': overfitting_analysis
        }
    
    def generate_optimization_report(self, results: List[OptimizationResult], 
                                   analysis: Dict[str, Any]) -> pd.DataFrame:
        """Generate optimization report"""
        valid_results = [r for r in results if r.is_valid]
        
        report_data = []
        for i, result in enumerate(valid_results[:20]):  # Top 20 results
            row = {
                'Rank': i + 1,
                'Score': f"{result.optimization_score:.4f}",
                'Validation Score': f"{result.validation_score:.4f}" if result.validation_score else "N/A",
                'Total Return': f"{result.in_sample_result.total_return:.2%}",
                'Sharpe Ratio': f"{result.in_sample_result.sharpe_ratio:.2f}",
                'Max Drawdown': f"{result.in_sample_result.max_drawdown:.2%}",
                'Win Rate': f"{result.in_sample_result.win_rate:.2%}",
                'Total Trades': result.in_sample_result.total_trades
            }
            
            # Add parameter values
            for param_name, param_value in result.parameters.items():
                row[f"Param_{param_name}"] = param_value
            
            report_data.append(row)
        
        return pd.DataFrame(report_data)
    
    def save_optimization_results(self, results: List[OptimizationResult], 
                                 analysis: Dict[str, Any], filepath: str):
        """Save optimization results to file"""
        data = {
            'analysis': analysis,
            'results': [r.to_dict() for r in results]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Optimization results saved to {filepath}")
    
    def load_optimization_results(self, filepath: str) -> Tuple[List[Dict], Dict[str, Any]]:
        """Load optimization results from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        return data['results'], data['analysis']

class WalkForwardOptimizer:
    """Walk-forward optimization for more robust parameter selection"""
    
    def __init__(self, data_manager: DataManager):
        self.data_manager = data_manager
        self.optimizer = StrategyOptimizer(data_manager)
    
    def walk_forward_optimize(self, strategy_class: type, symbols: List[str],
                            backtest_config: BacktestConfig,
                            optimization_config: OptimizationConfig,
                            window_months: int = 12,
                            step_months: int = 3) -> Dict[str, Any]:
        """Perform walk-forward optimization"""
        
        logger.info(f"Starting walk-forward optimization for {strategy_class.__name__}")
        logger.info(f"Window: {window_months} months, Step: {step_months} months")
        
        # Generate optimization windows
        windows = self._generate_optimization_windows(
            backtest_config.start_date, backtest_config.end_date,
            window_months, step_months
        )
        
        logger.info(f"Generated {len(windows)} optimization windows")
        
        all_results = []
        parameter_stability = {}
        
        for i, (opt_start, opt_end, test_start, test_end) in enumerate(windows):
            logger.info(f"Window {i+1}/{len(windows)}: Optimizing {opt_start} to {opt_end}")
            
            # Create optimization config for this window
            window_config = BacktestConfig(
                start_date=opt_start,
                end_date=opt_end,
                initial_capital=backtest_config.initial_capital,
                commission=backtest_config.commission,
                slippage=backtest_config.slippage,
                max_positions=backtest_config.max_positions,
                position_size=backtest_config.position_size,
                risk_free_rate=backtest_config.risk_free_rate,
                benchmark_symbol=backtest_config.benchmark_symbol
            )
            
            # Optimize for this window
            window_results = self.optimizer.optimize_strategy(
                strategy_class, symbols, window_config, optimization_config
            )
            
            if window_results and window_results[0].is_valid:
                best_params = window_results[0].parameters
                
                # Test on out-of-sample period
                test_config = BacktestConfig(
                    start_date=test_start,
                    end_date=test_end,
                    initial_capital=backtest_config.initial_capital,
                    commission=backtest_config.commission,
                    slippage=backtest_config.slippage,
                    max_positions=backtest_config.max_positions,
                    position_size=backtest_config.position_size,
                    risk_free_rate=backtest_config.risk_free_rate,
                    benchmark_symbol=backtest_config.benchmark_symbol
                )
                
                # Create strategy with best parameters
                test_strategy = strategy_class()
                for param_name, param_value in best_params.items():
                    if hasattr(test_strategy.config, param_name):
                        setattr(test_strategy.config, param_name, param_value)
                
                # Run test
                test_result = self.optimizer.backtest_engine.run_backtest(
                    test_strategy, symbols, test_config
                )
                
                window_result = {
                    'window_id': i,
                    'optimization_period': (opt_start, opt_end),
                    'test_period': (test_start, test_end),
                    'best_parameters': best_params,
                    'optimization_score': window_results[0].optimization_score,
                    'test_score': getattr(test_result, optimization_config.optimization_metric),
                    'test_result': test_result
                }
                
                all_results.append(window_result)
                
                # Track parameter stability
                for param_name, param_value in best_params.items():
                    if param_name not in parameter_stability:
                        parameter_stability[param_name] = []
                    parameter_stability[param_name].append(param_value)
        
        # Analyze parameter stability
        stability_analysis = {}
        for param_name, values in parameter_stability.items():
            stability_analysis[param_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': min(values),
                'max': max(values),
                'coefficient_of_variation': np.std(values) / np.mean(values) if np.mean(values) != 0 else float('inf')
            }
        
        # Calculate overall performance
        test_scores = [r['test_score'] for r in all_results]
        overall_performance = {
            'mean_test_score': np.mean(test_scores),
            'std_test_score': np.std(test_scores),
            'min_test_score': min(test_scores),
            'max_test_score': max(test_scores),
            'positive_periods': sum(1 for score in test_scores if score > 0),
            'total_periods': len(test_scores)
        }
        
        return {
            'window_results': all_results,
            'parameter_stability': stability_analysis,
            'overall_performance': overall_performance,
            'recommended_parameters': self._get_recommended_parameters(parameter_stability)
        }
    
    def _generate_optimization_windows(self, start_date: datetime, end_date: datetime,
                                     window_months: int, step_months: int) -> List[Tuple[datetime, datetime, datetime, datetime]]:
        """Generate optimization and test windows"""
        windows = []
        current_date = start_date
        
        while current_date < end_date:
            # Optimization window
            opt_start = current_date
            opt_end = opt_start + timedelta(days=window_months * 30)
            
            # Test window
            test_start = opt_end + timedelta(days=1)
            test_end = test_start + timedelta(days=step_months * 30)
            
            if test_end <= end_date:
                windows.append((opt_start, opt_end, test_start, test_end))
            
            current_date += timedelta(days=step_months * 30)
        
        return windows
    
    def _get_recommended_parameters(self, parameter_stability: Dict[str, List]) -> Dict[str, Any]:
        """Get recommended parameters based on stability analysis"""
        recommended = {}
        
        for param_name, values in parameter_stability.items():
            # Use median for robustness
            recommended[param_name] = np.median(values)
        
        return recommended