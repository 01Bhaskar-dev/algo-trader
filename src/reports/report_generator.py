"""
Report generation module for creating PDF/PNG reports of trading performance.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional, Union, Tuple
import logging
import fpdf
from fpdf import FPDF
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ReportType(Enum):
    """Types of reports that can be generated."""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    CUSTOM = "custom"

@dataclass
class ReportConfig:
    """Configuration for report generation."""
    report_type: ReportType
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    symbols: List[str] = None
    include_trades: bool = True
    include_performance: bool = True
    include_risk: bool = True
    include_charts: bool = True
    output_format: str = "pdf"  # "pdf" or "png"
    
    def __post_init__(self):
        if self.symbols is None:
            self.symbols = []
        
        # Set default dates based on report type
        now = datetime.now()
        if self.end_date is None:
            self.end_date = now
        
        if self.start_date is None:
            if self.report_type == ReportType.DAILY:
                self.start_date = now - timedelta(days=1)
            elif self.report_type == ReportType.WEEKLY:
                self.start_date = now - timedelta(days=7)
            elif self.report_type == ReportType.MONTHLY:
                self.start_date = now - timedelta(days=30)
            elif self.report_type == ReportType.QUARTERLY:
                self.start_date = now - timedelta(days=90)
            elif self.report_type == ReportType.YEARLY:
                self.start_date = now - timedelta(days=365)
            else:  # CUSTOM
                # Default to last 30 days if not specified
                self.start_date = now - timedelta(days=30)

class ReportGenerator:
    """Generator for PDF/PNG reports of trading performance."""
    
    def __init__(self, portfolio_manager=None, risk_manager=None, data_manager=None, strategy_manager=None):
        """Initialize the report generator."""
        self.portfolio_manager = portfolio_manager
        self.risk_manager = risk_manager
        self.data_manager = data_manager
        self.strategy_manager = strategy_manager
        self.reports_dir = os.path.join(os.getcwd(), 'reports')
        os.makedirs(self.reports_dir, exist_ok=True)
        
        # Set seaborn style for better looking charts
        sns.set(style="whitegrid")
    
    def generate_report(self, config: ReportConfig) -> str:
        """Generate a report based on the configuration."""
        logger.info(f"Generating {config.report_type.value} report from {config.start_date} to {config.end_date}")
        
        if config.output_format.lower() == "pdf":
            return self._generate_pdf_report(config)
        elif config.output_format.lower() == "png":
            return self._generate_png_report(config)
        else:
            raise ValueError(f"Unsupported output format: {config.output_format}")
    
    def _generate_pdf_report(self, config: ReportConfig) -> str:
        """Generate a PDF report."""
        # Create PDF
        pdf = FPDF()
        pdf.add_page()
        
        # Add title
        pdf.set_font("Arial", "B", 16)
        title = f"{config.report_type.value.capitalize()} Trading Report"
        pdf.cell(0, 10, title, 0, 1, "C")
        
        # Add date range
        pdf.set_font("Arial", "", 12)
        date_range = f"Period: {config.start_date.strftime('%Y-%m-%d')} to {config.end_date.strftime('%Y-%m-%d')}"
        pdf.cell(0, 10, date_range, 0, 1)
        
        # Add portfolio summary
        if self.portfolio_manager:
            self._add_portfolio_summary(pdf, config)
        
        # Add trade history
        if config.include_trades and self.portfolio_manager:
            self._add_trade_history(pdf, config)
        
        # Add performance metrics
        if config.include_performance and self.portfolio_manager:
            self._add_performance_metrics(pdf, config)
        
        # Add risk metrics
        if config.include_risk and self.risk_manager:
            self._add_risk_metrics(pdf, config)
        
        # Add charts
        if config.include_charts:
            self._add_charts(pdf, config)
        
        # Save the PDF
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(self.reports_dir, f"{config.report_type.value}_report_{timestamp}.pdf")
        pdf.output(file_path)
        
        logger.info(f"PDF report saved to {file_path}")
        
        return file_path
    
    def _generate_png_report(self, config: ReportConfig) -> str:
        """Generate PNG charts as a report."""
        # Create directory for PNG reports
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = os.path.join(self.reports_dir, f"{config.report_type.value}_report_{timestamp}")
        os.makedirs(report_dir, exist_ok=True)
        
        # Generate charts
        if config.include_charts:
            self._generate_png_charts(report_dir, config)
        
        # Generate summary text file
        summary_path = os.path.join(report_dir, "summary.txt")
        with open(summary_path, "w") as f:
            f.write(f"{config.report_type.value.capitalize()} Trading Report\n")
            f.write(f"Period: {config.start_date.strftime('%Y-%m-%d')} to {config.end_date.strftime('%Y-%m-%d')}\n\n")
            
            # Add portfolio summary
            if self.portfolio_manager:
                f.write("Portfolio Summary\n")
                f.write("----------------\n")
                # In a real implementation, you would get this data from the portfolio manager
                f.write("Total Value: $10,000\n")
                f.write("Cash: $5,000\n")
                f.write("Invested: $5,000\n")
                f.write("P&L: $1,000 (10%)\n\n")
            
            # Add performance metrics
            if config.include_performance and self.portfolio_manager:
                f.write("Performance Metrics\n")
                f.write("------------------\n")
                # In a real implementation, you would get this data from the portfolio manager
                f.write("Sharpe Ratio: 1.5\n")
                f.write("Sortino Ratio: 2.0\n")
                f.write("Max Drawdown: -5%\n")
                f.write("Win Rate: 65%\n\n")
            
            # Add risk metrics
            if config.include_risk and self.risk_manager:
                f.write("Risk Metrics\n")
                f.write("------------\n")
                # In a real implementation, you would get this data from the risk manager
                f.write("Value at Risk (95%): $500\n")
                f.write("Expected Shortfall: $600\n")
                f.write("Beta: 0.8\n")
                f.write("Correlation with Market: 0.7\n")
        
        logger.info(f"PNG report saved to {report_dir}")
        
        return report_dir
    
    def _add_portfolio_summary(self, pdf: FPDF, config: ReportConfig) -> None:
        """Add portfolio summary to the PDF."""
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Portfolio Summary", 0, 1)
        
        pdf.set_font("Arial", "", 12)
        
        # In a real implementation, you would get this data from the portfolio manager
        # For now, we'll use mock data
        total_value = 10000
        cash = 5000
        invested = 5000
        pnl = 1000
        pnl_percent = 10
        
        pdf.cell(0, 8, f"Total Value: ${total_value:,.2f}", 0, 1)
        pdf.cell(0, 8, f"Cash: ${cash:,.2f}", 0, 1)
        pdf.cell(0, 8, f"Invested: ${invested:,.2f}", 0, 1)
        pdf.cell(0, 8, f"P&L: ${pnl:,.2f} ({pnl_percent}%)", 0, 1)
        
        pdf.ln(5)
    
    def _add_trade_history(self, pdf: FPDF, config: ReportConfig) -> None:
        """Add trade history to the PDF."""
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Trade History", 0, 1)
        
        # In a real implementation, you would get this data from the portfolio manager
        # For now, we'll use mock data
        trades = [
            {"date": "2023-01-01", "symbol": "AAPL", "type": "BUY", "quantity": 10, "price": 150, "value": 1500},
            {"date": "2023-01-05", "symbol": "AAPL", "type": "SELL", "quantity": 5, "price": 160, "value": 800},
            {"date": "2023-01-10", "symbol": "MSFT", "type": "BUY", "quantity": 5, "price": 250, "value": 1250},
            {"date": "2023-01-15", "symbol": "GOOGL", "type": "BUY", "quantity": 2, "price": 2000, "value": 4000},
        ]
        
        # Add table header
        pdf.set_font("Arial", "B", 12)
        pdf.cell(30, 10, "Date", 1)
        pdf.cell(30, 10, "Symbol", 1)
        pdf.cell(30, 10, "Type", 1)
        pdf.cell(30, 10, "Quantity", 1)
        pdf.cell(30, 10, "Price", 1)
        pdf.cell(30, 10, "Value", 1)
        pdf.ln()
        
        # Add table rows
        pdf.set_font("Arial", "", 12)
        for trade in trades:
            pdf.cell(30, 10, trade["date"], 1)
            pdf.cell(30, 10, trade["symbol"], 1)
            pdf.cell(30, 10, trade["type"], 1)
            pdf.cell(30, 10, str(trade["quantity"]), 1)
            pdf.cell(30, 10, f"${trade['price']:.2f}", 1)
            pdf.cell(30, 10, f"${trade['value']:.2f}", 1)
            pdf.ln()
        
        pdf.ln(5)
    
    def _add_performance_metrics(self, pdf: FPDF, config: ReportConfig) -> None:
        """Add performance metrics to the PDF."""
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Performance Metrics", 0, 1)
        
        pdf.set_font("Arial", "", 12)
        
        # In a real implementation, you would get this data from the portfolio manager
        # For now, we'll use mock data
        metrics = {
            "Sharpe Ratio": 1.5,
            "Sortino Ratio": 2.0,
            "Max Drawdown": "-5%",
            "Win Rate": "65%",
            "CAGR": "12%",
            "Calmar Ratio": 2.4,
            "Volatility": "8%",
            "Beta": 0.8,
            "Alpha": "4%"
        }
        
        for metric, value in metrics.items():
            pdf.cell(0, 8, f"{metric}: {value}", 0, 1)
        
        pdf.ln(5)
    
    def _add_risk_metrics(self, pdf: FPDF, config: ReportConfig) -> None:
        """Add risk metrics to the PDF."""
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Risk Metrics", 0, 1)
        
        pdf.set_font("Arial", "", 12)
        
        # In a real implementation, you would get this data from the risk manager
        # For now, we'll use mock data
        metrics = {
            "Value at Risk (95%)": "$500",
            "Expected Shortfall": "$600",
            "Beta": 0.8,
            "Correlation with Market": 0.7,
            "Leverage": "1.2x",
            "Concentration Risk": "Medium",
            "Liquidity Risk": "Low",
            "Volatility": "8%"
        }
        
        for metric, value in metrics.items():
            pdf.cell(0, 8, f"{metric}: {value}", 0, 1)
        
        pdf.ln(5)
    
    def _add_charts(self, pdf: FPDF, config: ReportConfig) -> None:
        """Add charts to the PDF."""
        # In a real implementation, you would generate these charts using matplotlib
        # and save them as temporary files, then add them to the PDF
        
        # For now, we'll just add placeholders
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Charts", 0, 1)
        
        pdf.set_font("Arial", "", 12)
        pdf.cell(0, 8, "Portfolio Value Over Time", 0, 1)
        pdf.cell(0, 8, "Daily Returns", 0, 1)
        pdf.cell(0, 8, "Drawdown", 0, 1)
        pdf.cell(0, 8, "Asset Allocation", 0, 1)
    
    def _generate_png_charts(self, report_dir: str, config: ReportConfig) -> None:
        """Generate PNG charts for the report."""
        # Portfolio Value Over Time
        plt.figure(figsize=(10, 6))
        
        # Mock data
        dates = pd.date_range(start=config.start_date, end=config.end_date)
        portfolio_values = 10000 + np.cumsum(np.random.normal(0.001, 0.02, len(dates))) * 10000
        
        plt.plot(dates, portfolio_values)
        plt.title("Portfolio Value Over Time")
        plt.xlabel("Date")
        plt.ylabel("Value ($)")
        plt.grid(True)
        plt.savefig(os.path.join(report_dir, "portfolio_value.png"))
        plt.close()
        
        # Daily Returns
        plt.figure(figsize=(10, 6))
        
        # Calculate daily returns
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        plt.bar(dates[1:], daily_returns)
        plt.title("Daily Returns")
        plt.xlabel("Date")
        plt.ylabel("Return (%)")
        plt.grid(True)
        plt.savefig(os.path.join(report_dir, "daily_returns.png"))
        plt.close()
        
        # Drawdown
        plt.figure(figsize=(10, 6))
        
        # Calculate drawdown
        rolling_max = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - rolling_max) / rolling_max
        
        plt.plot(dates, drawdown)
        plt.title("Drawdown")
        plt.xlabel("Date")
        plt.ylabel("Drawdown (%)")
        plt.grid(True)
        plt.savefig(os.path.join(report_dir, "drawdown.png"))
        plt.close()
        
        # Asset Allocation
        plt.figure(figsize=(10, 6))
        
        # Mock data
        assets = ["Stocks", "Bonds", "Cash", "Commodities"]
        allocations = [50, 20, 20, 10]
        
        plt.pie(allocations, labels=assets, autopct="%1.1f%%")
        plt.title("Asset Allocation")
        plt.savefig(os.path.join(report_dir, "asset_allocation.png"))
        plt.close()
    
    def generate_performance_report(self, symbol: str, start_date: datetime, end_date: datetime) -> str:
        """Generate a performance report for a specific symbol."""
        config = ReportConfig(
            report_type=ReportType.CUSTOM,
            start_date=start_date,
            end_date=end_date,
            symbols=[symbol],
            include_trades=True,
            include_performance=True,
            include_risk=True,
            include_charts=True,
            output_format="pdf"
        )
        
        return self.generate_report(config)
    
    def generate_daily_report(self) -> str:
        """Generate a daily report."""
        config = ReportConfig(
            report_type=ReportType.DAILY,
            include_trades=True,
            include_performance=True,
            include_risk=True,
            include_charts=True,
            output_format="pdf"
        )
        
        return self.generate_report(config)
    
    def generate_weekly_report(self) -> str:
        """Generate a weekly report."""
        config = ReportConfig(
            report_type=ReportType.WEEKLY,
            include_trades=True,
            include_performance=True,
            include_risk=True,
            include_charts=True,
            output_format="pdf"
        )
        
        return self.generate_report(config)
    
    def generate_monthly_report(self) -> str:
        """Generate a monthly report."""
        config = ReportConfig(
            report_type=ReportType.MONTHLY,
            include_trades=True,
            include_performance=True,
            include_risk=True,
            include_charts=True,
            output_format="pdf"
        )
        
        return self.generate_report(config)
    
    def schedule_reports(self, daily: bool = False, weekly: bool = True, monthly: bool = True) -> None:
        """Schedule automatic report generation."""
        # In a real implementation, you would use a scheduler like APScheduler
        # For now, we'll just log the schedule
        logger.info(f"Scheduling reports: daily={daily}, weekly={weekly}, monthly={monthly}")
        
        if daily:
            logger.info("Daily reports scheduled for midnight")
        
        if weekly:
            logger.info("Weekly reports scheduled for Sunday midnight")
        
        if monthly:
            logger.info("Monthly reports scheduled for 1st day of month midnight")