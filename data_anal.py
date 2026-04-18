#!/usr/bin/env python3
"""
Telegram Bot for NPL Portfolio Analytics (Bell Integrator)
Compatible with Python 3.13 and Aiogram 3.10+
Uses modern async patterns, BufferedInputFile, and DefaultBotProperties.
"""

import asyncio
import logging
import io
import tempfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from numpy_financial import irr, npv
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from aiogram import Bot, Dispatcher, types
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BufferedInputFile, Message
from aiogram.filters import Command

# -----------------------------------------------------------------------------
# Logging setup
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
BOT_TOKEN = "***************"  # Replace with actual token

# -----------------------------------------------------------------------------
# 1. Portfolio Valuation Class (IRR, ROI, NPV)
# -----------------------------------------------------------------------------
class PortfolioValuation:
    """Calculate IRR, ROI, NPV from purchase price and monthly collections."""

    def __init__(self, purchase_price: float, cash_flows: pd.Series, discount_rate: float = 0.10):
        self.purchase_price = -abs(purchase_price)
        self.cash_flows = cash_flows
        self.discount_rate = discount_rate

    def _build_cash_flow_series(self) -> np.ndarray:
        return np.concatenate(([self.purchase_price], self.cash_flows.values))

    def calculate_irr(self) -> float:
        cf = self._build_cash_flow_series()
        period_irr = irr(cf)
        if np.isnan(period_irr):
            raise ValueError("IRR could not be computed – check cash flow signs")
        return period_irr

    def calculate_roi(self) -> float:
        total_collected = self.cash_flows.sum()
        return (total_collected + self.purchase_price) / abs(self.purchase_price)

    def calculate_npv(self) -> float:
        periods_per_year = 12
        periodic_rate = (1 + self.discount_rate) ** (1 / periods_per_year) - 1
        npv_val = -abs(self.purchase_price)
        for t, cf_t in enumerate(self.cash_flows.values, start=1):
            npv_val += cf_t / ((1 + periodic_rate) ** t)
        return npv_val

    def get_summary(self) -> dict:
        return {
            "IRR (monthly)": self.calculate_irr(),
            "ROI": self.calculate_roi(),
            "NPV": self.calculate_npv(),
            "Total Collections": self.cash_flows.sum(),
            "Purchase Price": -self.purchase_price
        }

# -----------------------------------------------------------------------------
# 2. Data Cleaning & Merging (DebtFileProcessor)
# -----------------------------------------------------------------------------
class DebtFileProcessor:
    """Clean and merge messy Excel/CSV files."""

    COLUMN_MAPPING = {
        'debtor_id': 'debtor_id', 'debt_id': 'debt_id',
        'outstanding_balance': 'balance', 'balance_due': 'balance',
        'remaining_balance': 'balance', 'last_payment_date': 'last_payment_dt',
        'payment_date': 'last_payment_dt', 'debtor_name': 'debtor_name',
        'full_name': 'debtor_name', 'portfolio_segment': 'segment',
        'segment_code': 'segment'
    }
    REQUIRED_COLUMNS = ['debtor_id', 'debt_id', 'balance', 'segment']

    def __init__(self, date_columns=None):
        self.date_columns = date_columns or ['last_payment_dt']

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = df.columns.str.lower().str.strip()
        rename_dict = {col: self.COLUMN_MAPPING[col] for col in df.columns if col in self.COLUMN_MAPPING}
        df.rename(columns=rename_dict, inplace=True)
        return df

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df.dropna(subset=['debtor_id', 'debt_id'], how='any', inplace=True)
        if 'balance' in df.columns:
            df['balance'] = pd.to_numeric(df['balance'], errors='coerce').fillna(0)
        for col in self.date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        if 'segment' in df.columns:
            df['segment'] = df['segment'].fillna('Unknown').astype(str)
        key_cols = [c for c in ['debtor_id', 'debt_id', 'balance'] if c in df.columns]
        df.drop_duplicates(subset=key_cols, keep='first', inplace=True)
        return df

    def process_single_file(self, file_bytes: bytes, filename: str) -> pd.DataFrame:
        """Read a single file from bytes, clean it, return DataFrame."""
        ext = Path(filename).suffix.lower()
        if ext == '.csv':
            df = pd.read_csv(io.BytesIO(file_bytes), low_memory=False)
        elif ext in ['.xlsx', '.xls']:
            df = pd.read_excel(io.BytesIO(file_bytes), engine='openpyxl')
        else:
            raise ValueError("Unsupported file format. Use .csv or .xlsx")

        df = self._standardize_columns(df)
        df = self._clean_data(df)
        df['source_file'] = filename

        for col in self.REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df

# -----------------------------------------------------------------------------
# 3. SQL Simulation using Pandas (Recovery Stages & Rates)
# -----------------------------------------------------------------------------
def simulate_sql_analysis(df: pd.DataFrame) -> dict:
    """
    Simulate complex SQL with CTEs and window functions.
    Returns a dict with recovery_rate_per_segment and summary text.
    """
    if 'stage' not in df.columns:
        df['stage'] = pd.cut(df['balance'], bins=3, labels=['Default', 'LegalAction', 'RecoveryClosed'])

    if 'stage_date' not in df.columns:
        df['stage_date'] = pd.date_range(start='2023-01-01', periods=len(df), freq='D')

    df = df.sort_values(['debt_id', 'stage_date'])
    df['next_stage'] = df.groupby('debt_id')['stage'].shift(-1)
    df['next_stage_date'] = df.groupby('debt_id')['stage_date'].shift(-1)
    df['days_to_next'] = (df['next_stage_date'] - df['stage_date']).dt.days

    if 'amount_recovered' not in df.columns:
        df['amount_recovered'] = df['balance'] * np.random.uniform(0.1, 0.5, len(df))

    recovery_summary = df.groupby(['debt_id', 'segment']).agg(
        total_recovered=('amount_recovered', 'sum'),
        last_activity=('stage_date', 'max')
    ).reset_index()

    segment_recovery = recovery_summary.groupby('segment').agg(
        total_recovered=('total_recovered', 'sum'),
        total_debts=('debt_id', 'count')
    ).reset_index()

    original_exposure = df.groupby('segment')['balance'].sum()
    segment_recovery['original_exposure'] = segment_recovery['segment'].map(original_exposure)
    segment_recovery['recovery_rate'] = segment_recovery['total_recovered'] / segment_recovery['original_exposure']
    segment_recovery['recovery_rate'].fillna(0, inplace=True)

    summary_text = (
        f"📊 SQL Simulation Results:\n"
        f"- Total debts: {len(df['debt_id'].unique())}\n"
        f"- Avg recovery rate: {segment_recovery['recovery_rate'].mean():.2%}\n"
        f"- Top segment: {segment_recovery.loc[segment_recovery['recovery_rate'].idxmax(), 'segment']} "
        f"({segment_recovery['recovery_rate'].max():.2%})"
    )

    return {
        'recovery_rate_per_segment': segment_recovery[['segment', 'recovery_rate']],
        'summary_text': summary_text
    }

# -----------------------------------------------------------------------------
# 4. Predictive Model (RandomForest) – Pre-trained on synthetic data
# -----------------------------------------------------------------------------
class NPLRepaymentPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None

    def _generate_synthetic_data(self, n=2000):
        np.random.seed(42)
        data = pd.DataFrame({
            'balance': np.random.uniform(1000, 100000, n),
            'days_since_last_payment': np.random.exponential(90, n),
            'missed_payments_count': np.random.poisson(3, n),
            'debt_to_income': np.random.uniform(0.1, 5.0, n),
            'segment_SME': np.random.binomial(1, 0.3, n),
            'segment_Consumer': np.random.binomial(1, 0.5, n),
            'segment_Mortgage': np.random.binomial(1, 0.2, n),
        })
        prob = 1 / (1 + np.exp(-( -0.5 * np.log(data['balance'])
                                   -0.03 * data['days_since_last_payment']
                                   -0.5 * data['missed_payments_count']
                                   + 1.5 )))
        data['repaid'] = (np.random.random(n) < prob).astype(int)
        return data

    def train(self):
        logger.info("Training RandomForest model on synthetic data...")
        synth = self._generate_synthetic_data(5000)
        X = synth.drop('repaid', axis=1)
        y = synth['repaid']
        self.feature_columns = X.columns.tolist()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        self.model.fit(X_train_scaled, y_train)
        acc = self.model.score(self.scaler.transform(X_test), y_test)
        logger.info(f"Model trained. Test accuracy: {acc:.3f}")

    def predict_probability(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        X = df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

# -----------------------------------------------------------------------------
# 5. Visualization: Generate PNG Report (returns bytes)
# -----------------------------------------------------------------------------
def generate_report_image(df: pd.DataFrame, valuation_summary: dict, sql_results: dict) -> bytes:
    """Create matplotlib figure and return PNG bytes."""
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Recovery rate per segment
    rec_df = sql_results['recovery_rate_per_segment'].dropna()
    if not rec_df.empty:
        sns.barplot(data=rec_df, x='segment', y='recovery_rate', ax=axes[0], palette='viridis')
        axes[0].set_title('Recovery Rate by Portfolio Segment')
        axes[0].set_ylabel('Recovery Rate')
        axes[0].set_xlabel('Segment')
        axes[0].tick_params(axis='x', rotation=45)
        for i, v in enumerate(rec_df['recovery_rate']):
            axes[0].text(i, v + 0.01, f"{v:.1%}", ha='center')
    else:
        axes[0].text(0.5, 0.5, "No segment data", ha='center', transform=axes[0].transAxes)
        axes[0].set_title('Recovery Rate')

    # Right: Portfolio valuation metrics
    axes[1].text(0.1, 0.5,
                 f"IRR: {valuation_summary['IRR (monthly)']:.2%}\n"
                 f"ROI: {valuation_summary['ROI']:.2f}x\n"
                 f"NPV: ${valuation_summary['NPV']:,.0f}\n"
                 f"Total Collections: ${valuation_summary['Total Collections']:,.0f}",
                 transform=axes[1].transAxes, fontsize=12, verticalalignment='center')
    axes[1].set_title('Portfolio Valuation Metrics')
    axes[1].axis('off')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    plt.close(fig)
    return buf.getvalue()

# -----------------------------------------------------------------------------
# Telegram Bot Core (Aiogram 3.10+)
# -----------------------------------------------------------------------------
# Global instances
bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
dp = Dispatcher()

# In-memory storage for user dataframes (per user)
user_dataframes: Dict[int, pd.DataFrame] = {}

# Initialize processor and predictor
processor = DebtFileProcessor()
predictor = NPLRepaymentPredictor()
predictor.train()   # train once at startup

# -----------------------------------------------------------------------------
# Handlers
# -----------------------------------------------------------------------------
@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "🏦 <b>Bell Integrator NPL Portfolio Assistant</b>\n\n"
        "Send me an <b>Excel (.xlsx) or CSV file</b> containing your debt portfolio.\n"
        "I will:\n"
        "✅ Clean and merge messy data\n"
        "💰 Calculate IRR, ROI, NPV\n"
        "📊 Run SQL-like recovery stage analysis\n"
        "📈 Generate a visual report\n\n"
        "Commands:\n"
        "/predict – Estimate repayment probability for the uploaded portfolio\n"
        "/clear – Clear your uploaded data"
    )

@dp.message(Command("clear"))
async def cmd_clear(message: Message):
    user_id = message.from_user.id
    if user_id in user_dataframes:
        del user_dataframes[user_id]
        await message.answer("🗑 Your data has been cleared.")
    else:
        await message.answer("No data to clear.")

@dp.message(Command("predict"))
async def cmd_predict(message: Message):
    user_id = message.from_user.id
    if user_id not in user_dataframes:
        await message.answer("❌ Please upload a portfolio file first using /start and sending the file.")
        return

    df = user_dataframes[user_id]
    try:
        feature_df = df.copy()
        if 'balance' not in feature_df.columns:
            feature_df['balance'] = 0
        if 'days_since_last_payment' not in feature_df.columns:
            if 'last_payment_dt' in feature_df.columns:
                feature_df['days_since_last_payment'] = (pd.Timestamp.today() - pd.to_datetime(feature_df['last_payment_dt'])).dt.days
                feature_df['days_since_last_payment'].fillna(365, inplace=True)
            else:
                feature_df['days_since_last_payment'] = 180
        if 'missed_payments_count' not in feature_df.columns:
            feature_df['missed_payments_count'] = 2
        if 'debt_to_income' not in feature_df.columns:
            feature_df['debt_to_income'] = feature_df['balance'] / 50000

        if 'segment' in feature_df.columns:
            dummies = pd.get_dummies(feature_df['segment'], prefix='segment')
            feature_df = pd.concat([feature_df, dummies], axis=1)

        probs = predictor.predict_probability(feature_df)
        avg_prob = np.mean(probs)
        high_risk = np.sum(probs < 0.3)
        low_risk = np.sum(probs > 0.7)

        reply = (
            f"🔮 <b>Repayment Probability Prediction</b>\n"
            f"Average repayment probability: <b>{avg_prob:.1%}</b>\n"
            f"High-risk debts (prob < 30%): {high_risk}\n"
            f"Low-risk debts (prob > 70%): {low_risk}\n"
            f"Total debts analyzed: {len(probs)}"
        )
        await message.answer(reply)
    except Exception as e:
        logger.exception("Prediction failed")
        await message.answer(f"⚠️ Prediction error: {str(e)}")

@dp.message(lambda message: message.document)
async def handle_document(message: Message):
    user_id = message.from_user.id
    document = message.document
    file_name = document.file_name
    file_ext = Path(file_name).suffix.lower()

    if file_ext not in ['.csv', '.xlsx', '.xls']:
        await message.answer("❌ Unsupported file type. Please send CSV or Excel file.")
        return

    processing_msg = await message.answer("⏳ Processing your portfolio... Please wait.")

    try:
        file = await bot.get_file(document.file_id)
        file_bytes = io.BytesIO()
        await bot.download_file(file.file_path, destination=file_bytes)
        file_bytes.seek(0)

        df = processor.process_single_file(file_bytes.read(), file_name)
        if df.empty:
            await processing_msg.edit_text("⚠️ File is empty or contains no valid data after cleaning.")
            return

        user_dataframes[user_id] = df

        total_balance = df['balance'].sum()
        purchase_price = total_balance * 0.6   # typical NPL discount

        # Simulate monthly collections (for demo; in real use, derive from historical data)
        np.random.seed(42)
        monthly_collections = pd.Series(np.random.uniform(total_balance*0.05, total_balance*0.15, 12))
        valuation = PortfolioValuation(purchase_price, monthly_collections, discount_rate=0.12)
        val_summary = valuation.get_summary()

        sql_results = simulate_sql_analysis(df)

        img_bytes = generate_report_image(df, val_summary, sql_results)

        text_report = (
            f"📁 <b>Portfolio Analysis Report</b>\n"
            f"File: {file_name}\n"
            f"Records: {len(df)}\n"
            f"Total Balance: ${total_balance:,.0f}\n"
            f"Assumed Purchase Price (60%): ${purchase_price:,.0f}\n\n"
            f"💰 <b>Valuation Metrics</b>\n"
            f"IRR (monthly): {val_summary['IRR (monthly)']:.2%}\n"
            f"ROI: {val_summary['ROI']:.2f}x\n"
            f"NPV (12% annual): ${val_summary['NPV']:,.0f}\n"
            f"Total Collections (simulated): ${val_summary['Total Collections']:,.0f}\n\n"
            f"{sql_results['summary_text']}\n\n"
            f"📊 <i>Graph shows recovery rate by segment (left) and valuation metrics (right).</i>\n"
            f"Use /predict for repayment probability analysis."
        )

        # Send photo using BufferedInputFile
        photo_file = BufferedInputFile(file=img_bytes, filename="report.png")
        await message.answer_photo(photo=photo_file, caption=text_report[:1024])
        await processing_msg.delete()

    except Exception as e:
        logger.exception("Error processing file")
        await processing_msg.edit_text(f"❌ Error: {str(e)}")

# -----------------------------------------------------------------------------
# Main entry point (modern async polling)
# -----------------------------------------------------------------------------
async def main():
    logger.info("Starting bot...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    if BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        logger.error("Please set your BOT_TOKEN in the script.")
    else:
        asyncio.run(main())
