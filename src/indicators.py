import pandas as pd
import pandas_ta as ta


def add_moving_averages(
    df: pd.DataFrame,
    price_col: str = "Close",
    window: int = 20
) -> pd.DataFrame:
    """Add simple and exponential moving averages."""

    df = df.copy()
    df[f"SMA_{window}"] = df[price_col].rolling(window).mean()
    df[f"EMA_{window}"] = df[price_col].ewm(span=window, adjust=False).mean()
    return df


def add_rsi(
    df: pd.DataFrame,
    price_col: str = "Close",
    window: int = 14
) -> pd.DataFrame:
    """Add Relative Strength Index (RSI)."""

    df = df.copy()
    df[f"RSI_{window}"] = ta.rsi(df[price_col], length=window)
    return df


def add_volatility(
    df: pd.DataFrame,
    price_col: str = "Close",
    window: int = 20
) -> pd.DataFrame:
    """Add rolling volatility (std of returns)."""

    df = df.copy()
    returns = df[price_col].pct_change()
    df[f"Volatility_{window}"] = returns.rolling(window).std()
    return df