from enum import Enum


class StrategyEnum(Enum):
    AI_SUPERTREND = 'ai_supertrend'
    ML_RANDOM_FOREST = 'ml_random_forest'
    ML_XGBOOST = 'ml_xgboost'
    ML_MLP = 'ml_mlp'
    ML_LSTM = 'ml_lsmt'
    ML_LIGHTGBM = 'ml_lightgbm'
    CROSS_EMA = 'cross_ema'
    LUXALGO_SUPERTREND = 'luxalgo_supertrend'
    CROSS_EMA_LINEAR_REGRESSION = 'cross_ema_linear_regression'
    DONCHIAN = 'donchian'
    DOUBLE_BOLLINGER_BANDS = 'double_bollinger_bands'
    MACD = 'macd'
    CROSS_EMA_NEW = 'cross_ema_new'
