import numpy as np

from commons.enums.mode_enum import ModeEnum
from commons.enums.signal_enum import Signal
from commons.models.signal_result_dclass import SignalResult
from commons.models.strategy_base_dclass import StrategyBase
from commons.models.strategy_params_dclass import StrategyParams
from commons.utils.indicators.indicators_utils import IndicatorsUtils
from commons.utils.ohlcv_wrapper import OhlcvWrapper
from trading_bot.exchange_base import ExchangeBase
from trading_bot.exchange_client import ExchangeClient


class MacdStrategy(StrategyBase):

    def __init__(self, exchange: ExchangeBase):
        super().__init__()
        self.exchange = exchange
        self.ohlcv: OhlcvWrapper
        self.ohlcv_higher: OhlcvWrapper
        self.symbol = None

    def required_init(self, ohlcv: OhlcvWrapper, ohlcv_higher: OhlcvWrapper, symbol: str, price_ref: float):
        self.ohlcv = ohlcv
        self.ohlcv_higher = ohlcv_higher
        self.symbol = symbol
        self.price_ref = price_ref
        self.indicators = IndicatorsUtils(self.ohlcv)

    def set_params(self, params: StrategyParams):
        pass

    def set_candles(self, ohlcv):
        self.ohlcv = ohlcv

    LEVERAGE = 10  # a alavancagem que usas (margem isolada)
    MAX_LEV_ATIVO = 10  # alavancagem MÁXIMA do ativo na Hyperliquid. Se não souberes, usa um valor baixo (é mais conservador)
    SL_CAP_PCT = 0.03  # teto absoluto do SL (3% do preço)
    LIQ_FRACTION = 0.5  # o SL tem de ficar a <= 50% da distância à liquidação
    SL_WINDOW = 24  # velas fechadas onde procuras o extremo (6h em velas de 15 min)
    SL_BUFFER_ATR = 0.25  # folga além do extremo
    SL_MIN_ATR = 1.0  # distância mínima do SL ao preço, em ATR
    TP_R = 2.0  # TP em múltiplos do risco

    def liq_distance(self, leverage, max_leverage, side):
        mmr = 1.0 / (2.0 * max_leverage)
        return (1.0 / leverage - mmr) / (1.0 - mmr * side)

    def atr_wilder(self, highs, lows, closes, period=14):
        if len(closes) < period + 1:
            return 0.0
        tr = [highs[0] - lows[0]]
        for i in range(1, len(closes)):
            tr.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
        atr = sum(tr[:period]) / period
        for t in tr[period:]:
            atr = (atr * (period - 1) + t) / period
        return atr

    def set_higher_timeframe_candles(self, ohlcv_higher: OhlcvWrapper):
        self.ohlcv_higher = ohlcv_higher

    async def get_signal_(self) -> SignalResult:
        last_closed_candle = self.ohlcv.get_last_closed_candle()
        supertrend, trend, upperband, lowerband, supertrend_smooth, _, _ = self.indicators.supertrend()
        ema_cross_signal = MacdStrategy.build_signal(self.indicators, self.ohlcv)

        signal = ema_cross_signal[-2]
        close = last_closed_candle.close
        closes = self.ohlcv.closes

        lookback = 10
        if signal == Signal.BUY:
            sl = min(lowerband[-lookback:])
            tp = max(upperband[-lookback:]) + (max(upperband[-lookback:]) - sl) * 0.5
        elif signal == Signal.SELL:
            sl = max(upperband[-lookback:])
            tp = min(lowerband[-lookback:]) - (sl - min(lowerband[-lookback:])) * 0.5
        else:
            return SignalResult(signal, None, None)

        risk = abs(close - sl)
        reward = abs(tp - close)

        if (signal == Signal.BUY or signal == Signal.SELL) and reward < risk:
            sl_adjusted = close - (risk * 0.5) if signal == Signal.BUY else close + (risk * 0.5)
            tp_adjusted = close + (reward * 1.5) if signal == Signal.BUY else close - (reward * 1.5)
            return SignalResult(signal, sl, tp_adjusted)

        return SignalResult(signal, sl, tp)

    async def get_signal(self) -> SignalResult:
        last_closed_candle = self.ohlcv.get_last_closed_candle()
        ema_cross_signal = MacdStrategy.build_signal(self.indicators, self.ohlcv)
        signal = ema_cross_signal[-2]

        if signal not in (Signal.BUY, Signal.SELL):
            return SignalResult(signal, None, None)

        close = last_closed_candle.close
        side = 1 if signal == Signal.BUY else -1

        # só velas FECHADAS: assumo que a última da lista está em formação.
        # Se a tua lista já só tem velas fechadas, remove os [:-1].
        highs = list(self.ohlcv.highs)[:-1]
        lows = list(self.ohlcv.lows)[:-1]
        closes = list(self.ohlcv.closes)[:-1]

        atr = 2.0 * self.atr_wilder(highs, lows, closes, 14)  # aproxima o ATR de 1h a partir de velas de 15 min
        if atr <= 0:
            return SignalResult(Signal.HOLD, None, None)

        if side == 1:
            sl = min(min(lows[-self.SL_WINDOW:]) - self.SL_BUFFER_ATR * atr, close - self.SL_MIN_ATR * atr)
        else:
            sl = max(max(highs[-self.SL_WINDOW:]) + self.SL_BUFFER_ATR * atr, close + self.SL_MIN_ATR * atr)

        risk = abs(close - sl)
        max_pct = min(self.SL_CAP_PCT, self.LIQ_FRACTION * self.liq_distance(self.LEVERAGE, self.MAX_LEV_ATIVO, side))
        if risk / close > max_pct:
            return SignalResult(Signal.HOLD, None, None)

        tp = close + side * self.TP_R * risk
        return SignalResult(signal, sl, tp)

    @staticmethod
    def build_signal(indicators: IndicatorsUtils, ohlcv: OhlcvWrapper, trailing_n=3):
        closes = ohlcv.closes
        lows = ohlcv.lows
        highs= ohlcv.highs
        n = len(closes)
        trend_signal = [Signal.HOLD] * n

        # 1. Indicadores

        # SHA para cores das velas
        trend_sha, o2, h2, l2, c2 = indicators.smoothed_heikin_ashi(len1=34, len2=34)
        # MACD para os sinais em bruto
        ha_o, ha_c, signal, _ = indicators.standardized_macd_ha(fast=12, slow=26, sig_len=9)
        ema200 = indicators.ema(200)
        for i in range(2, n):
            current_signal = Signal.HOLD

            # Cruzamento de ALTA em bruto
            if ha_c[i] > signal[i] and ha_c[i - 1] <= signal[i - 1] and signal[i] < -100:
                current_signal = Signal.BUY

            # Cruzamento de BAIXA em bruto
            elif ha_c[i] < signal[i] and ha_c[i - 1] >= signal[i - 1]and signal[i] > 100:
                current_signal = Signal.SELL

            trend_signal[i] = current_signal

        return trend_signal
