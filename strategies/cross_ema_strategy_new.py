import numpy as np
import pandas as pd

from commons.enums.mode_enum import ModeEnum
from commons.enums.signal_enum import Signal
from commons.models.signal_result_dclass import SignalResult
from commons.models.strategy_base_dclass import StrategyBase
from commons.models.strategy_params_dclass import StrategyParams
from commons.utils.indicators.indicators_utils import IndicatorsUtils
from commons.utils.ohlcv_wrapper import OhlcvWrapper
from trading_bot.exchange_base import ExchangeBase
from trading_bot.exchange_client import ExchangeClient


class CrossEmaNewStrategy(StrategyBase):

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

    def set_higher_timeframe_candles(self, ohlcv_higher: OhlcvWrapper):
        self.ohlcv_higher = ohlcv_higher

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

    def calculate_retest_sl_tp(
            self,
            signal: Signal,
            entry_price: float,
            recent_lows: list[float],
            recent_highs: list[float],
            atr_value: float,
            buffer_atr: float = 0.2,
            max_sl_pct: float = 1.5,
            rr_target: float = 2.0,
    ):
        buffer = min(atr_value * buffer_atr, entry_price * (max_sl_pct / 100.0) * 0.25)
        max_dist = entry_price * (max_sl_pct / 100.0)

        if signal == Signal.BUY:
            structural_sl = min(recent_lows) - buffer
            sl_dist = entry_price - structural_sl

            # Se o SL estrutural ficar demasiado longe (ex.: vela gigante), invalida ou corta no teto
            if sl_dist <= 0 or sl_dist > max_dist:
                return None, None

            tp_price = entry_price + (sl_dist * rr_target)
            return structural_sl, tp_price

        elif signal == Signal.SELL:
            structural_sl = max(recent_highs) + buffer
            sl_dist = structural_sl - entry_price

            if sl_dist <= 0 or sl_dist > max_dist:
                return None, None

            tp_price = entry_price - (sl_dist * rr_target)
            return structural_sl, tp_price

        return None, None

    async def get_signal_(self, lookback: int = 6) -> SignalResult:
        last_closed_candle = self.ohlcv.get_last_closed_candle()
        ema_cross_signal = CrossEmaNewStrategy.build_signal(self.indicators, self.ohlcv)

        signal = ema_cross_signal[-2]

        if signal not in (Signal.BUY, Signal.SELL):
            return SignalResult(signal, None, None)

        entry_price = last_closed_candle.close

        # Usa apenas uma janela curta recente antes/na confirmação (evita mínimos/máximos históricos)
        highs = self.ohlcv.highs[-1 - lookback: -1]
        lows = self.ohlcv.lows[-1 - lookback: -1]

        if not highs or not lows:
            return SignalResult(Signal.HOLD, None, None)

        atr = self.indicators.atr()
        sl, tp = self.calculate_retest_sl_tp(signal, entry_price, lows, highs, atr[-2])

        # Se o SL estrutural ficar fora dos limites (ex.: candle gigante), cancela o sinal
        if sl is None or tp is None:
            return SignalResult(Signal.HOLD, None, None)

        return SignalResult(signal, sl, tp)

    async def get_signal(self) -> SignalResult:
        last_closed_candle = self.ohlcv.get_last_closed_candle()
        #ema_cross_signal,_ = self.indicators.analyze_candles_history(0.8)
        ema_cross_signal = CrossEmaNewStrategy.build_signal(self.indicators, self.ohlcv)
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
    def build_signal(
            indicators: IndicatorsUtils,
            ohlcv: OhlcvWrapper,
            trailing_n=3,
            confirm_mode="break_close",
            required_candles=2,
    ):
        """
        Motor de Sinais Institucional:
        1. Filtro Macro (EMA 200 vs EMA 800)
        2. Breakout inicial
        3. Reteste Hierárquico (800 -> 200 -> 50) -> Confirmação configurável ('consecutive' | 'break_close')
        """
        if confirm_mode not in ("consecutive", "break_close"):
            raise ValueError(f"confirm_mode inválido: {confirm_mode}. Usa 'consecutive' ou 'break_close'.")

        closes = ohlcv.closes
        opens = ohlcv.opens
        highs = ohlcv.highs
        lows = ohlcv.lows
        n = len(closes)

        trend_signal = [Signal.HOLD] * n

        ema20 = indicators.ema(20)
        ema50 = indicators.ema(50)
        ema200 = indicators.ema(200)
        ema800 = indicators.ema(800)

        # Pré-calcular slopes
        ema800_slope = CrossEmaNewStrategy.calculate_ols_slope(ema800, window=20)
        ema200_slope = CrossEmaNewStrategy.calculate_ols_slope(ema200, window=14)
        ema50_slope = CrossEmaNewStrategy.calculate_ols_slope(ema50, window=10)

        # Estados da máquina
        retest_direction = None  # 'LONG' ou 'SHORT' (aguarda reteste)
        confirming_active = False  # True após reteste detetado
        consecutive_fav_candles = 0  # Usado em 'consecutive'
        awaiting_signal_candle = False  # Usado em 'break_close'
        signal_candle_close = None  # Referência da Vela 1 em 'break_close'

        bars_since_breakout = 0
        bars_since_retest = 0

        max_retest_bars = 20  # Janela máxima para retestar após breakout
        max_confirm_bars = 5  # Janela máxima após reteste para confirmar entrada

        def reset_confirm_state():
            nonlocal confirming_active, consecutive_fav_candles, awaiting_signal_candle, signal_candle_close, bars_since_retest
            confirming_active = False
            consecutive_fav_candles = 0
            awaiting_signal_candle = False
            signal_candle_close = None
            bars_since_retest = 0

        def reset_all():
            nonlocal retest_direction, bars_since_breakout
            retest_direction = None
            bars_since_breakout = 0
            reset_confirm_state()

        for i in range(max(800, 14), n):
            current_signal = Signal.HOLD

            # ==========================================
            # CAMADA 1: FILTROS MACRO
            # ==========================================
            spread = abs(ema200[i] - ema800[i])
            spread_pct = (spread / ema800[i]) * 100
            min_macro_slope = 0.02

            is_macro_bullish = (
                    ema200[i] > ema800[i]
                    and spread_pct > 1.5
                # and ema200_slope[i] > min_macro_slope
            )

            is_macro_bearish = (
                    ema200[i] < ema800[i]
                    and spread_pct > 1.5
                # and ema200_slope[i] < -min_macro_slope
            )

            if not is_macro_bullish and not is_macro_bearish:
                reset_all()
                continue

            if retest_direction == 'LONG' and not is_macro_bullish:
                reset_all()
                continue
            if retest_direction == 'SHORT' and not is_macro_bearish:
                reset_all()
                continue

            # ==========================================
            # CAMADA 2: GATILHOS TÁTICOS (Breakout)
            # ==========================================
            if retest_direction is None and not confirming_active:
                if is_macro_bullish and closes[i] > highs[i - 1]:
                    retest_direction = 'LONG'
                    bars_since_breakout = 0
                    continue

                elif is_macro_bearish and closes[i] < lows[i - 1]:
                    retest_direction = 'SHORT'
                    bars_since_breakout = 0
                    continue

            # ==========================================
            # CAMADA 3A: DETEÇÃO DE RETESTE HIERÁRQUICO (800 -> 200 -> 50)
            # ==========================================
            if retest_direction is not None and not confirming_active:
                bars_since_breakout += 1

                if bars_since_breakout > max_retest_bars:
                    reset_all()
                    continue

                lower_wick = closes[i] - lows[i]
                upper_wick = highs[i] - closes[i]
                retest_detected = False

                if retest_direction == 'LONG':
                    if lows[i] <= ema800[i] <= highs[i] and ema800_slope[i] > 0 and closes[i] > ema800[i]:
                        retest_detected = True
                    elif lows[i] <= ema200[i] <= highs[i] and ema200_slope[i] > 0.01 and closes[i] > ema200[i]:
                        retest_detected = True
                    else:
                        ema_spread_pct = abs(ema20[i] - ema50[i]) / ema50[i] * 100
                        if ema_spread_pct >= 0.3:
                            touched_ema50 = lows[i] <= ema50[i] <= highs[i]
                            ema50_defended = ema50_slope[i] > 0.01
                            price_rejected = (closes[i] > ema50[i]) and (lower_wick > upper_wick)
                            if touched_ema50 and ema50_defended and price_rejected:
                                retest_detected = True

                elif retest_direction == 'SHORT':
                    if lows[i] <= ema800[i] <= highs[i] and ema800_slope[i] < 0 and closes[i] < ema800[i]:
                        retest_detected = True
                    elif lows[i] <= ema200[i] <= highs[i] and ema200_slope[i] < -0.01 and closes[i] < ema200[i]:
                        retest_detected = True
                    else:
                        ema_spread_pct = abs(ema20[i] - ema50[i]) / ema50[i] * 100
                        if ema_spread_pct >= 0.3:
                            touched_ema50 = lows[i] <= ema50[i] <= highs[i]
                            ema50_defended = ema50_slope[i] < -0.01
                            price_rejected = (closes[i] < ema50[i]) and (upper_wick > lower_wick)
                            if touched_ema50 and ema50_defended and price_rejected:
                                retest_detected = True

                if retest_detected:
                    confirming_active = True
                    consecutive_fav_candles = 0
                    awaiting_signal_candle = True
                    signal_candle_close = None
                    bars_since_retest = 0
                    trend_signal[i] = current_signal
                    continue

            # ==========================================
            # CAMADA 3B: CONFIRMAÇÃO PÓS-RETESTE
            # ==========================================
            elif confirming_active:
                bars_since_retest += 1

                if bars_since_retest > max_confirm_bars:
                    reset_all()
                    continue

                if retest_direction == 'LONG':
                    is_green = closes[i] > opens[i]

                    if confirm_mode == "consecutive":
                        if is_green:
                            consecutive_fav_candles += 1
                            if consecutive_fav_candles >= required_candles:
                                current_signal = Signal.BUY
                                reset_all()
                        else:
                            consecutive_fav_candles = 0

                    elif confirm_mode == "break_close":
                        if awaiting_signal_candle:
                            if is_green:
                                signal_candle_close = closes[i]
                                awaiting_signal_candle = False
                        else:
                            if is_green and closes[i] > signal_candle_close:
                                current_signal = Signal.BUY
                                reset_all()
                            elif is_green:
                                signal_candle_close = closes[i]
                            else:
                                awaiting_signal_candle = True
                                signal_candle_close = None

                elif retest_direction == 'SHORT':
                    is_red = closes[i] < opens[i]

                    if confirm_mode == "consecutive":
                        if is_red:
                            consecutive_fav_candles += 1
                            if consecutive_fav_candles >= required_candles:
                                current_signal = Signal.SELL
                                reset_all()
                        else:
                            consecutive_fav_candles = 0

                    elif confirm_mode == "break_close":
                        if awaiting_signal_candle:
                            if is_red:
                                signal_candle_close = closes[i]
                                awaiting_signal_candle = False
                        else:
                            if is_red and closes[i] < signal_candle_close:
                                current_signal = Signal.SELL
                                reset_all()
                            elif is_red:
                                signal_candle_close = closes[i]
                            else:
                                awaiting_signal_candle = True
                                signal_candle_close = None

            trend_signal[i] = current_signal

        return trend_signal

    @staticmethod
    def calculate_ols_slope(series: list, window: int = 14) -> list:
        """
        Calcula o coeficiente angular (slope) da regressão linear móvel
        para uma lista de valores (ex: EMA) ao longo de uma janela temporal.
        """
        s = pd.Series(series)
        slopes = [0.0] * len(series)

        # Usamos rolling para calcular a regressão linear de forma rápida
        # O polyfit(1) devolve [slope, intercept]
        for i in range(window - 1, len(series)):
            y = s.iloc[i - window + 1: i + 1].values
            if np.isnan(y).any():
                continue
            x = np.arange(window)
            # polyfit de grau 1 ajusta uma linha reta y = mx + b
            slope, _ = np.polyfit(x, y, 1)
            slopes[i] = slope

        return slopes