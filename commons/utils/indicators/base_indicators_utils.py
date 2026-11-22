import math
import statistics

import numpy as np
import pandas as pd

from commons.enums.candle_type_enum import CandleType
from commons.enums.mode_enum import ModeEnum
from commons.enums.signal_enum import Signal
from commons.utils.ohlcv_wrapper import OhlcvWrapper


class BaseIndicatorsUtils:
    def __init__(self, ohlcv: OhlcvWrapper, mode='ta'):
        """
        ohlcv: lista de velas, onde cada vela é [timestamp, open, high, low, close, volume]
        mode: 'custom' (default) para usar seus cálculos manuais,
              'ta' para usar a biblioteca ta.
        """
        self.ohlcv = ohlcv
        self.mode = mode
        self.opens = ohlcv.opens
        self.highs = ohlcv.highs
        self.lows = ohlcv.lows
        self.closes = ohlcv.closes
        self.volumes = ohlcv.volumes
        self._locked_target_factor = {}
        self._last_atr = {}

        if self.mode == 'ta':
            from ta.momentum import RSIIndicator, StochasticOscillator
            from ta.trend import (ADXIndicator, EMAIndicator, PSARIndicator,
                                  SMAIndicator)
            from ta.volatility import AverageTrueRange

            self.EMAIndicator = EMAIndicator
            self.ADXIndicator = ADXIndicator
            self.RSIIndicator = RSIIndicator
            self.StochasticOscillator = StochasticOscillator
            self.AverageTrueRange = AverageTrueRange
            self.PSARIndicator = PSARIndicator
            self.SMAIndicator = SMAIndicator

        self.pd = pd
        self.df = pd.DataFrame({
            'open': self.opens,
            'high': self.highs,
            'low': self.lows,
            'close': self.closes,
            'volume': self.volumes if self.volumes else [0] * len(self.closes),
        })

    def set_ohlcv(self, ohlcv: OhlcvWrapper):
        self.ohlcv = ohlcv
        self.opens = ohlcv.opens
        self.highs = ohlcv.highs
        self.lows = ohlcv.lows
        self.closes = ohlcv.closes
        self.volumes = ohlcv.volumes

        self.pd = pd
        self.df = pd.DataFrame({
            'open': self.opens,
            'high': self.highs,
            'low': self.lows,
            'close': self.closes,
            'volume': self.volumes if self.volumes else [0] * len(self.closes),
        })

    def ema(self, period=21):
        if self.mode == 'custom':
            # Forçamos sempre o cálculo customizado para garantir consistência com o teu gráfico positivo
            ema = []
            k = 2 / (period + 1)
            closes_clean = [float(c['close']) if isinstance(c, dict) else float(c) for c in self.closes]

            for i in range(len(closes_clean)):
                if i < period:
                    ema.append(np.mean(closes_clean[:i + 1]))
                else:
                    val = (closes_clean[i] * k) + (ema[i - 1] * (1 - k))
                    ema.append(val)
            return ema
        else:
            ema_series = self.EMAIndicator(close=self.df['close'], window=period).ema_indicator()

            return ema_series.tolist()

    def sma(self, period=21):
        if self.mode == 'custom':
            sma = []
            for i in range(len(self.closes)):
                if i < period - 1:
                    sma.append(0)
                else:
                    sma.append(np.mean(self.closes[i][i - period + 1:i + 1]))
            return sma
        else:
            sma_series = self.SMAIndicator(close=self.df['close'], window=period).sma_indicator()

            return sma_series.tolist()

    def ema_array(self, values, period=21):
        ema = []
        k = 2 / (period + 1)
        for i in range(len(values)):
            if i < period:
                ema.append(np.mean(values[:i + 1]))
            else:
                ema.append(values[i] * k + ema[i - 1] * (1 - k))
        return np.array(ema)

    def rsi(self, period=14, signal_period=14):
        if self.mode == 'custom':
            deltas = np.diff(self.closes)
            seed = deltas[:period]
            up = seed[seed > 0].sum() / period
            down = -seed[seed < 0].sum() / period
            rs = up / down if down != 0 else 0
            rsi_values = [100 - 100 / (1 + rs)]

            for i in range(period, len(deltas)):
                delta = deltas[i]
                gain = max(delta, 0)
                loss = -min(delta, 0)
                up = (up * (period - 1) + gain) / period
                down = (down * (period - 1) + loss) / period
                rs = up / down if down != 0 else 0
                rsi_values.append(100 - 100 / (1 + rs))

            # Alinhamento (Padding)
            rsi = [0] * (len(self.closes) - len(rsi_values)) + rsi_values

            # --- CHAMADA DO TEU MÉTODO EXISTENTE ---
            # Passamos o full_rsi para a tua função ema_list
            rsi_ema = self.ema_list(rsi, signal_period)

            return rsi, rsi_ema.tolist()
        else:
            rsi_series = self.RSIIndicator(close=self.df['close'], window=period).rsi()
            rsi_list = rsi_series.tolist()
            # No modo padrão, também usamos o teu ema_list para manter a coerência
            rsi_ema = self.ema_list(rsi_list, signal_period)
            return rsi_list, rsi_ema.tolist()

    def atr(self, period=14) -> list[float]:
        if self.mode == 'custom':
            trs = []
            for i in range(1, len(self.highs)):
                tr = max(
                    self.highs[i] - self.lows[i],
                    abs(self.highs[i] - self.closes[i - 1]),
                    abs(self.lows[i] - self.closes[i - 1])
                )
                trs.append(tr)

            atr = []
            atr.append(trs[0])  # primeiro valor do ATR

            alpha = 2 / (period + 1)

            for i in range(1, len(trs)):
                atr_val = (alpha * trs[i]) + ((1 - alpha) * atr[i - 1])
                atr.append(atr_val)

            atr.insert(0, 0)  # alinhamento com o tamanho dos dados

            return atr
        else:
            atr_series = self.AverageTrueRange(
                high=self.df['high'], low=self.df['low'], close=self.df['close'], window=period
            ).average_true_range()
            return atr_series.tolist()

    def atr_wilder(self, length=14):
        """
        Calcula o ATR usando o método Wilder (suavização EMA estilo Wilder)
        
        highs, lows, closes: arrays ou pd.Series
        length: período do ATR
        
        Retorna: ATR como array
        """
        highs = pd.Series(self.highs)
        lows = pd.Series(self.lows)
        closes = pd.Series(self.closes)

        # True Range
        tr = pd.concat([
            highs - lows,
            (highs - closes.shift(1)).abs(),
            (lows - closes.shift(1)).abs()
        ], axis=1).max(axis=1)

        # ATR Wilder: EMA estilo Wilder (α = 1 / length)
        atr = tr.ewm(alpha=1 / length, adjust=False).mean()

        return atr.to_numpy()

    def stochastic(self, k_period=14, d_period=3):
        if self.mode == 'custom':
            k_values = []
            for i in range(len(self.closes)):
                if i < k_period - 1:
                    k_values.append(0)
                else:
                    low_min = min(self.lows[i - k_period + 1:i + 1])
                    high_max = max(self.highs[i - k_period + 1:i + 1])
                    denominator = high_max - low_min
                    if denominator == 0:
                        k_values.append(0)
                    else:
                        k = 100 * (self.closes[i] - low_min) / denominator
                        k_values.append(k)

            d_values = []
            for i in range(len(k_values)):
                if i < d_period - 1:
                    d_values.append(0)
                else:
                    d_values.append(np.mean(k_values[i - d_period + 1:i + 1]))

            return k_values, d_values
        else:
            stoch = self.StochasticOscillator(
                high=self.df['high'],
                low=self.df['low'],
                close=self.df['close'],
                window=k_period,
                smooth_window=d_period
            )
            k_values = stoch.stoch().tolist()
            d_values = stoch.stoch_signal().tolist()
            return k_values, d_values

    def adx(self, period=14):
        if self.mode == 'custom':
            highs = np.array(self.highs)
            lows = np.array(self.lows)
            closes = np.array(self.closes)

            plus_dm = np.zeros(len(highs))
            minus_dm = np.zeros(len(highs))
            tr = np.zeros(len(highs))

            for i in range(1, len(highs)):
                up_move = highs[i] - highs[i - 1]
                down_move = lows[i - 1] - lows[i]

                plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0
                minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0

                tr[i] = max(
                    highs[i] - lows[i],
                    abs(highs[i] - closes[i - 1]),
                    abs(lows[i] - closes[i - 1]),
                )

            tr_smooth = np.zeros(len(tr))
            plus_dm_smooth = np.zeros(len(plus_dm))
            minus_dm_smooth = np.zeros(len(minus_dm))

            tr_smooth[period] = tr[1: period + 1].sum()
            plus_dm_smooth[period] = plus_dm[1: period + 1].sum()
            minus_dm_smooth[period] = minus_dm[1: period + 1].sum()

            for i in range(period + 1, len(tr)):
                tr_smooth[i] = tr_smooth[i - 1] - (tr_smooth[i - 1] / period) + tr[i]
                plus_dm_smooth[i] = plus_dm_smooth[i - 1] - (plus_dm_smooth[i - 1] / period) + plus_dm[i]
                minus_dm_smooth[i] = minus_dm_smooth[i - 1] - (minus_dm_smooth[i - 1] / period) + minus_dm[i]

            epsilon = 1e-10

            plus_di = 100 * (plus_dm_smooth / (tr_smooth + epsilon))
            minus_di = 100 * (minus_dm_smooth / (tr_smooth + epsilon))

            denominator = plus_di + minus_di
            denominator = np.where(denominator == 0, epsilon, denominator)

            dx = 100 * np.abs(plus_di - minus_di) / denominator

            adx = np.zeros(len(dx))
            adx[period * 2 - 1] = dx[period: period * 2].mean()

            for i in range(period * 2, len(dx)):
                adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

            return adx.tolist()
        else:
            adx_series = self.ADXIndicator(
                high=self.df['high'], low=self.df['low'], close=self.df['close'], window=period
            ).adx()
            return adx_series.tolist()

    def macd(self, fast_period=12, slow_period=26, signal_period=9):
        if self.mode == 'custom':
            ema_fast = self.ema(fast_period)
            ema_slow = self.ema(slow_period)
            macd_line = [f - s for f, s in zip(ema_fast, ema_slow)]

            # Calcula EMA da linha MACD para sinal
            signal_line = []
            k = 2 / (signal_period + 1)
            for i in range(len(macd_line)):
                if i == 0:
                    signal_line.append(macd_line[0])
                else:
                    val = macd_line[i] * k + signal_line[-1] * (1 - k)
                    signal_line.append(val)

            # O Histograma é a diferença entre a linha MACD e a linha de Sinal
            macd_hist = [m - s for m, s in zip(macd_line, signal_line)]
            return macd_line, signal_line, macd_hist
        else:
            from ta.trend import MACD
            macd_indicator = MACD(close=self.df['close'], window_slow=slow_period, window_fast=fast_period,
                                  window_sign=signal_period)
            macd_line = macd_indicator.macd().tolist()
            signal_line = macd_indicator.macd_signal().tolist()
            macd_hist = macd_indicator.macd_diff().tolist()  # ta-lib chama-lhe 'diff'
            return macd_line, signal_line, macd_hist

    def cci(self, period=20):
        if self.mode == 'custom':
            typical_prices = [(h + l + c) / 3 for h, l, c in zip(self.highs, self.lows, self.closes)]

            # SMA dos Typical Prices
            sma = []
            for i in range(len(typical_prices)):
                if i < period - 1:
                    sma.append(0)
                else:
                    sma.append(np.mean(typical_prices[i - period + 1:i + 1]))

            # Mean Deviation
            mean_dev = []
            for i in range(len(typical_prices)):
                if i < period - 1:
                    mean_dev.append(0)
                else:
                    window = typical_prices[i - period + 1:i + 1]
                    mean = sma[i]
                    md = np.mean([abs(tp - mean) for tp in window])
                    mean_dev.append(md)

            # CCI Calculation
            cci = []
            constant = 0.015
            for i in range(len(typical_prices)):
                if mean_dev[i] == 0:
                    cci.append(0)
                else:
                    val = (typical_prices[i] - sma[i]) / (constant * mean_dev[i])
                    cci.append(val)
            return cci
        else:
            from ta.trend import CCIIndicator
            cci_indicator = CCIIndicator(high=self.df['high'], low=self.df['low'], close=self.df['close'],
                                         window=period)
            cci_series = cci_indicator.cci()
        return cci_series.tolist()

    def psar(self, step=0.02, max_step=0.2):
        """
        Calcula o Parabolic SAR.
        step: incremento do fator de aceleração (AF)
        max_step: valor máximo do AF
        """
        if self.mode == 'custom':
            highs = self.df['high'].values
            lows = self.df['low'].values

            length = len(highs)
            psar = [0.0] * length
            bull = True
            af = step
            ep = lows[0]

            psar[0] = lows[0]

            for i in range(1, length):
                prev_psar = psar[i - 1]
                psar[i] = prev_psar + af * (ep - prev_psar)

                if bull:
                    psar[i] = min(psar[i], lows[i - 1], lows[i - 2] if i >= 2 else lows[i - 1])

                    if highs[i] > ep:
                        ep = highs[i]
                        af = min(af + step, max_step)

                    if lows[i] < psar[i]:
                        bull = False
                        psar[i] = ep
                        ep = lows[i]
                        af = step
                else:
                    psar[i] = max(psar[i], highs[i - 1], highs[i - 2] if i >= 2 else highs[i - 1])

                    if lows[i] < ep:
                        ep = lows[i]
                        af = min(af + step, max_step)

                    if highs[i] > psar[i]:
                        bull = True
                        psar[i] = ep
                        ep = highs[i]
                        af = step

            return psar
        else:
            psar_series = self.PSARIndicator(
                high=self.df['high'],
                low=self.df['low'],
                close=self.df['close'],  # obrigatório mas ignorado pela lib
                step=step,
                max_step=max_step
            ).psar()
            return psar_series.tolist()

    def bollinger_bands(self, period: int = 20, std_dev: float = 2.0):
        """
        Calcula as Bandas de Bollinger.
        Retorna: (upper_band, middle_band, lower_band)
        """
        closes = self.df['close']

        middle_band = closes.rolling(window=period).mean()
        std = closes.rolling(window=period).std()

        upper_band = middle_band + (std_dev * std)
        lower_band = middle_band - (std_dev * std)

        return upper_band.values.tolist(), middle_band.values.tolist(), lower_band.values.tolist()

    def bbw(self, period: int = 20, std_dev: float = 2.0):
        upper, basis, lower = self.bollinger_bands(period, std_dev)
        upper, basis, lower = np.array(upper), np.array(basis), np.array(lower)

        return ((upper - lower) / basis)

    def supertrend(self,
                   mode="adaptive",
                   base_length=10, base_mult=3.0,
                   min_len=7, max_len=21,
                   min_mult=2.0, max_mult=4.0,
                   vol_sensitivity=1.5,
                   trend_confirmation=1,
                   smooth_period=3):

        opens, highs, lows, closes, volumes = self.ohlcv.candles_to_arrays()
        hl2 = (highs + lows) / 2
        n = len(closes)

        # ATR fixo para medir volatilidade
        atr_fixed = self.atr(14)
        vol_rel = atr_fixed / closes

        atr_mean = np.mean(atr_fixed)
        atr_std = np.std(atr_fixed)

        # Ajuste dinâmico do range de fatores
        # min_mult = max(0.5, 1.0 - atr_std / atr_mean)
        # max_mult = min(3.0, 2.0 + atr_std / atr_mean)

        # calcular arrays de length e multiplier
        if mode == "adaptive":
            atr_len = base_length * (1 / (1 + vol_sensitivity * vol_rel))
            atr_len = np.clip(atr_len, min_len, max_len)
            atr_mult = base_mult * (1 + vol_sensitivity * vol_rel)
            atr_mult = np.clip(atr_mult, min_mult, max_mult)

            # suavizar com numpy (rolling mean simples)
            def rolling_mean(arr, window=3):
                if window <= 1:
                    return arr
                kernel = np.ones(window) / window
                return np.convolve(arr, kernel, mode="same")

            atr_len = rolling_mean(atr_len, 3)
            atr_mult = rolling_mean(atr_mult, 3)
        else:
            atr_len = np.full(n, base_length)
            atr_mult = np.full(n, base_mult)

        # pré-calcular ATRs de todos os comprimentos possíveis
        atr_cache = {L: self.atr(L) for L in range(min_len, max_len + 1)}

        supertrend = np.zeros(n)
        trend = np.ones(n)
        final_upperband = np.zeros(n)
        final_lowerband = np.zeros(n)
        direction = np.zeros(n, dtype=int)
        trend_count = 0

        for i in range(n):
            length = int(round(atr_len[i]))
            length = max(min_len, min(max_len, length))
            mult = atr_mult[i]
            atr_curr = atr_cache[length][i]  # usar cache

            if np.isnan(atr_curr):
                supertrend[i] = np.nan
                trend[i] = 1
                final_upperband[i] = np.nan
                final_lowerband[i] = np.nan
                continue

            upperband = hl2[i] + mult * atr_curr
            lowerband = hl2[i] - mult * atr_curr

            if i == 0 or np.isnan(supertrend[i - 1]):
                supertrend[i] = hl2[i]
                trend[i] = 1
                final_upperband[i] = upperband
                final_lowerband[i] = lowerband
                trend_count = 1
                direction[i] = 1
                continue

            final_upperband[i] = upperband if (
                    upperband < final_upperband[i - 1] or closes[i - 1] > final_upperband[i - 1]) else \
                final_upperband[i - 1]
            final_lowerband[i] = lowerband if (
                    lowerband > final_lowerband[i - 1] or closes[i - 1] < final_lowerband[i - 1]) else \
                final_lowerband[i - 1]

            prev_trend = trend[i - 1]
            if prev_trend == 1:
                if closes[i] <= final_upperband[i]:
                    trend_count += 1
                    if trend_count >= trend_confirmation:
                        trend[i] = -1
                        supertrend[i] = final_upperband[i]
                        trend_count = 0
                    else:
                        trend[i] = prev_trend
                        supertrend[i] = supertrend[i - 1]
                else:
                    trend[i] = 1
                    supertrend[i] = final_lowerband[i]
                    trend_count = 0
            else:
                if closes[i] >= final_lowerband[i]:
                    trend_count += 1
                    if trend_count >= trend_confirmation:
                        trend[i] = 1
                        supertrend[i] = final_lowerband[i]
                        trend_count = 0
                    else:
                        trend[i] = prev_trend
                        supertrend[i] = supertrend[i - 1]
                else:
                    trend[i] = -1
                    supertrend[i] = final_upperband[i]
                    trend_count = 0

            # --- direção contínua LuxAlgo-like ---
            if closes[i] > final_upperband[i]:
                direction[i] = 1
            elif closes[i] < final_lowerband[i]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]  # mantém direção anterior

        supertrend_smooth = self.ema_array(supertrend, smooth_period)

        # perf_score baseado na distância da vela ao supertrend
        """
        dist = np.abs(closes - supertrend_smooth)
        max_dist = np.max(dist) if np.max(dist) > 0 else 1.0
        perf_score = np.clip((max_dist - dist) / max_dist * 10, 0, 10).astype(int)
        """
        # Movimentos relativos
        perfAlpha = 21
        absdiff = np.abs(np.diff(closes, prepend=closes[0]))
        alpha = 2 / (perfAlpha + 1)
        den = np.zeros(n)
        den[0] = absdiff[0]
        for i in range(1, n):
            den[i] = alpha * absdiff[i] + (1 - alpha) * den[i - 1]

        den_safe = np.where(den == 0, 1e-9, den)

        # Normalização por volatilidade
        avg_perf_norm = np.clip(np.mean(supertrend_smooth - hl2), 0.001, 10)
        scale_factor = np.clip(np.mean(atr_fixed) / np.mean(absdiff), 0.5, 50)
        perf_idx_series = (avg_perf_norm * scale_factor) / den_safe

        # Reescalamento para 0-10

        p5, p95 = np.percentile(perf_idx_series, [5, 95])
        perf_idx_series = np.clip(perf_idx_series, p5, p95)
        perf_idx_series = (perf_idx_series - p5) / (p95 - p5)
        perf_idx_series = np.power(perf_idx_series, 0.5) * 10

        # Finalmente, o perf_score
        perf_score = np.round(10 - perf_idx_series).astype(int)
        perf_score = np.clip(perf_score, 0, 10)
        return supertrend, trend, final_upperband, final_lowerband, supertrend_smooth, direction, perf_score

    def kalman_filter(self, data):
        data = np.array(data, dtype=float)
        n = len(data)

        if n == 0:
            return np.array([])

        # Parâmetros conforme o script Pine
        process_noise = 0.2
        measurement_error = 2.0
        error_est = 1.0

        kalman_values = np.full(n, np.nan)

        # 1. Encontrar o primeiro índice onde os dados NÃO são NaN
        first_valid_idx = None
        for idx in range(n):
            if not np.isnan(data[idx]):
                first_valid_idx = idx
                break

        # Se o array for todo composto por NaN, devolve tudo NaN com segurança
        if first_valid_idx is None:
            return kalman_values

        # 2. Inicializar a estimativa com o primeiro valor real válido
        estimate = data[first_valid_idx]

        # 3. Executar o loop a partir do primeiro valor válido
        for i in range(first_valid_idx, n):
            # Ignorar pontualmente se houver algum NaN no meio do histórico
            if np.isnan(data[i]):
                kalman_values[i] = estimate
                continue

            prediction = estimate

            # Cálculo do ganho de Kalman
            kalman_gain = error_est / (error_est + measurement_error)

            # Atualização da estimativa
            estimate = prediction + kalman_gain * (data[i] - prediction)

            # Atualização do erro da estimativa
            error_est = (1 - kalman_gain) * error_est + process_noise

            kalman_values[i] = estimate

        return kalman_values

    def detect_low_volatility(
            self,
            lookback=20,
            hist_window=200,
            adx_dynamic_factor=0.8,
            slope_threshold=0.015
    ):
        """
        Retorna um array booleano indicando regiões de baixa volatilidade / lateralidade.
        Usa ATR, ADX e inclinação das linhas da SuperTrend.
        """
        closes = np.array(self.ohlcv.closes)
        n = len(closes)
        if n < max(lookback, hist_window):
            return np.zeros(n, dtype=bool)

        # obtém indicadores (usa cache se já calculados)
        atr = self.atr()
        adx = self.adx()
        _, _, upperband, lowerband, _, _, _ = self.supertrend()

        low_vol = np.zeros(n, dtype=bool)

        for i in range(max(lookback, hist_window), n):
            closes_window = closes[i - hist_window: i]
            atr_window = atr[i - hist_window: i]
            adx_window = adx[i - hist_window: i]
            upperband_window = upperband[i - lookback: i]
            lowerband_window = lowerband[i - lookback: i]

            # --- ATR/ADX adaptativos ---
            atr_ratio = atr_window / closes_window
            avg_atr_recent = np.mean(atr_ratio[-lookback:])
            avg_atr_hist = np.mean(atr_ratio)
            avg_adx_recent = np.mean(adx_window[-lookback:])
            avg_adx_hist = np.mean(adx_window)

            atr_threshold = avg_atr_hist * 0.7
            adx_threshold = avg_adx_hist * adx_dynamic_factor

            atr_condition = avg_atr_recent < atr_threshold
            adx_condition = avg_adx_recent < adx_threshold

            # --- Inclinação da SuperTrend ---
            slope_upper = abs(upperband_window[-1] - upperband_window[0]) / closes_window[-1]
            slope_lower = abs(lowerband_window[-1] - lowerband_window[0]) / closes_window[-1]
            band_width = np.mean(upperband_window - lowerband_window) / closes_window[-1]

            supertrend_flat = (
                    slope_upper < slope_threshold
                    and slope_lower < slope_threshold
                    and band_width < slope_threshold * 5
            )

            # --- Resultado ---
            low_vol[i] = (atr_condition and adx_condition) or supertrend_flat

        return low_vol

    def detect_low_volatility_2(
            self,
            lookback=20,  # Janela das bandas (geralmente 20)
            hist_window=200,  # Janela para a média histórica da abertura
            bandwidth_factor=0.6  # Linha de corte (ex: 60% da abertura média = Flat)
    ):
        """
        Retorna um array booleano indicando baixa volatilidade.
        Usa o Bollinger Bandwidth extraído do teu método original.
        """
        closes = np.array(self.ohlcv.closes)
        n = len(closes)

        if n < max(lookback, hist_window):
            return np.zeros(n, dtype=bool)

        # 1. BUSCAR AS TUAS BANDAS DE BOLLINGER (Fora do loop para performance)
        upper_band, middle_band, lower_band = self.bollinger_bands()

        # Converter para arrays numpy para evitar problemas de indexação
        upper_band = np.array(upper_band)
        middle_band = np.array(middle_band)
        lower_band = np.array(lower_band)

        # 2. CALCULAR A ABERTURA PERCENTUAL (Moeda Universal para todos os ativos)
        # Evita divisão por zero se a middle_band tiver algum valor nulo
        with np.errstate(divide='ignore', invalid='ignore'):
            bb_bandwidth = (upper_band - lower_band) / middle_band
            bb_bandwidth = np.nan_to_num(bb_bandwidth, nan=0.0)

        low_vol = np.zeros(n, dtype=bool)

        # 3. O LOOP DE VALIDAÇÃO
        for i in range(max(lookback, hist_window), n):
            # Captura o histórico da abertura deste ativo até à vela atual
            hist_bandwidth_window = bb_bandwidth[i - hist_window: i]

            avg_bandwidth_hist = np.mean(hist_bandwidth_window)
            current_bandwidth = bb_bandwidth[i]

            # REGRA DOS TEUS QUADRADOS:
            # Se a abertura atual for menor que X% da média histórica do ativo,
            # significa que o canal esmagou por completo.
            if current_bandwidth < (avg_bandwidth_hist * bandwidth_factor):
                low_vol[i] = True

        return low_vol

    def get_volatility_profile(self, atr: list[float], lookback: int = 50):
        """
        Mede a volatilidade média do ativo com base no ATR relativo.
        Retorna:
        - atr_rel (float): média do ATR/preço (ex: 0.018 = 1.8%)
        - profile (str): classificação qualitativa ("low", "medium", "high")
        """
        closes = np.array(self.ohlcv.closes)

        # evitar erro se houver poucos dados
        if len(closes) < lookback or len(atr) < lookback:
            atr_rel = atr[-1] / closes[-1] if len(atr) > 0 else 0
        else:
            atr_rel = np.mean(atr[-lookback:]) / closes[-1]

        # classificação qualitativa (ajusta conforme teu mercado)
        if atr_rel < 0.012:
            profile = "low"  # ex: BTC, ETH
            ema_spread = 0.002
        elif atr_rel < 0.025:
            profile = "medium"  # ex: BNB, AVAX
            ema_spread = 0.003
        else:
            profile = "high"  # ex: SOL, meme coins
            ema_spread = 0.004

        return atr_rel, profile, ema_spread

    def get_normalized_atr_series(self, atr, lookback=100):
        """
        Normaliza a série de ATR usando Min-Max Rolling (escala 0 a 1)
        com base no histórico recente de cada ativo.
        """
        atr_arr = np.array(atr, dtype=float)
        normalized = np.zeros_like(atr_arr)

        for i in range(len(atr_arr)):
            start_idx = max(0, i - lookback + 1)
            window = atr_arr[start_idx:i + 1]

            min_val = np.min(window)
            max_val = np.max(window)

            if max_val - min_val > 0:
                normalized[i] = (atr_arr[i] - min_val) / (max_val - min_val)
            else:
                normalized[i] = 0.5  # Valor neutro se não houver variação

        return normalized

    def classify_candles_(self):
        n = len(self.closes)
        # Inicializa o array com NEUTRAL
        candles_values = [CandleType.NEUTRAL] * n

        for i in range(0, n):
            range_candle = self.highs[i] - self.lows[i]
            if range_candle == 0:
                continue

            body = abs(self.closes[i] - self.opens[i])
            upper_wick = self.highs[i] - max(self.opens[i], self.closes[i])
            lower_wick = min(self.opens[i], self.closes[i]) - self.lows[i]

            body_ratio = body / range_candle
            upper_ratio = upper_wick / range_candle
            lower_ratio = lower_wick / range_candle

            # --- LÓGICA BULL (FECHO > ABERTURA) ---
            if self.closes[i] > self.opens[i]:
                if upper_ratio > 0.6 and body_ratio < 0.3:
                    candles_values[i] = CandleType.TOP_EXHAUSTION
                elif upper_wick > body:  # Pavio superior maior que o corpo
                    candles_values[i] = CandleType.WEAK_BULL
                elif body_ratio > 0.6:  # Pouco pavio, muito corpo
                    candles_values[i] = CandleType.STRONG_BULL
                else:
                    candles_values[i] = CandleType.BULL

            # --- LÓGICA BEAR (FECHO < ABERTURA) ---
            elif self.closes[i] < self.opens[i]:
                if lower_ratio > 0.6 and body_ratio < 0.3:
                    candles_values[i] = CandleType.BOTTOM_EXHAUSTION
                elif lower_wick > body:  # Pavio inferior maior que o corpo
                    candles_values[i] = CandleType.WEAK_BEAR
                elif body_ratio > 0.6:
                    candles_values[i] = CandleType.STRONG_BEAR
                else:
                    candles_values[i] = CandleType.BEAR

            # --- LÓGICA DOJI (FECHO == ABERTURA OU MUITO PRÓXIMO) ---
            else:
                candles_values[i] = CandleType.DOJI

        return candles_values

    def classify_candles(self):
        n = len(self.closes)
        candles_values = [CandleType.NEUTRAL] * n

        atr = self.atr()
        for i in range(0, n):
            range_candle = self.highs[i] - self.lows[i]
            if range_candle == 0:
                continue

            body = abs(self.closes[i] - self.opens[i])
            upper_wick = self.highs[i] - max(self.opens[i], self.closes[i])
            lower_wick = min(self.opens[i], self.closes[i]) - self.lows[i]

            body_ratio = body / range_candle
            upper_ratio = upper_wick / range_candle
            lower_ratio = lower_wick / range_candle

            # =========================================================================
            # 🚨 REGRA SOBERANA: AS EXAUSTÕES VÊM PRIMEIRO
            # =========================================================================
            if upper_ratio > 0.55 and body_ratio < 0.35:
                candles_values[i] = CandleType.TOP_EXHAUSTION
                continue

            elif lower_ratio > 0.55 and body_ratio < 0.35:
                candles_values[i] = CandleType.BOTTOM_EXHAUSTION
                continue

            # =========================================================================
            # FILTRO DE TAMANHO REAL (Mata as micro-velas na consolidação)
            # =========================================================================
            # Se passares o ATR, exigimos que a vela tenha pelo menos 70% do tamanho do ATR médio.
            # Se for menor que isso, ela é considerada uma vela normal (BULL/BEAR) ou NEUTRAL, nunca STRONG.
            eh_vela_relevante = True
            if atr is not None and i >= 14:
                # Se o tamanho total da vela for menor que 70% da volatilidade média recente
                if range_candle < (atr[i] * 0.7):
                    eh_vela_relevante = False

            # --- LÓGICA BULL ---
            if self.closes[i] > self.opens[i]:
                if upper_wick > body:
                    candles_values[i] = CandleType.WEAK_BULL
                # 🚨 SÓ É STRONG SE TIVER CORPO E TAMANHO REAL NO GRÁFICO
                elif body_ratio > 0.6 and eh_vela_relevante:
                    candles_values[i] = CandleType.STRONG_BULL
                else:
                    candles_values[i] = CandleType.BULL

            # --- LÓGICA BEAR ---
            elif self.closes[i] < self.opens[i]:
                if lower_wick > body:
                    candles_values[i] = CandleType.WEAK_BEAR
                # 🚨 SÓ É STRONG SE TIVER CORPO E TAMANHO REAL NO GRÁFICO
                elif body_ratio > 0.6 and eh_vela_relevante:
                    candles_values[i] = CandleType.STRONG_BEAR
                else:
                    candles_values[i] = CandleType.BEAR

            else:
                candles_values[i] = CandleType.DOJI

        return candles_values

    def check_market_context(self, signal: Signal, current_price: float) -> ModeEnum:
        # Pegar o valor mais baixo e mais alto dos últimos 100 candles
        recent_low = min(self.lows[-100:])
        recent_high = max(self.highs[-100:])

        if signal == Signal.SELL:
            distance_bottom = (current_price - recent_low) / current_price

            # Se o preço atual for quase o recorde de queda (menos de 0.5% do fundo)
            if distance_bottom < 0.005:
                return ModeEnum.CONSERVATIVE  # Estamos em "terra de ninguém", perigo de reversão
            else:
                return ModeEnum.AGGRESSIVE  # Existe um fundo anterior para buscar

        if signal == Signal.BUY:
            distance_top = (recent_high - current_price) / current_price
            if distance_top < 0.005:
                return ModeEnum.CONSERVATIVE  # Rompimento de topo, cuidado com exaustão
            else:
                return ModeEnum.AGGRESSIVE  # Caminho livre até a resistência anterior

        return ModeEnum.CONSERVATIVE

    def double_rsi(self, rsi_slow_len=21, rsi_fast_len=5, atr_fast_len=7, atr_slow_len=24, smooth_len=3):
        n = len(self.closes)
        rsi_slow, _ = self.rsi(rsi_slow_len)
        rsi_fast, _ = self.rsi(rsi_fast_len)

        atr_fast = self.atr(atr_fast_len)
        atr_slow = self.atr(atr_slow_len)

        # Limpeza e Suavização por Mediana (Para evitar jitter)
        rsi_fast_clean = np.nan_to_num(rsi_fast, nan=50.0)
        smooth_rsi_fast = [statistics.median(rsi_fast_clean[i - 2:i + 1]) for i in range(2, len(rsi_fast_clean))]
        smooth_rsi_fast = [rsi_fast_clean[0], rsi_fast_clean[1]] + smooth_rsi_fast

        highs = self.highs
        lows = self.lows
        closes = self.closes

        signal_values = [Signal.HOLD] * n
        current_state = Signal.HOLD

        # --- PARÂMETROS DE FILTRO PARA SINAIS CLAROS ---
        dead_zone_upper = 55
        dead_zone_lower = 45
        min_gap = 2.0  # Distância mínima entre Fast e Slow após cruzar
        min_momentum = 3.5  # O RSI Fast tem de ter subido X pontos no candle do sinal

        for i in range(max(2, atr_slow_len), n):
            # 1. FILTRO DE VOLATILIDADE
            volatility_is_active = atr_fast[i] > (atr_slow[i] * 0.95)

            # 2. FILTRO DE ESTICAMENTO (OVEREXTENSION)
            not_overbought = rsi_slow[i] < 75
            not_oversold = rsi_slow[i] > 25

            # 3. DETEÇÃO DE CRUZAMENTO (Usando a Mediana para maior clareza)
            # Verificamos o cruzamento da linha suavizada sobre a lenta
            cross_up = smooth_rsi_fast[i - 1] <= rsi_slow[i - 1] and smooth_rsi_fast[i] > rsi_slow[i]
            cross_down = smooth_rsi_fast[i - 1] >= rsi_slow[i - 1] and smooth_rsi_fast[i] < rsi_slow[i]

            # 4. FILTROS DE REJEIÇÃO DE "TOQUES"
            # Gap: As linhas separaram-se o suficiente?
            gap_up = (smooth_rsi_fast[i] - rsi_slow[i]) >= min_gap
            gap_down = (rsi_slow[i] - smooth_rsi_fast[i]) >= min_gap

            # Momentum: O RSI fast está a mover-se com velocidade?
            momentum_up = (smooth_rsi_fast[i] - smooth_rsi_fast[i - 1]) >= min_momentum
            momentum_down = (smooth_rsi_fast[i - 1] - smooth_rsi_fast[i]) >= min_momentum

            # Zona Morta: Evitar o ruído do meio (50)
            outside_dead_zone_up = smooth_rsi_fast[i] < dead_zone_upper  # Compra "cedo"
            outside_dead_zone_down = smooth_rsi_fast[i] > dead_zone_lower  # Venda "cedo"

            highest_prev = max(highs[i - 1], highs[i - 2])
            lowest_prev = min(lows[i - 1], lows[i - 2])

            # --- LÓGICA DE EXECUÇÃO ---
            if current_state != Signal.BUY and cross_up:
                # Validação completa: Breakout de Preço + Volatilidade + Gap + Momentum + Fora da Zona Morta
                if (closes[i] > highest_prev and volatility_is_active and
                        not_overbought and gap_up and momentum_up and outside_dead_zone_up):
                    signal_values[i] = Signal.BUY
                    current_state = Signal.BUY

            elif current_state != Signal.SELL and cross_down:
                # Validação completa para Venda
                if (closes[i] < lowest_prev and volatility_is_active and
                        not_oversold and gap_down and momentum_down and outside_dead_zone_down):
                    signal_values[i] = Signal.SELL
                    current_state = Signal.SELL

        return {
            'signals': signal_values,
            'rsi_fast': rsi_fast,
            'rsi_slow': rsi_slow,
            'smooth_rsi_fast': smooth_rsi_fast
        }

    def volume_indices_validation(self, ema_len=255) -> dict:
        n = len(self.closes)
        nvi = [1000.0] * n
        pvi = [1000.0] * n

        for i in range(1, n):
            price_change = (self.closes[i] - self.closes[i - 1]) / self.closes[i - 1]

            if self.volumes[i] < self.volumes[i - 1]:
                nvi[i] = nvi[i - 1] + (price_change * nvi[i - 1])
                pvi[i] = pvi[i - 1]
            else:
                pvi[i] = pvi[i - 1] + (price_change * pvi[i - 1])
                nvi[i] = nvi[i - 1]

        # Médias móveis para detetar a tendência do volume
        nvi_ema = self.ema_list(nvi, ema_len)

        # Validação: NVI acima da média indica acumulação institucional
        smart_money_bullish = nvi[-1] > nvi_ema[-1]

        return {
            "nvi": nvi,
            "pvi": pvi,
            "is_institutional_buy": smart_money_bullish
        }

    def double_rsi_(self, rsi_slow_len=21, rsi_fast_len=5, atr_fast_len=7, atr_slow_len=24, lookback=14):
        n = len(self.closes)
        rsi_slow, _ = self.rsi(rsi_slow_len)
        rsi_fast, _ = self.rsi(rsi_fast_len)

        ema25 = self.ema(25)
        ema50 = self.ema(50)
        ema100 = self.ema(100)

        adx = self.adx()

        atr_fast = self.atr(atr_fast_len)
        atr_slow = self.atr(atr_slow_len)

        highs = self.highs
        lows = self.lows
        closes = self.closes

        signal_values = [Signal.HOLD] * n
        current_state = Signal.HOLD

        overbought_slow = False
        oversold_slow = False
        overbought_fast = False
        oversold_fast = False

        for i in range(max(2, atr_slow_len), n):
            # --- FILTRO 1: VOLATILIDADE (ATR) ---
            volatility_is_active = atr_fast[i] > (atr_slow[i] * 0.95)

            # --- FILTRO 2: ESTICAMENTO (OVEREXTENSION) ---
            # Bloqueia compras se o mercado estiver "comprado demais" (ex: > 75)
            # Bloqueia vendas se o mercado estiver "vendido demais" (ex: < 25)
            not_overbought = rsi_slow[i] < 75
            not_oversold = rsi_slow[i] > 25

            highest_prev = max(highs[i - 1], highs[i - 2])
            lowest_prev = min(lows[i - 1], lows[i - 2])

            avg_rsi_fast = np.mean(rsi_fast[i - lookback + 1: i + 1])
            avg_rsi_slow = np.mean(rsi_slow[i - lookback + 1: i + 1])
            is_trending_up = avg_rsi_fast > avg_rsi_slow and avg_rsi_slow > 50
            is_trending_down = avg_rsi_fast < avg_rsi_slow and avg_rsi_slow < 50
            trend_up = is_trending_up and closes[i] > ema25[i] and ema25[i] > ema50[i] > ema100[i]
            trend_down = is_trending_down and closes[i] < ema25[i] and ema25[i] < ema50[i] < ema100[i]

            is_adx = adx[i] > 20

            if rsi_slow[i] >= 60:
                overbought_slow = True
                oversold_slow = False
            elif rsi_slow[i] <= 40:
                overbought_slow = False
                oversold_slow = True

            if rsi_fast[i] >= 80:
                overbought_fast = True
                oversold_fast = False
            elif rsi_fast[i] <= 20:
                overbought_fast = False
                oversold_fast = True

            # --- GATILHOS E BREAKOUTS ---
            cross_up = rsi_fast[i - 1] <= rsi_slow[i - 1] and rsi_fast[i] > rsi_slow[i]
            cross_down = rsi_fast[i - 1] >= rsi_slow[i - 1] and rsi_fast[i] < rsi_slow[i]

            # --- LÓGICA DE INVERSÃO ---
            if cross_up:
                # Agora validamos se NÃO está esticado antes de comprar
                # if closes[i] > highest_prev and volatility_is_active and not_overbought:
                if is_adx and is_trending_up:
                    oversold_slow = False
                    oversold_fast = False
                    signal_values[i] = Signal.BUY
                    current_state = Signal.BUY

            elif cross_down:
                # Agora validamos se NÃO está esticado antes de vender
                # if closes[i] < lowest_prev and volatility_is_active and not_oversold:
                if is_adx and is_trending_down:
                    overbought_slow = False
                    overbought_fast = False
                    signal_values[i] = Signal.SELL
                    current_state = Signal.SELL

        return {
            'signals': signal_values,
            'rsi_fast': rsi_fast,
            'rsi_slow': rsi_slow,
            'ema25': ema25,
            'ema50': ema50,
            'ema100': ema100,
        }

    def ema_list(self, data, period) -> np.ndarray:
        """
        Calcula a Média Móvel Exponencial (EMA) sobre qualquer array de dados.
        Fórmula: EMA = (Preço - EMA_anterior) * Multiplicador + EMA_anterior
        """
        data = np.array(data)
        n = len(data)
        ema = np.full(n, np.nan)  # Começamos tudo com nan em vez de 0

        # Encontrar o primeiro índice que não é nan e não é zero
        start_idx = 0
        for i in range(n):
            if not np.isnan(data[i]) and data[i] != 0:
                start_idx = i
                break

        if start_idx >= n:
            return ema

        alpha = 2 / (period + 1)

        # O primeiro valor válido da EMA é o primeiro valor real do dado
        ema[start_idx] = data[start_idx]

        # Cálculo iterativo a partir do ponto de dados real
        for i in range(start_idx + 1, n):
            # Se o dado atual for nan, mantemos o anterior
            if np.isnan(data[i]):
                ema[i] = ema[i - 1]
            else:
                ema[i] = (data[i] - ema[i - 1]) * alpha + ema[i - 1]

        return ema

    def calculate_power_oscillator(self, period=20):
        closes = np.array(self.closes)
        volumes = np.array(self.ohlcv.volumes)
        n = len(closes)

        # 1. Delta Preço com Direção
        delta_p = np.diff(closes, prepend=closes[0])

        # 2. Força Bruta (Preço * Volume) - Esta é a "Energia" do movimento
        energy = delta_p * volumes

        # 3. Normalização para a escala -100 a 100
        # Usamos o maior pico de energia do período para definir o que é 100%
        oscillator = np.zeros(n)
        for i in range(period, n):
            window = energy[i - period + 1: i + 1]
            max_abs_energy = np.max(np.abs(window))

            if max_abs_energy != 0:
                oscillator[i] = (energy[i] / max_abs_energy) * 100
            else:
                oscillator[i] = 0

        # 4. Suavização (Opcional, mas recomendado para evitar ruído)
        return self.ema_list(oscillator, 5)

    def multi_ema_trend(self, ema_slow_len=34, ema_mid_len=20, ema_fast_len=6):
        n = len(self.closes)
        ema_slow = self.ema(ema_slow_len)
        ema_mid = self.ema(ema_mid_len)
        ema_fast = self.ema(ema_fast_len)
        closes = self.closes
        opens = self.opens
        volumes = np.array(self.ohlcv.volumes)

        direction = np.zeros(n)
        gap_pct = np.zeros(n)
        angles = np.zeros(n)  # Nova lista para os graus
        delta_price = np.diff(closes, prepend=closes[0])
        delta_vol = np.where(closes > np.roll(closes, 1), volumes, -volumes)
        avg_delta_price = self.ema_list(np.abs(delta_price), 10)

        # Precisamos de um lookback para calcular a inclinação (ex: 3 candles)
        lookback = 3

        for i in range(lookback, n):
            # 1. Calcular o Gap Percentual (Saúde do leque)
            diff = abs(ema_mid[i] - ema_slow[i])
            gap_pct[i] = (diff / ema_slow[i]) * 100

            # 2. CALCULAR O ÂNGULO (Offset em graus)
            # delta_y: variação do preço da EMA lenta
            # delta_x: variação do tempo (candles)
            delta_y = ema_slow[i] - ema_slow[i - lookback]
            delta_x = lookback

            # Normalização: Ajustamos o delta_y para que o ângulo não dependa do preço nominal
            # Usamos 0.1% do preço como unidade base de movimento
            scaling_factor = ema_slow[i] * 0.001

            # math.atan2(y, x) retorna radianos, convertemos para graus
            angle_rad = math.atan2(delta_y / scaling_factor, delta_x)
            angles[i] = math.degrees(angle_rad)

            # 3. Definir Direção
            if ema_fast[i] > ema_mid[i] and ema_mid[i] > ema_slow[i]:
                direction[i] = 1
            elif ema_fast[i] < ema_mid[i] and ema_mid[i] < ema_slow[i]:
                direction[i] = -1

        return {
            'slow_band': ema_slow,
            'mid_band': ema_mid,
            'fast_band': ema_fast,
            'direction': direction,
            'gap_pct': gap_pct,
            'angle': angles,  # Agora o bot sabe a inclinação exata
            'delta_vol': delta_vol,
            'delta_price': delta_price
        }

    def calculate_efficiency_ratio(self, period=14):
        closes = np.array(self.closes)
        n = len(closes)
        er = np.zeros(n)

        for i in range(period, n):
            # 1. Mudança líquida (Distância do ponto A ao B)
            net_change = abs(closes[i] - closes[i - period])

            # 2. Volatilidade total (Soma de todos os 'passos' individuais)
            # abs(fecho_atual - fecho_anterior)
            volatility = np.sum(np.abs(np.diff(closes[i - period: i + 1])))

            if volatility != 0:
                er[i] = net_change / volatility
            else:
                er[i] = 0

        return er

    def efficiency_ratio(self, period: int = 10) -> list[float]:
        """
        Calcula o Kaufman's Efficiency Ratio (ER).
        Variará sempre entre 0 (mercado puramente lateral/ruído) e 1 (tendência perfeita em linha reta).
        """
        s = pd.Series(self.closes)

        # 1. Numerador: Movimento líquido absoluto entre a vela atual e há 'period' velas atrás
        net_change = (s - s.shift(period)).abs()

        # 2. Denominador: Soma dos movimentos absolutos vela a vela na mesma janela (o caminho ziguezagueante)
        sum_changes = s.diff().abs().rolling(window=period).sum()

        # 3. Cálculo do ER (protegendo contra divisão por zero se o mercado estiver totalmente congelado)
        er = net_change / sum_changes
        er = er.fillna(0.0)

        return er.tolist()
