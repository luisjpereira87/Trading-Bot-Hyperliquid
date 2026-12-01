"""
Estratégia: reteste de EMA em tendência, velas de 15 min (long e short).

  Regime  : LONG  -> fecho > EMA(800) e EMA(200) > EMA(800)   (~ EMA200/EMA50 de 1h)
            SHORT -> fecho < EMA(800) e EMA(200) < EMA(800)
  Gatilho : recuo (long) / repique (short) à zona EMA20/EMA50 sem a perder no fecho,
            e vela de confirmação:
              long : fecho > EMA20 e > máximo da vela anterior
              short: fecho < EMA20 e < mínimo da vela anterior
  Stop    : entrada -/+ stop_atr * ATR(1h)   (ATR de velas de 1h JÁ FECHADAS)
  TP      : entrada +/- tp_r * risco
  Filtros : risco% >= min_risk_over_cost * custo ida-e-volta; cooldown

Tudo é causal: o sinal na vela i só usa dados até à vela i (prefixo-invariante).
Assume `Signal` (BUY/SELL/HOLD) já importado no teu código.
  BUY  = abrir long  (SL abaixo, TP acima)
  SELL = abrir short (SL acima,  TP abaixo)
"""


# ------------------------------------------------------------ auxiliares
def _ema(values, period):
    k = 2.0 / (period + 1)
    out, prev = [], None
    for v in values:
        prev = v if prev is None else prev + k * (v - prev)
        out.append(prev)
    return out


def _atr_wilder(highs, lows, closes, period):
    n = len(closes)
    out = [None] * n
    if n < period + 1:
        return out
    tr = [highs[0] - lows[0]]
    for i in range(1, n):
        tr.append(max(highs[i] - lows[i],
                      abs(highs[i] - closes[i - 1]),
                      abs(lows[i] - closes[i - 1])))
    val = sum(tr[:period]) / period
    out[period - 1] = val
    for i in range(period, n):
        val = (val * (period - 1) + tr[i]) / period
        out[i] = val
    return out


def _aggregate(highs, lows, closes, n):
    """Agrega n velas por posição (bloco k = velas n*k .. n*k+n-1).
    Só devolve blocos completos. Alinha o início dos dados a uma hora cheia
    para o bloco coincidir com as velas reais de 1h."""
    m = len(closes) // n
    h = [max(highs[k * n:(k + 1) * n]) for k in range(m)]
    l = [min(lows[k * n:(k + 1) * n]) for k in range(m)]
    c = [closes[(k + 1) * n - 1] for k in range(m)]
    return h, l, c


# -------------------------------------------------------------- método
def analyze_candles_history(
        self,
        enable_long: bool = True,
        enable_short: bool = True,
        ema_regime_fast: int = 200,
        ema_regime_slow: int = 800,
        ema_a: int = 20,
        ema_b: int = 50,
        retest_window: int = 6,       # velas onde o recuo pode ter ocorrido
        tf_factor: int = 4,           # 4 x 15m = 1h
        atr_period: int = 14,
        stop_atr: float = 2.0,
        tp_r: float = 3.0,
        cost_roundtrip_pct: float = 0.003,   # AJUSTA à tua corretora
        min_risk_over_cost: float = 3.0,
        cooldown_bars: int = 8,
):
    closes = [float(x) for x in self.closes]
    highs = [float(x) for x in self.highs]
    lows = [float(x) for x in self.lows]
    n = len(closes)

    signals = [Signal.HOLD] * n
    stops = [0.0] * n
    tps = [0.0] * n
    funnel = {f"{t}_{k}": 0 for t in ("long", "short")
              for k in ("regime", "retest", "confirmed", "cost_ok", "signals")}
    self.last_funnel = funnel

    warmup = ema_regime_slow + tf_factor * (atr_period + 2)
    if n <= warmup:
        return signals, stops, tps

    e_fast = _ema(closes, ema_regime_fast)
    e_slow = _ema(closes, ema_regime_slow)
    e_a = _ema(closes, ema_a)
    e_b = _ema(closes, ema_b)

    hh, hl, hc = _aggregate(highs, lows, closes, tf_factor)
    atr_1h = _atr_wilder(hh, hl, hc, atr_period)

    last_signal = -10 ** 9
    for i in range(warmup, n):
        c = closes[i]

        # 1) REGIME (long e short são mutuamente exclusivos)
        if c > e_slow[i] and e_fast[i] > e_slow[i]:
            side = 1
        elif c < e_slow[i] and e_fast[i] < e_slow[i]:
            side = -1
        else:
            continue
        if (side == 1 and not enable_long) or (side == -1 and not enable_short):
            continue
        tag = "long" if side == 1 else "short"
        funnel[tag + "_regime"] += 1

        # 2) RECUO / REPIQUE à zona EMA20/EMA50 sem a perder no fecho
        touched, broke = False, False
        for j in range(i - retest_window, i + 1):
            if side == 1:
                if lows[j] <= max(e_a[j], e_b[j]):
                    touched = True
                if closes[j] < min(e_a[j], e_b[j]):
                    broke = True
            else:
                if highs[j] >= min(e_a[j], e_b[j]):
                    touched = True
                if closes[j] > max(e_a[j], e_b[j]):
                    broke = True
        if not touched or broke:
            continue
        funnel[tag + "_retest"] += 1

        # 3) CONFIRMAÇÃO
        if side == 1:
            ok = c > e_a[i] and c > highs[i - 1]
        else:
            ok = c < e_a[i] and c < lows[i - 1]
        if not ok:
            continue
        funnel[tag + "_confirmed"] += 1

        # 4) ATR de 1h usando apenas blocos de 1h já fechados até à vela i
        done = (i + 1) // tf_factor
        a = atr_1h[done - 1] if done >= 1 else None
        if a is None or a <= 0:
            continue

        risk = stop_atr * a
        sl = c - side * risk
        if (risk / c) < min_risk_over_cost * cost_roundtrip_pct:
            continue
        funnel[tag + "_cost_ok"] += 1

        # 5) COOLDOWN
        if i - last_signal < cooldown_bars:
            continue
        last_signal = i

        signals[i] = Signal.BUY if side == 1 else Signal.SELL
        stops[i] = sl
        tps[i] = c + side * tp_r * risk
        funnel[tag + "_signals"] += 1

    return signals, stops, tps


# --------------------------------------------- avaliação rápida em R
def _stats(R, bars, risks):
    if not R:
        return {"n_trades": 0}
    wins = [r for r in R if r > 0]
    losses = [r for r in R if r <= 0]
    cum, peak, dd = 0.0, 0.0, 0.0
    for r in R:
        cum += r
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return {
        "n_trades": len(R),
        "win_rate": round(len(wins) / len(R), 3),
        "expectancy_R": round(sum(R) / len(R), 3),
        "avg_win_R": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss_R": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "profit_factor": round(sum(wins) / -sum(losses), 2) if losses and sum(losses) < 0 else None,
        "max_dd_R": round(dd, 2),
        "avg_risk_pct": round(100 * sum(risks) / len(risks), 2),
        "avg_bars": round(sum(bars) / len(bars), 1),
    }


def quick_eval_R(opens, highs, lows, closes, signals, stops, tps,
                 fee=0.001, slippage=0.0005, entry="next_open",
                 buy=None, sell=None, side="both", return_trades=False,
                 allow_overlap=False):
    """Simula SL/TP fixos (sem trailing e sem funding) para medir a expectância.
    Entrada na abertura da vela seguinte (realista) ou no fecho do sinal.
    SL e TP na mesma vela -> assume SL primeiro. Uma posição de cada vez.
    side: "both", "long" ou "short". Fee=0 e slippage=0 dão o resultado BRUTO.
    Devolve métricas globais + 'by_side' com long e short separados.
    allow_overlap=True avalia CADA sinal de forma independente, mesmo com outro trade
    aberto (dá mais amostras para diagnóstico, mas trades sobrepostos são correlacionados;
    não uses essas métricas como desempenho real)."""
    enum = type(signals[0])
    buy = buy if buy is not None else enum.BUY
    sell = sell if sell is not None else getattr(enum, "SELL", None)
    n = len(closes)
    trades = []          # (direção, R, barras, risco%)
    next_free = 0
    for i in range(n - 1):
        if i < next_free and not allow_overlap:
            continue
        if signals[i] == buy and side in ("both", "long"):
            d = 1
        elif sell is not None and signals[i] == sell and side in ("both", "short"):
            d = -1
        else:
            continue
        sl, tp = stops[i], tps[i]
        px = opens[i + 1] if entry == "next_open" else closes[i]
        ent = px * (1 + d * slippage)             # long paga mais, short vende mais baixo
        risk = d * (ent - sl)
        if risk <= 0 or d * (tp - ent) <= 0:
            continue
        ex, k = None, None
        for j in range(i + 1, n):
            if d == 1:
                if lows[j] <= sl:
                    ex, k = min(opens[j], sl), j
                    break
                if highs[j] >= tp:
                    ex, k = tp, j
                    break
            else:
                if highs[j] >= sl:
                    ex, k = max(opens[j], sl), j
                    break
                if lows[j] <= tp:
                    ex, k = tp, j
                    break
        if ex is None:
            ex, k = closes[-1], n - 1
        ex_eff = ex * (1 - d * slippage)
        pnl = d * (ex_eff - ent) - fee * (ent + ex_eff)
        trades.append((d, pnl / risk, k - i, risk / ent, i, pnl / ent))
        next_free = k

    def pick(dirn=None):
        t = [x for x in trades if dirn is None or x[0] == dirn]
        return _stats([x[1] for x in t], [x[2] for x in t], [x[3] for x in t])

    out = pick()
    out["by_side"] = {"long": pick(1), "short": pick(-1)}
    if return_trades:
        out["trades"] = [{"i": x[4], "dir": x[0], "R": round(x[1], 4), "ret": round(x[5], 6)} for x in trades]
    return out


# ------------------------------------- que TP é alcançável? (grelha de TP)
def tp_grid(opens, highs, lows, closes, signals, stops, ks=(1.0, 1.5, 2.0, 3.0),
            fee=0.00045, slippage=0.0002, buy=None, sell=None):
    """Para os MESMOS sinais e stops, varia só a distância do TP (em R) e mede:
      hit_rate   : fração de trades que acaba em lucro (≈ chega ao TP)
      benchmark  : 1/(1+k) = taxa de acerto esperada SEM edge, num mercado sem drift
      expectancy : expectância líquida em R (SL e TP fixos, sem trailing)
    Se hit_rate ≈ benchmark, a entrada não acrescenta nada. Se hit_rate fica
    claramente acima e a expectância líquida é > 0, há edge nessa distância de TP.
    Defaults de custos: perps da Hyperliquid, escalão base, como taker."""
    enum = type(signals[0])
    buy = buy if buy is not None else enum.BUY
    sell = sell if sell is not None else getattr(enum, "SELL", None)
    out = []
    for k in ks:
        tps = [0.0] * len(closes)
        for i, s in enumerate(signals):
            if s == buy:
                d = 1
            elif sell is not None and s == sell:
                d = -1
            else:
                continue
            tps[i] = closes[i] + d * k * abs(closes[i] - stops[i])
        r = quick_eval_R(opens, highs, lows, closes, signals, stops, tps,
                         fee=fee, slippage=slippage, buy=buy, sell=sell)
        out.append({
            "tp_R": k,
            "n_trades": r["n_trades"],
            "hit_rate": r.get("win_rate"),
            "benchmark": round(1 / (1 + k), 3),
            "expectancy_R": r.get("expectancy_R"),
            "avg_bars": r.get("avg_bars"),
        })
    return out


# ------------------------------- a tendência está a esgotar-se? (medidas)
def signal_features(opens, highs, lows, closes, signals, buy=None, sell=None,
                    ema_regime_fast=200, ema_regime_slow=800, tf_factor=4,
                    atr_period=14, look=96):
    """Para cada sinal, calcula medidas de maturidade/esgotamento da tendência
    usando SÓ dados até à vela do sinal. Todas são normalizadas pelo ATR de 1h e
    orientadas pela direção do trade (positivo = a favor da tendência).
      ext_atr             : distância do preço à EMA lenta (em ATR). Alto = esticado.
      regime_age_h        : horas desde que o regime atual começou. Alto = tendência velha.
      slope_atr           : subida da EMA rápida nas últimas `look` velas (24h por defeito).
      gap_change_atr      : variação da distância EMA rápida-EMA lenta. Negativo = a fechar.
      accel_atr           : momento atual menos o momento anterior. Negativo = a desacelerar.
      pullback_depth_atr  : profundidade do recuo face ao extremo recente. Alto = recuo fundo.
      er                  : eficiência (Kaufman) nas últimas `look` velas = |variação líquida| / caminho
                            percorrido. Perto de 0 = mercado lateral (vai e vem); perto de 1 = linha reta.
      gap_level_atr       : distância EMA rápida - EMA lenta, em ATR. Baixo = EMAs coladas (sem tendência).
      range_atr           : amplitude (máx - mín) das últimas `look` velas, em ATR. Baixo = mercado comprimido.
    Devolve {índice_do_sinal: {medidas}}."""
    enum = type(signals[0])
    buy = buy if buy is not None else enum.BUY
    sell = sell if sell is not None else getattr(enum, "SELL", None)
    n = len(closes)
    e_fast = _ema(closes, ema_regime_fast)
    e_slow = _ema(closes, ema_regime_slow)
    hh, hl, hc = _aggregate(highs, lows, closes, tf_factor)
    atr_1h = _atr_wilder(hh, hl, hc, atr_period)

    age, prev = [0] * n, 0
    for i in range(n):
        if closes[i] > e_slow[i] and e_fast[i] > e_slow[i]:
            side = 1
        elif closes[i] < e_slow[i] and e_fast[i] < e_slow[i]:
            side = -1
        else:
            side = 0
        age[i] = (age[i - 1] + 1 if (i > 0 and side == prev) else 1) if side else 0
        prev = side

    out = {}
    for i in range(2 * look, n):
        if signals[i] == buy:
            d = 1
        elif sell is not None and signals[i] == sell:
            d = -1
        else:
            continue
        done = (i + 1) // tf_factor
        a = atr_1h[done - 1] if done >= 1 else None
        if a is None or a <= 0:
            continue
        mom_now = d * (closes[i] - closes[i - look])
        mom_prev = d * (closes[i - look] - closes[i - 2 * look])
        extreme = max(highs[i - look + 1:i + 1]) if d == 1 else min(lows[i - look + 1:i + 1])
        gap_now = d * (e_fast[i] - e_slow[i]) / a
        path = sum(abs(closes[k] - closes[k - 1]) for k in range(i - look + 1, i + 1))
        gap_before = d * (e_fast[i - look] - e_slow[i - look]) / a
        out[i] = {
            "dir": d,
            "ext_atr": d * (closes[i] - e_slow[i]) / a,
            "regime_age_h": age[i] * 15 / 60,
            "slope_atr": d * (e_fast[i] - e_fast[i - look]) / a,
            "gap_change_atr": gap_now - gap_before,
            "accel_atr": (mom_now - mom_prev) / a,
            "pullback_depth_atr": d * (extreme - closes[i]) / a,
            "er": (abs(closes[i] - closes[i - look]) / path) if path > 0 else 0.0,
            "gap_level_atr": gap_now,
            "range_atr": (max(highs[i - look + 1:i + 1]) - min(lows[i - look + 1:i + 1])) / a,
        }
    return out


def feature_report(features, trades, min_per_bucket=8):
    """Junta as medidas com o resultado de cada trade (em R) e, para cada medida,
    divide os trades em tercis (baixo/médio/alto) e mostra nº, taxa de acerto e
    expectância em R. Uma medida só serve se os tercis forem claramente diferentes
    E isso se repetir noutros ativos e períodos. `trades` vem de
    quick_eval_R(..., return_trades=True)["trades"]."""
    rows = [(features[t["i"]], t["R"], t.get("pnl")) for t in trades if t["i"] in features]
    if len(rows) < 3 * min_per_bucket:
        return {"aviso": f"poucos trades ({len(rows)}): precisas de mais dados"}
    report = []
    for name in next(iter(features.values())):
        if name == "dir":
            continue
        ordered = sorted(rows, key=lambda r: r[0][name])
        k = len(ordered) // 3
        buckets = [ordered[:k], ordered[k:2 * k], ordered[2 * k:]]
        report.append({
            "medida": name,
            "tercis (baixo, médio, alto)": [
                {"n": len(b),
                 "valor_mediano": round(sorted(r[0][name] for r in b)[len(b) // 2], 2),
                 "acerto": round(sum(1 for r in b if r[1] > 0) / len(b), 3),
                 "exp_R": round(sum(r[1] for r in b) / len(b), 3),
                 **({"pnl_total": round(sum(r[2] for r in b), 1),
                     "pnl_medio": round(sum(r[2] for r in b) / len(b), 2)}
                    if all(r[2] is not None for r in b) else {})}
                for b in buckets],
        })
    return report


# ----------------------------- filtro opcional de fim de tendência (A/B)
def exhaustion_filter(opens, highs, lows, closes, signals, stops, tps,
                      buy=None, sell=None, look=96,
                      max_ext_atr=None,          # veta se o preço está esticado demais face à EMA lenta
                      max_regime_age_h=None,     # veta se o regime já dura demasiadas horas
                      min_slope_atr=None,        # veta se a EMA rápida quase não sobe/desce
                      min_gap_change_atr=None,   # veta se as EMAs não estão a abrir o suficiente
                      min_accel_atr=None,        # veta se o momento está a desacelerar demais
                      max_pullback_atr=None,     # veta se o recuo é demasiado fundo
                      min_er=None,               # veta mercado lateral (eficiência abaixo deste valor)
                      min_gap_level_atr=None):   # veta EMAs coladas (distância abaixo deste valor)
    """Pós-filtro sobre os sinais já gerados. Todos os limiares a None = sem filtro
    (devolve os sinais iguais). Usa só dados até à vela do sinal (causal).
    Devolve (signals, stops, tps, n_vetados). Define os limiares a partir do
    feature_report (tercis) num período e confirma noutro; os valores de exemplo
    não são recomendações."""
    enum = type(signals[0])
    hold = enum.HOLD
    feats = signal_features(opens, highs, lows, closes, signals,
                            buy=buy, sell=sell, look=look)
    s2, sl2, tp2 = list(signals), list(stops), list(tps)
    vetoed = 0
    for i, f in feats.items():
        veto = (
            (max_ext_atr is not None and f["ext_atr"] > max_ext_atr) or
            (max_regime_age_h is not None and f["regime_age_h"] > max_regime_age_h) or
            (min_slope_atr is not None and f["slope_atr"] < min_slope_atr) or
            (min_gap_change_atr is not None and f["gap_change_atr"] < min_gap_change_atr) or
            (min_accel_atr is not None and f["accel_atr"] < min_accel_atr) or
            (max_pullback_atr is not None and f["pullback_depth_atr"] > max_pullback_atr) or
            (min_er is not None and f["er"] < min_er) or
            (min_gap_level_atr is not None and f["gap_level_atr"] < min_gap_level_atr)
        )
        if veto:
            s2[i], sl2[i], tp2[i] = hold, 0.0, 0.0
            vetoed += 1
    return s2, sl2, tp2, vetoed


# -------------------- as piores entradas distinguem-se nalguma medida?
def worst_trades_profile(features, trades, n=10, min_trades=20):
    """Para os n piores trades (menor R), mostra em que PERCENTIL cada medida
    se situa face a todos os trades (0 = o valor mais baixo de todos, 100 = o mais alto).
    Se os piores trades se concentram num extremo de alguma medida (média do percentil
    perto de 100 ou de 0), essa medida pode servir de filtro. Se a média fica por volta
    de 50, a medida não os distingue e o filtro não os apanha.
    Referência: a média dos percentis de n trades ao acaso varia ~29/sqrt(n) pontos em
    torno de 50 (n=10: ±9). Só valores claramente fora de 35-65 merecem atenção, e
    precisam de confirmação noutros ativos e períodos.
    `trades` vem de quick_eval_R(..., return_trades=True)["trades"]."""
    rows = [(t, features[t["i"]]) for t in trades if t["i"] in features]
    if len(rows) < max(n, min_trades):
        # devolve sempre as mesmas chaves, para o código que chama não rebentar
        return {"aviso": f"poucos trades com medidas ({len(rows)}); precisas de pelo menos {max(n, min_trades)}",
                "n_trades": len(rows), "n_piores": 0,
                "percentil_medio_dos_piores": None, "detalhe": []}
    names = [k for k in rows[0][1] if k != "dir"]
    sorted_vals = {nm: sorted(f[nm] for _, f in rows) for nm in names}
    worst = sorted(rows, key=lambda r: r[0]["R"])[:n]
    detail = []
    for t, f in worst:
        pct = {nm: round(100 * sum(1 for v in sorted_vals[nm] if v <= f[nm]) / len(rows))
               for nm in names}
        detail.append({"i": t["i"], "dir": f["dir"], "R": t["R"], "pnl": t.get("pnl"), "percentis": pct})
    summary = {nm: round(sum(d["percentis"][nm] for d in detail) / len(detail)) for nm in names}
    return {"n_trades": len(rows), "n_piores": n,
            "percentil_medio_dos_piores": summary, "detalhe": detail}


# ------------------- onde muda o desempenho? (varredura de limiar por medida)
def threshold_scan(features, trades, name, thresholds, group_fn=None, tp_r=3.0, episode_fn=None):
    """Para cada limiar T compara os sinais com `name` > T (acima) e <= T (abaixo):
    n, taxa de acerto, expectância em R e z da taxa de acerto face à referência
    1/(1+tp_r) (sem edge). group_fn(chave_do_sinal) -> rótulo (ex.: o ativo ou a
    metade do período) repete o grupo 'acima' por rótulo, para veres se o efeito
    se repete. episode_fn(chave, medidas) -> id do episódio (ex.: onde o regime começou):
    acrescenta o nº de episódios independentes e a expectância média por episódio, porque
    sinais do mesmo episódio partilham o mesmo caminho de preço (amostra efetiva menor).
    `trades` vem de quick_eval_R(..., return_trades=True)['trades'].
    Cuidado: comparar muitos limiares e medidas gera falsos positivos; valida
    sempre noutros ativos/períodos antes de usares um limiar."""
    import math
    rows = [(t["i"], features[t["i"]][name], t["R"], t.get("pnl")) for t in trades if t["i"] in features]
    bench = 1 / (1 + tp_r)

    def agg(sub):
        n = len(sub)
        if n == 0:
            return {"n": 0}
        hit = sum(1 for x in sub if x[2] > 0) / n
        res = {"n": n, "acerto": round(hit, 3),
               "exp_R": round(sum(x[2] for x in sub) / n, 3),
               "z": round((hit - bench) / math.sqrt(bench * (1 - bench) / n), 1)}
        if all(x[3] is not None for x in sub):
            res["pnl_total"] = round(sum(x[3] for x in sub), 1)
            res["pnl_medio"] = round(sum(x[3] for x in sub) / n, 2)
        if episode_fn:
            eps = {}
            for x in sub:
                eps.setdefault(episode_fn(x[0], features[x[0]]), []).append(x[2])
            res["episodios"] = len(eps)
            res["exp_R_por_episodio"] = round(sum(sum(v) / len(v) for v in eps.values()) / len(eps), 3)
        return res

    out = []
    for T in thresholds:
        item = {"limiar": T,
                "acima": agg([x for x in rows if x[1] > T]),
                "abaixo": agg([x for x in rows if x[1] <= T])}
        if group_fn:
            grupos = sorted({group_fn(x[0]) for x in rows})
            item["acima_por_grupo"] = {g: agg([x for x in rows if x[1] > T and group_fn(x[0]) == g])
                                       for g in grupos}
            item["abaixo_por_grupo"] = {g: agg([x for x in rows if x[1] <= T and group_fn(x[0]) == g])
                                        for g in grupos}
        out.append(item)
    return out


# ------------- simulador das regras de saída do bot (momentum + escada + TP 5%)
LADDER_PADRAO = ((0.02, 0.015), (0.01, 0.006), (0.004, 0.001), (0.002, 0.0))


def _ladder_secure(p, tiers, wake, giveback, dynamic=True):
    """Lucro a garantir (fração do preço, ou múltiplos de R se as unidades forem R) para um PnL p.
    None = não mexer. Abaixo de `wake` não faz nada; até ao maior alvo usa a tabela; acima,
    garante (1 - giveback) do PnL (dynamic=True) ou mantém o último degrau (dynamic=False)."""
    if p < wake:
        return None
    if p <= tiers[0][0]:
        for target, secure in tiers:
            if p >= target:
                return secure
    return p * (1 - giveback) if dynamic else tiers[0][1]


def quick_eval_exits(opens, highs, lows, closes, signals, stops, tps,
                     fee=0.00045, slippage=0.0002, buy=None, sell=None, side="both",
                     momentum=True, mom_activation=0.006, mom_giveback=0.0025,
                     ladder=True, ladder_wake=0.008, ladder_tiers=LADDER_PADRAO,
                     ladder_giveback=0.30, tp_after_ladder=0.05, eval_mode="close",
                     units="pct", ladder_dynamic=True, pause_after_sl=0):
    """Simula as regras de saída do teu bot sobre os sinais, uma posição de cada vez:
      SL e TP do sinal (ordens na exchange; SL primeiro se ambos na mesma vela);
      momentum: com pico >= mom_activation, fecha a mercado se o PnL recuar mom_giveback do pico;
      escada: sobe o SL para entrada*(1+/-secure) conforme o PnL (só sobe) e, na 1.ª subida,
      substitui o TP por tp_after_ladder (None = mantém o TP do sinal). SEM timeout.
    eval_mode='close': momentum e escada avaliados ao fecho de cada vela (backtest típico);
    eval_mode='intrabar': pior caso ~tick a tick (pico pelas máximas/mínimas da vela, o recuo
    pode ocorrer na própria vela). Efeitos da escada aplicam-se a partir da vela seguinte.
    units='pct': limiares em fração do preço (como no bot). units='R': limiares em múltiplos do
    risco inicial do trade (mom_activation=1.0 => +1R; tiers/wake/tp_after_ladder também em R).
    pause_after_sl=N: depois de uma saída em prejuízo pelo SL, ignora sinais durante N velas
    (testa se reduzir as reentradas seguidas na mesma zona ajuda).
    Devolve estatísticas + 'trades' [{i, dir, R, ret, motivo, barras}] e 'motivos'."""
    enum = type(signals[0])
    buy = buy if buy is not None else enum.BUY
    sell = sell if sell is not None else getattr(enum, "SELL", None)
    n = len(closes)
    out_trades, next_free = [], 0
    for i in range(n - 1):
        if i < next_free:
            continue
        if signals[i] == buy and side in ("both", "long"):
            d = 1
        elif sell is not None and signals[i] == sell and side in ("both", "short"):
            d = -1
        else:
            continue
        sl0, tp0 = stops[i], tps[i]
        ent = opens[i + 1] * (1 + d * slippage)
        risk = d * (ent - sl0)
        if risk <= 0 or d * (tp0 - ent) <= 0:
            continue
        sc = risk / ent if units == "R" else 1.0            # converte limiares em R para fração do preço
        m_act, m_gb, l_wake = mom_activation * sc, mom_giveback * sc, ladder_wake * sc
        tiers = tuple((t_ * sc, s_ * sc) for t_, s_ in ladder_tiers)
        tp_ov = tp_after_ladder * sc if tp_after_ladder else None
        sl, tp, peak, last_adj = sl0, tp0, 0.0, None
        ex = k = motivo = None
        for j in range(i + 1, n):
            if d == 1:
                if lows[j] <= sl:
                    ex, k, motivo = min(opens[j], sl), j, "SL"
                    break
                if highs[j] >= tp:
                    ex, k, motivo = tp, j, "TP"
                    break
            else:
                if highs[j] >= sl:
                    ex, k, motivo = max(opens[j], sl), j, "SL"
                    break
                if lows[j] <= tp:
                    ex, k, motivo = tp, j, "TP"
                    break
            if eval_mode == "close":
                p_now = d * (closes[j] - ent) / ent
                peak = max(peak, p_now)
                if momentum and peak >= m_act and peak - p_now >= m_gb:
                    ex, k, motivo = closes[j], j, "MOMENTUM"
                    break
                p_lad = p_now
            else:
                fav = highs[j] if d == 1 else lows[j]
                adv = lows[j] if d == 1 else highs[j]
                peak = max(peak, d * (fav - ent) / ent)
                if momentum and peak >= m_act and peak - d * (adv - ent) / ent >= m_gb:
                    ex, k, motivo = ent * (1 + d * (peak - m_gb)), j, "MOMENTUM"
                    break
                p_lad = peak
            if ladder:
                adj = _ladder_secure(p_lad, tiers, l_wake, ladder_giveback, ladder_dynamic)
                if adj is not None and (last_adj is None or adj > last_adj):
                    last_adj = adj
                    new_sl = ent * (1 + d * adj)
                    if d * (new_sl - sl) > 0:
                        sl = new_sl
                    if tp_ov:
                        tp = ent * (1 + d * tp_ov)
        if ex is None:
            ex, k, motivo = closes[-1], n - 1, "FIM"
        ex_eff = ex * (1 - d * slippage)
        pnl = d * (ex_eff - ent) - fee * (ent + ex_eff)
        out_trades.append({"i": i, "dir": d, "R": round(pnl / risk, 4), "ret": round(pnl / ent, 6),
                           "motivo": motivo, "barras": k - i, "risk_pct": risk / ent,
                           "entrada": ent, "saida": ex, "j": k})
        next_free = k + (pause_after_sl if (motivo == "SL" and pnl < 0) else 0)
    res = _stats([t["R"] for t in out_trades], [t["barras"] for t in out_trades],
                 [t["risk_pct"] for t in out_trades])
    res["trades"] = out_trades
    res["motivos"] = {}
    for t in out_trades:
        res["motivos"][t["motivo"]] = res["motivos"].get(t["motivo"], 0) + 1
    return res


# ---------------------- estratégia 2: extremo das bandas de Bollinger + gatilho RSI
def _rolling_mean_std(values, n):
    """Média e desvio-padrão (populacional, como no TradingView) das últimas n velas."""
    import math
    out_m, out_s = [None] * len(values), [None] * len(values)
    s1 = s2 = 0.0
    for i, v in enumerate(values):
        s1 += v
        s2 += v * v
        if i >= n:
            u = values[i - n]
            s1 -= u
            s2 -= u * u
        if i >= n - 1:
            mean = s1 / n
            out_m[i] = mean
            out_s[i] = math.sqrt(max(s2 / n - mean * mean, 0.0))
    return out_m, out_s


def _rsi_wilder(closes, period=14):
    n = len(closes)
    out = [50.0] * n
    if n <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        gains += max(ch, 0.0)
        losses += max(-ch, 0.0)
    ag, al = gains / period, losses / period
    out[period] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    for i in range(period + 1, n):
        ch = closes[i] - closes[i - 1]
        ag = (ag * (period - 1) + max(ch, 0.0)) / period
        al = (al * (period - 1) + max(-ch, 0.0)) / period
        out[i] = 100.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al)
    return out


def analyze_candles_bb_rsi(
        self,
        mode: str = "ambos",          # "ambos" | "so_gatilho" | "so_zona" (para medir cada parte)
        zone_def: str = "bandas_cruzamento",  # "bandas_cruzamento" | "bandas_estado" | "preco_fora_ambas"
        bb_fast: int = 20,
        bb_slow: int = 80,
        bb_k: float = 2.0,            # nº de desvios-padrão das duas bandas
        zone_window: int = 24,        # velas (24 = 6h) em que a zona extrema conta como "recente"
        rsi_period: int = 14,
        rsi_ema: int = 9,
        rsi_level: float = 50.0,
        rsi_hold: int = 1,            # velas seguidas com o RSI do lado certo de rsi_level
        tf_factor: int = 4,
        atr_period: int = 14,
        stop_atr: float = 2.0,
        tp_r: float = 3.0,
        cost_roundtrip_pct: float = 0.0012,
        min_risk_over_cost: float = 3.0,
        cooldown_bars: int = 8,
        warmup: int = 872,
):
    """Zona extrema (zone_def), LONG = sobrevendido, SHORT = sobrecomprado, nas últimas zone_window velas:
      'bandas_cruzamento': a banda inferior das BB(bb_fast) CRUZA para baixo da inferior das BB(bb_slow)
          (e a superior para cima da superior): o momento do cruzamento.
      'bandas_estado': a banda rápida está abaixo/acima da lenta (condição contínua). ATENÇÃO: com o mesmo
          nº de desvios nas duas, isto acontece ~metade do tempo, porque reflete sobretudo a média curta
          estar abaixo/acima da longa; não é um extremo.
      'preco_fora_ambas': o fecho está fora das duas bandas inferiores (LONG) ou superiores (SHORT). Gatilho: o RSI cruza a sua EMA para cima e fica acima de rsi_level (LONG) ou
    cruza para baixo e fica abaixo (SHORT). Entrada: o sinal está na vela i fechada; a entrada é na
    abertura seguinte. SL = fecho -/+ stop_atr x ATR(1h); TP = tp_r x risco. É contra-tendência.
    mode='so_gatilho' ignora a zona; mode='so_zona' entra quando a zona extrema começa (sem RSI)."""
    closes = [float(x) for x in self.closes]
    highs = [float(x) for x in self.highs]
    lows = [float(x) for x in self.lows]
    n = len(closes)
    signals = [Signal.HOLD] * n
    stops = [0.0] * n
    tps = [0.0] * n
    funnel = {k: 0 for k in ("zona_long", "zona_short", "gatilho_long", "gatilho_short", "setup", "cost_ok", "signals")}
    self.last_funnel = funnel
    if n <= warmup + 5:
        return signals, stops, tps

    m_f, s_f = _rolling_mean_std(closes, bb_fast)
    m_s, s_s = _rolling_mean_std(closes, bb_slow)
    rsi = _rsi_wilder(closes, rsi_period)
    rsi_e = _ema(rsi, rsi_ema)
    hh, hl, hc = _aggregate(highs, lows, closes, tf_factor)
    atr_1h = _atr_wilder(hh, hl, hc, atr_period)

    last_zl = last_zs = -10 ** 9
    last_signal = -10 ** 9
    prev_l = prev_s = False                  # estado da condição de bandas na vela anterior
    for i in range(1, n):
        started_zl = started_zs = False
        if m_s[i] is not None:
            low_f, low_s = m_f[i] - bb_k * s_f[i], m_s[i] - bb_k * s_s[i]
            up_f, up_s = m_f[i] + bb_k * s_f[i], m_s[i] + bb_k * s_s[i]
            state_l, state_s = low_f < low_s, up_f > up_s
            if zone_def == "bandas_cruzamento":
                zl, zs = state_l and not prev_l, state_s and not prev_s
            elif zone_def == "bandas_estado":
                zl, zs = state_l, state_s
            elif zone_def == "preco_fora_ambas":
                zl, zs = closes[i] < min(low_f, low_s), closes[i] > max(up_f, up_s)
            else:
                raise ValueError("zone_def inválido")
            prev_l, prev_s = state_l, state_s
            if zl:
                started_zl = (i - last_zl) > 1
                last_zl = i
            if zs:
                started_zs = (i - last_zs) > 1
                last_zs = i
        if i < warmup:
            continue
        recent_l = (i - last_zl) < zone_window
        recent_s = (i - last_zs) < zone_window
        funnel["zona_long"] += recent_l
        funnel["zona_short"] += recent_s

        up = rsi[i - 1] <= rsi_e[i - 1] and rsi[i] > rsi_e[i] and all(rsi[i - k] > rsi_level for k in range(rsi_hold))
        dn = rsi[i - 1] >= rsi_e[i - 1] and rsi[i] < rsi_e[i] and all(rsi[i - k] < rsi_level for k in range(rsi_hold))
        funnel["gatilho_long"] += up
        funnel["gatilho_short"] += dn

        if mode == "ambos":
            side = 1 if (recent_l and up) else (-1 if (recent_s and dn) else 0)
        elif mode == "so_gatilho":
            side = 1 if up else (-1 if dn else 0)
        elif mode == "so_zona":
            side = 1 if started_zl else (-1 if started_zs else 0)
        else:
            raise ValueError("mode deve ser 'ambos', 'so_gatilho' ou 'so_zona'")
        if side == 0:
            continue
        funnel["setup"] += 1

        done = (i + 1) // tf_factor
        a = atr_1h[done - 1] if done >= 1 else None
        if a is None or a <= 0:
            continue
        c = closes[i]
        risk = stop_atr * a
        if (risk / c) < min_risk_over_cost * cost_roundtrip_pct:
            continue
        funnel["cost_ok"] += 1
        if i - last_signal < cooldown_bars:
            continue
        last_signal = i
        signals[i] = Signal.BUY if side == 1 else Signal.SELL
        stops[i] = c - side * risk
        tps[i] = c + side * tp_r * risk
        funnel["signals"] += 1
    return signals, stops, tps


# ---- estratégia 3: Bollinger MTF + Kalman (indicador "Flux Charts") + gatilho RSI
def _kalman_basis(closes, q=0.2, r=2.0, p0=1.0):
    """Replica o kalman_filter do indicador (ruído fixo em unidades de preço). O parâmetro
    `length` do indicador não é usado. Em regime estacionário é uma EMA de ganho constante."""
    out = [closes[0]] * len(closes)
    est, err = closes[0], p0
    for i in range(1, len(closes)):
        gain = err / (err + r)
        est = est + gain * (closes[i] - est)
        err = (1 - gain) * err + q
        out[i] = est
    return out


def _ema_none(values, period):
    """EMA que ignora o início sem dados (como o ta.ema do Pine: começa na 1.ª vela com valor)."""
    k = 2.0 / (period + 1)
    out, prev = [None] * len(values), None
    for i, v in enumerate(values):
        if v is None:
            continue
        prev = v if prev is None else prev + k * (v - prev)
        out[i] = prev
    return out


def analyze_candles_bb_mtf(
        self,
        mode: str = "ambos",          # "ambos" | "so_gatilho" (só RSI) | "so_zona" (só o sinal do indicador)
        zone_def: str = "preco_rompe",  # "preco_rompe" (indicador) | "bandas_cruzam" (só o cruzamento das bandas)
        htf_factor: int = 4,          # 4 x 15m = 1h (o indicador recomenda 15m -> 1h)
        ltf_len: int = 20,
        ltf_mult: float = 2.0,
        htf_len: int = 20,            # 20 velas de 1h = 80 velas de 15 min
        htf_mult: float = 2.25,
        htf_smooth: int = 20,         # EMA das bandas HTF, em velas do gráfico
        kalman_q: float = 0.2,
        kalman_r: float = 2.0,
        rising: str = "bandas",       # "bandas" (as duas bandas LTF) | "basis" (só a média de Kalman)
        zone_window: int = 24,
        rsi_period: int = 14,
        rsi_ema: int = 9,
        rsi_level: float = 50.0,
        zone_delay: int = 0,          # só em mode="so_zona": entra N velas depois do sinal, SEM confirmação (controlo)
        confirm: str = "rsi",         # como confirmar a reversão depois do sinal (ver docstring)
        ema_confirm: int = 9,         # período da EMA curta, só em confirm="ema_curta"
        rsi_hold: int = 1,
        rsi_min_delay: int = 1,       # o RSI só valida >= N velas DEPOIS do sinal (0 = pode ser na própria vela)
        rsi_extreme=None,             # ex.: 35 -> LONG exige que o RSI tenha estado <= 35 desde o sinal (SHORT: >= 65)
        tf_factor: int = 4,
        atr_period: int = 14,
        stop_atr: float = 2.0,
        tp_r: float = 3.0,
        sl_mode: str = "atr",         # "atr": fecho -/+ stop_atr x ATR(1h) | "extremo": além do extremo desde o sinal
        sl_buffer_atr: float = 0.25,  # folga além do extremo (em ATR de 1h), só em "extremo"
        sl_min_atr: float = 1.0,      # distância mínima do SL em ATR de 1h, só em "extremo"
        sl_cap_pct=None,              # ex.: 0.03 -> salta o trade se o SL ficar a mais de 3% do preço
        tp_mode: str = "r",           # "r": tp_r x risco | "media_htf": alvo na média das bandas HTF
        min_rr: float = 1.5,          # só em "media_htf": ganho/risco mínimo para aceitar o trade
        cost_roundtrip_pct: float = 0.0012,
        min_risk_over_cost: float = 3.0,
        cooldown_bars: int = 8,
        warmup: int = 872,
):
    """zone_def='preco_rompe': o sinal exige que o PREÇO feche fora da banda HTF (como no indicador).
    zone_def='bandas_cruzam': basta a banda LTF inferior cruzar para baixo da HTF inferior (ou a superior
      para cima da HTF superior): zona mais larga, mais sinais, extremo menos exigente. Aqui o filtro
      'rising' não se aplica (no cruzamento as bandas LTF estão a descer/subir, não o contrário).
    Sinal do indicador (conforme a descrição): COMPRA quando o preço rompe abaixo da banda inferior
    HTF e as bandas LTF começam a subir; VENDA quando rompe acima da superior HTF e as LTF começam a
    descer. O 'início' é a 1.ª vela em que as duas condições passam a ser verdadeiras.
      LTF: média de Kalman (EMA rápida) +/- ltf_mult x desvio-padrão(ltf_len).
      HTF: BB(htf_len, htf_mult) em velas agregadas de htf_factor, usando só a última vela HTF já
           fechada, e suavizada por uma EMA(htf_smooth) sobre as velas do gráfico.
    confirm (a confirmação, sempre nas velas SEGUINTES ao sinal):
      'rsi'                : RSI cruza a sua EMA e fica do lado certo de rsi_level (o teu).
      'rsi_vira'           : RSI sobe (desce) 2 velas seguidas, tendo estado em extremo (rsi_extreme, 35 por defeito).
      'preco_max_anterior' : o fecho passa a máxima (mínima) da vela anterior. Sem atraso de indicador.
      'fecho_dentro_banda' : o fecho volta para dentro da banda HTF (usar com zone_def='preco_rompe').
      'ema_curta'          : o fecho cruza a EMA(ema_confirm) a favor.
      'kalman_vira'        : a média de Kalman sobe (desce) 2 velas seguidas.
    O funil devolve 'atraso_medio' = velas entre o sinal do indicador e a entrada.
    CONTROLO: mode='so_zona' com zone_delay=N entra N velas depois do sinal sem confirmar nada. Serve para
    ver se uma confirmação acrescenta informação além de simplesmente esperar.
    Gatilho de entrada (o teu): o sinal do indicador abre uma janela; nas velas SEGUINTES (a partir de
    rsi_min_delay, até zone_window) o RSI tem de cruzar a sua EMA e ficar do lado certo de rsi_level.
    Entrada na abertura da vela seguinte à do gatilho. SL/TP como nas outras estratégias."""
    closes = [float(x) for x in self.closes]
    highs = [float(x) for x in self.highs]
    lows = [float(x) for x in self.lows]
    n = len(closes)
    signals = [Signal.HOLD] * n
    stops = [0.0] * n
    tps = [0.0] * n
    funnel = {k: 0 for k in ("sinal_long", "sinal_short", "gatilho_long", "gatilho_short", "setup", "cost_ok", "signals")}
    self.last_funnel = funnel
    if n <= warmup + 5:
        return signals, stops, tps

    kb = _kalman_basis(closes, kalman_q, kalman_r)
    _, s_l = _rolling_mean_std(closes, ltf_len)
    # bandas HTF: BB sobre os fechos das velas HTF completas
    _, _, hc_all = _aggregate(highs, lows, closes, htf_factor)
    m_h, s_h = _rolling_mean_std(hc_all, htf_len)
    up_raw, lo_raw = [None] * n, [None] * n
    for i in range(n):
        done = (i + 1) // htf_factor
        if done >= 1 and m_h[done - 1] is not None:
            up_raw[i] = m_h[done - 1] + htf_mult * s_h[done - 1]
            lo_raw[i] = m_h[done - 1] - htf_mult * s_h[done - 1]
    up_h, lo_h = _ema_none(up_raw, htf_smooth), _ema_none(lo_raw, htf_smooth)

    rsi = _rsi_wilder(closes, rsi_period)
    rsi_e = _ema(rsi, rsi_ema)
    ema_c = _ema(closes, ema_confirm)
    ext = rsi_extreme if rsi_extreme is not None else (35 if confirm == "rsi_vira" else None)
    delays = [0, 0]                           # soma e nº de atrasos (velas entre sinal e entrada)
    hh, hl, hc = _aggregate(highs, lows, closes, tf_factor)
    atr_1h = _atr_wilder(hh, hl, hc, atr_period)

    last_zl = last_zs = -10 ** 9
    last_signal = -10 ** 9
    prev_l = prev_s = False
    min_rsi_l, max_rsi_s = 100.0, 0.0        # extremos do RSI desde o último sinal do indicador
    for i in range(1, n):
        cond_l = cond_s = False
        if s_l[i] is not None and lo_h[i] is not None and s_l[i - 1] is not None:
            dev, dev_p = ltf_mult * s_l[i], ltf_mult * s_l[i - 1]
            if rising == "bandas":
                up_ok = (kb[i] - dev) > (kb[i - 1] - dev_p) and (kb[i] + dev) > (kb[i - 1] + dev_p)
                dn_ok = (kb[i] - dev) < (kb[i - 1] - dev_p) and (kb[i] + dev) < (kb[i - 1] + dev_p)
            else:
                up_ok, dn_ok = kb[i] > kb[i - 1], kb[i] < kb[i - 1]
            if zone_def == "preco_rompe":
                cond_l = closes[i] < lo_h[i] and up_ok
                cond_s = closes[i] > up_h[i] and dn_ok
            elif zone_def == "bandas_cruzam":
                cond_l = (kb[i] - dev) < lo_h[i]
                cond_s = (kb[i] + dev) > up_h[i]
            else:
                raise ValueError("zone_def deve ser 'preco_rompe' ou 'bandas_cruzam'")
        ev_l, ev_s = cond_l and not prev_l, cond_s and not prev_s
        prev_l, prev_s = cond_l, cond_s
        if ev_l:
            last_zl, min_rsi_l = i, rsi[i]
        elif i - last_zl < zone_window:
            min_rsi_l = min(min_rsi_l, rsi[i])
        if ev_s:
            last_zs, max_rsi_s = i, rsi[i]
        elif i - last_zs < zone_window:
            max_rsi_s = max(max_rsi_s, rsi[i])
        if i < warmup:
            continue
        funnel["sinal_long"] += ev_l
        funnel["sinal_short"] += ev_s
        recent_l = rsi_min_delay <= (i - last_zl) < zone_window and (ext is None or min_rsi_l <= ext)
        recent_s = rsi_min_delay <= (i - last_zs) < zone_window and (ext is None or max_rsi_s >= 100 - ext)
        if confirm == "rsi":
            up = rsi[i - 1] <= rsi_e[i - 1] and rsi[i] > rsi_e[i] and all(rsi[i - k] > rsi_level for k in range(rsi_hold))
            dn = rsi[i - 1] >= rsi_e[i - 1] and rsi[i] < rsi_e[i] and all(rsi[i - k] < rsi_level for k in range(rsi_hold))
        elif confirm == "rsi_vira":
            up, dn = rsi[i] > rsi[i - 1] > rsi[i - 2], rsi[i] < rsi[i - 1] < rsi[i - 2]
        elif confirm == "preco_max_anterior":
            up, dn = closes[i] > highs[i - 1], closes[i] < lows[i - 1]
        elif confirm == "fecho_dentro_banda":
            up = lo_h[i] is not None and closes[i] > lo_h[i]
            dn = up_h[i] is not None and closes[i] < up_h[i]
        elif confirm == "ema_curta":
            up = closes[i - 1] <= ema_c[i - 1] and closes[i] > ema_c[i]
            dn = closes[i - 1] >= ema_c[i - 1] and closes[i] < ema_c[i]
        elif confirm == "kalman_vira":
            up, dn = kb[i] > kb[i - 1] > kb[i - 2], kb[i] < kb[i - 1] < kb[i - 2]
        else:
            raise ValueError("confirm inválido")
        funnel["gatilho_long"] += up
        funnel["gatilho_short"] += dn
        if mode == "ambos":
            side = 1 if (recent_l and up) else (-1 if (recent_s and dn) else 0)
        elif mode == "so_gatilho":
            side = 1 if up else (-1 if dn else 0)
        elif mode == "so_zona":
            side = 1 if (i - last_zl == zone_delay) else (-1 if (i - last_zs == zone_delay) else 0)
        else:
            raise ValueError("mode deve ser 'ambos', 'so_gatilho' ou 'so_zona'")
        if side == 0:
            continue
        funnel["setup"] += 1
        z_idx = last_zl if side == 1 else last_zs          # vela do sinal do indicador
        if mode == "ambos":                                 # o sinal é CONSUMIDO na 1.ª confirmação
            if side == 1:
                last_zl = -10 ** 9
            else:
                last_zs = -10 ** 9
        done = (i + 1) // tf_factor
        a = atr_1h[done - 1] if done >= 1 else None
        if a is None or a <= 0:
            continue
        c = closes[i]
        if sl_mode == "extremo":
            start = max(z_idx, i - zone_window)
            if side == 1:
                sl_px = min(min(lows[start:i + 1]) - sl_buffer_atr * a, c - sl_min_atr * a)
            else:
                sl_px = max(max(highs[start:i + 1]) + sl_buffer_atr * a, c + sl_min_atr * a)
        else:
            sl_px = c - side * stop_atr * a
        risk = abs(c - sl_px)
        if (risk / c) < min_risk_over_cost * cost_roundtrip_pct:
            continue
        if sl_cap_pct is not None and risk / c > sl_cap_pct:
            continue                                   # stop demasiado longe: salta o trade
        if tp_mode == "media_htf":
            mid = (up_h[i] + lo_h[i]) / 2.0
            reward = side * (mid - c)
            if reward <= 0 or reward < min_rr * risk:
                continue
            tp_px = mid
        else:
            tp_px = c + side * tp_r * risk
        funnel["cost_ok"] += 1
        if i - last_signal < cooldown_bars:
            continue
        last_signal = i
        signals[i] = Signal.BUY if side == 1 else Signal.SELL
        stops[i] = sl_px
        tps[i] = tp_px
        funnel["signals"] += 1
        if mode == "ambos":
            delays[0] += i - z_idx
            delays[1] += 1
    funnel["atraso_medio"] = round(delays[0] / delays[1], 1) if delays[1] else None
    return signals, stops, tps


def liquidation_distance(leverage, max_leverage, side=1):
    """Distância (fração do preço de entrada) até à liquidação, margem ISOLADA na Hyperliquid:
    margem de manutenção = metade da margem inicial à alavancagem máxima do ativo (mmr = 1/(2*max_lev)).
    liq = P - side * P*(1/L - mmr) / (1 - mmr*side). Ignora taxas e funding acumulado. Confirma o preço
    de liquidação que a própria exchange mostra."""
    mmr = 1.0 / (2.0 * max_leverage)
    return (1.0 / leverage - mmr) / (1.0 - mmr * side)


# ---------------- estratégia 4: padrões harmónicos com zigzag de velas (porte do Pine "ZigZag PA")
def _aggregate_ohlc(opens, highs, lows, closes, n):
    m = len(closes) // n
    return ([opens[k * n] for k in range(m)],
            [max(highs[k * n:(k + 1) * n]) for k in range(m)],
            [min(lows[k * n:(k + 1) * n]) for k in range(m)],
            [closes[(k + 1) * n - 1] for k in range(m)])


def _zigzag_pivots(o, h, l, c):
    """Replica o zigzag() do Pine: há pivô quando a cor da vela inverte. {índice da vela HTF: valor}."""
    piv, dir_prev = {}, 0
    for j in range(1, len(c)):
        up, dn = c[j] >= o[j], c[j] <= o[j]
        up1, dn1 = c[j - 1] >= o[j - 1], c[j - 1] <= o[j - 1]
        if up1 and dn:
            direction = -1
        elif dn1 and up:
            direction = 1
        else:
            direction = dir_prev
        if up1 and dn and dir_prev != -1:
            piv[j] = max(h[j], h[j - 1])
        elif dn1 and up and dir_prev != 1:
            piv[j] = min(l[j], l[j - 1])
        dir_prev = direction
    return piv


# (nome, xab, abc, bcd, xad): intervalos (min, max); None = sem restrição. Copiados do script Pine.
_PADROES = [
    ("ABCD", None, (0.382, 0.886), (1.13, 2.618), None),
    ("Bat", (0.382, 0.5), (0.382, 0.886), (1.618, 2.618), (0.0, 0.618)),
    ("AntiBat", (0.5, 0.886), (1.0, 2.618), (1.618, 2.618), (0.886, 1.0)),
    ("AltBat", (0.0, 0.382), (0.382, 0.886), (2.0, 3.618), (0.0, 1.13)),
    ("Butterfly", (0.0, 0.786), (0.382, 0.886), (1.618, 2.618), (1.27, 1.618)),
    ("AntiButterfly", (0.236, 0.886), (1.13, 2.618), (1.0, 1.382), (0.5, 0.886)),
    ("Gartley", (0.5, 0.618), (0.382, 0.886), (1.13, 2.618), (0.75, 0.875)),
    ("AntiGartley", (0.5, 0.886), (1.0, 2.618), (1.5, 5.0), (1.0, 5.0)),
    ("Crab", (0.5, 0.875), (0.382, 0.886), (2.0, 5.0), (1.382, 5.0)),
    ("AntiCrab", (0.25, 0.5), (1.13, 2.618), (1.618, 2.618), (0.5, 0.75)),
    ("Shark", (0.5, 0.875), (1.13, 1.618), (1.27, 2.24), (0.886, 1.13)),
    ("AntiShark", (0.382, 0.875), (0.5, 1.0), (1.25, 2.618), (0.5, 1.25)),
    ("5-O", (1.13, 1.618), (1.618, 2.24), (0.5, 0.625), (0.0, 0.236)),
    ("Wolf", (1.27, 1.618), (0.0, 5.0), (1.27, 1.618), (0.0, 5.0)),
    ("HnS", (2.0, 10.0), (0.9, 1.1), (0.236, 0.88), (0.9, 1.1)),
    ("ConTria", (0.382, 0.618), (0.382, 0.618), (0.382, 0.618), (0.236, 0.764)),
    ("ExpTria", (1.236, 1.618), (1.0, 1.618), (1.236, 2.0), (2.0, 2.236)),
]


def _padroes_que_encaixam(x, a, b, c, d):
    if abs(x - a) == 0 or abs(a - b) == 0 or abs(b - c) == 0:
        return []
    r = {"xab": abs(b - a) / abs(x - a), "xad": abs(a - d) / abs(x - a),
         "abc": abs(b - c) / abs(a - b), "bcd": abs(c - d) / abs(b - c)}
    out = []
    for nome, xab, abc, bcd, xad in _PADROES:
        ok = True
        for chave, rng in (("xab", xab), ("abc", abc), ("bcd", bcd), ("xad", xad)):
            if rng is not None and not (rng[0] <= r[chave] <= rng[1]):
                ok = False
                break
        if ok:
            out.append(nome)
    return out


def analyze_candles_harmonic(
        self,
        leak: bool = False,           # True reproduz o look-ahead do Pine v2: o pivô da hora é usado na 1.ª vela dessa hora
        htf_factor: int = 4,          # 4 x 15m = 1h (o script usa tf='60')
        entry_rate: float = 0.236,    # janela de entrada: fecho dentro de 23,6% da perna CD, a partir de D
        tp_rate: float = 0.618,
        sl_rate: float = -0.236,
        one_per_pivot: bool = True,   # 1 entrada por conjunto de pivôs (o Pine voltava a entrar enquanto o padrão durasse)
        cost_roundtrip_pct: float = 0.0012,
        min_risk_over_cost: float = 3.0,
        cooldown_bars: int = 1,
        warmup: int = 872,
):
    """Porte do script Pine 'ZigZag PA Strategy V4.1'. Pivôs = inversões de cor das velas HTF; padrões
    harmónicos nos últimos 5 pivôs (X,A,B,C,D). Compra se D < C, vende se D > C, e o fecho está dentro da
    janela de entrada. SL e TP ficam FIXOS na entrada (no Pine movem-se a cada pivô novo).
    leak=False usa só velas HTF já fechadas (sem futuro); leak=True usa a vela HTF da própria hora."""
    opens = [float(x) for x in self.opens]
    highs = [float(x) for x in self.highs]
    lows = [float(x) for x in self.lows]
    closes = [float(x) for x in self.closes]
    n = len(closes)
    signals = [Signal.HOLD] * n
    stops = [0.0] * n
    tps = [0.0] * n
    funnel = {"pivos": 0, "conjuntos_com_padrao": 0, "janela_ok": 0, "cost_ok": 0, "signals": 0}
    self.last_funnel = funnel
    if n <= warmup + 5:
        return signals, stops, tps

    ho, hh, hl, hc = _aggregate_ohlc(opens, highs, lows, closes, htf_factor)
    piv = _zigzag_pivots(ho, hh, hl, hc)
    pv = sorted(piv.items())
    pv_blocks = [j for j, _ in pv]
    pv_vals = [v for _, v in pv]
    funnel["pivos"] = len(pv)
    matched = [None] * len(pv)                      # padrões que encaixam quando o pivô p é o último (D)
    for p in range(4, len(pv)):
        matched[p] = _padroes_que_encaixam(*pv_vals[p - 4:p + 1])
    funnel["conjuntos_com_padrao"] = sum(1 for m_ in matched if m_)

    ptr, last_kp, last_signal = 0, -1, -10 ** 9
    for i in range(warmup, n):
        done = (i // htf_factor + 1) if leak else ((i + 1) // htf_factor)
        while ptr < len(pv_blocks) and pv_blocks[ptr] <= done - 1:
            ptr += 1
        kp = ptr
        if kp < 5 or not matched[kp - 1]:
            continue
        if one_per_pivot and last_kp == kp:
            continue
        x, a, b, c, d = pv_vals[kp - 5:kp]
        if d == c:
            continue
        sgn = 1 if d < c else -1                    # +1: padrão de compra
        rng = abs(d - c)
        level = lambda r_: d + sgn * rng * r_
        if not (sgn * closes[i] <= sgn * level(entry_rate)):
            continue
        funnel["janela_ok"] += 1
        sl_px, tp_px = level(sl_rate), level(tp_rate)
        if not ((sl_px < closes[i] < tp_px) if sgn == 1 else (tp_px < closes[i] < sl_px)):
            continue
        if abs(closes[i] - sl_px) / closes[i] < min_risk_over_cost * cost_roundtrip_pct:
            continue
        funnel["cost_ok"] += 1
        if i - last_signal < cooldown_bars:
            continue
        last_signal, last_kp = i, kp
        signals[i] = Signal.BUY if sgn == 1 else Signal.SELL
        stops[i], tps[i] = sl_px, tp_px
        funnel["signals"] += 1
    return signals, stops, tps


# ------------------------------- estratégia 5: pares (arbitragem estatística entre 2 ativos)
def _rolling_ols(x, y, w):
    """Regressão y = a + b x numa janela móvel de w velas (só dados passados, incluindo a vela atual).
    Devolve listas beta, alfa e desvio-padrão dos resíduos (None até haver w velas)."""
    import math
    n = len(x)
    x0, y0 = x[0], y[0]                       # translação para estabilidade numérica (não altera beta nem resíduos)
    xs, ys = [v - x0 for v in x], [v - y0 for v in y]
    beta, alpha, sd = [None] * n, [None] * n, [None] * n
    sx = sy = sxx = sxy = syy = 0.0
    for i in range(n):
        sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; syy += ys[i] * ys[i]
        if i >= w:
            j = i - w
            sx -= xs[j]; sy -= ys[j]; sxx -= xs[j] * xs[j]; sxy -= xs[j] * ys[j]; syy -= ys[j] * ys[j]
        if i >= w - 1:
            den = w * sxx - sx * sx
            if den <= 1e-14:
                continue
            b = (w * sxy - sx * sy) / den
            a = (sy - b * sx) / w
            sse = max(syy - a * sy - b * sxy, 1e-18)
            beta[i], alpha[i], sd[i] = b, a + y0 - b * x0, math.sqrt(sse / (w - 2))
    return beta, alpha, sd


def backtest_pair(oa, ca, ob, cb, window=2880, z_in=2.0, z_out=0.0, z_stop=3.5, max_hold=288,
                  notional_a=3000.0, fee=0.00045, slippage=0.0002, beta_min=0.3, beta_max=3.0):
    """Pairs trading sobre log(A) - beta*log(B). A decisão usa o fecho da vela t e a execução é na
    ABERTURA de t+1 (as duas pernas, com comissão e slippage adversos). LONG spread = compra A, vende B.
    Saídas: reversão (z cruza z_out), stop (|z| >= z_stop contra), tempo (max_hold velas) ou fim dos dados.
    Perna B = beta x perna A (em nocional), com o beta fixo desde a entrada. Funding não modelado."""
    import math
    n = len(ca)
    la, lb = [math.log(v) for v in ca], [math.log(v) for v in cb]
    beta, alpha, sd = _rolling_ols(lb, la, window)
    z = [None] * n
    for t in range(n):
        if beta[t] is not None:
            z[t] = (la[t] - alpha[t] - beta[t] * lb[t]) / sd[t]
    trades, pos = [], None
    for t in range(window, n - 1):
        if z[t] is None:
            continue
        if pos is None:
            side = -1 if z[t] >= z_in else (1 if z[t] <= -z_in else 0)    # z alto: A caro face a B -> short spread
            if side and beta_min <= beta[t] <= beta_max:
                pos = {"e": t + 1, "side": side, "beta": beta[t]}
            continue
        reason = None
        if (pos["side"] == 1 and z[t] >= -z_out) or (pos["side"] == -1 and z[t] <= z_out):
            reason = "reversao"
        elif (pos["side"] == 1 and z[t] <= -z_stop) or (pos["side"] == -1 and z[t] >= z_stop):
            reason = "stop"
        elif t - pos["e"] >= max_hold:
            reason = "tempo"
        if reason:
            trades.append(_close_pair(pos, t + 1, reason, oa, ob, notional_a, fee, slippage))
            pos = None
    if pos is not None and pos["e"] < n:
        trades.append(_close_pair(pos, n - 1, "fim", oa, ob, notional_a, fee, slippage))
    info = {"beta_medio": (sum(b for b in beta if b is not None) / max(1, sum(1 for b in beta if b is not None))),
            "sd_medio_pct": 100 * (sum(s for s in sd if s is not None) / max(1, sum(1 for s in sd if s is not None)))}
    return trades, info


def _close_pair(pos, x, reason, oa, ob, na, fee, slip):
    e, s, nb = pos["e"], pos["side"], pos["beta"] * na
    # preços de entrada/saída (adversos): quem compra paga mais, quem vende recebe menos
    a_in = oa[e] * (1 + slip * s); a_out = oa[x] * (1 - slip * s)
    b_in = ob[e] * (1 - slip * s); b_out = ob[x] * (1 + slip * s)
    pnl_a = s * na * (a_out / a_in - 1.0)
    pnl_b = -s * nb * (b_out / b_in - 1.0)
    fees = fee * (na + na * a_out / a_in + nb + nb * b_out / b_in)
    gross = s * na * (oa[x] / oa[e] - 1.0) - s * nb * (ob[x] / ob[e] - 1.0)
    return {"e": e, "x": x, "side": s, "pnl": pnl_a + pnl_b - fees, "gross": gross,
            "bars": x - e, "reason": reason, "beta": pos["beta"]}


def pair_block_diagnostic(ca, cb, block=2880):
    """Por blocos de `block` velas: regressão fixa, resíduo e teste de raiz unitária simples (Engle-Granger,
    sem desfasamentos). Devolve, por bloco, a estatística t (mais negativa = mais cointegrado; ~-3,3 é o
    limiar de 5%) e a meia-vida de reversão em velas."""
    import math
    out = []
    for k in range(len(ca) // block):
        y = [math.log(v) for v in ca[k * block:(k + 1) * block]]
        x = [math.log(v) for v in cb[k * block:(k + 1) * block]]
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        sxx = sum((v - mx) ** 2 for v in x)
        if sxx <= 0:
            continue
        b = sum((x[i] - mx) * (y[i] - my) for i in range(n)) / sxx
        e = [y[i] - my - b * (x[i] - mx) for i in range(n)]
        num = sum(e[i - 1] * (e[i] - e[i - 1]) for i in range(1, n))
        den = sum(e[i - 1] ** 2 for i in range(1, n))
        if den <= 0:
            continue
        g = num / den
        u2 = sum(((e[i] - e[i - 1]) - g * e[i - 1]) ** 2 for i in range(1, n))
        se = math.sqrt(u2 / (n - 2) / den)
        hl = (-math.log(2) / math.log(1 + g)) if -1 < g < 0 else float("inf")
        out.append({"t": g / se if se > 0 else 0.0, "meia_vida": hl, "beta": b})
    return out