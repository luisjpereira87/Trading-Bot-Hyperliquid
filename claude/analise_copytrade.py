"""
Backtest de copy trade sobre os ficheiros gravados pelo copytrade_recorder.py.
O follower copia com ATRASO (para ver a sensibilidade), a preço mid + slippage, com comissões.

Regras (configuráveis): abrir -> abre NOCIONAL; reduzir -> reduz a mesma fração; fechar -> fecha o resto;
inverter -> fecha e abre ao contrário; aumentar -> ignorado (COPIAR_AUMENTOS=False).
Mede: acerto, PnL bruto e líquido, sensibilidade ao atraso, resultado por carteira, duas metades e drawdown.
"""
import bisect
import json
import logging
import os
import sys
from collections import defaultdict

#DATA_DIR = "dados_copytrade"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.getenv("COPYTRADE_PATH", os.path.join(BASE_DIR, "dados_copytrade"))
ATRASOS_S = [0, 5, 30, 120, 600]
NOCIONAL = 1000.0
FEE, SLIPPAGE = 0.00045, 0.0003          # slippage maior do que em velas: execução a mercado, atrasada
COPIAR_AUMENTOS = False
MAX_LACUNA_S = 60                        # preço mid mais antigo do que isto = sem preço


def _ler(nome, dados_dir):
    caminho = os.path.join(dados_dir, nome)
    if not os.path.exists(caminho):
        return []
    with open(caminho) as f:
        return [json.loads(l) for l in f if l.strip()]


def carregar(dados_dir=DATA_DIR):
    eventos = sorted(_ler("eventos.jsonl", dados_dir), key=lambda e: e["ts"])
    mids = defaultdict(lambda: ([], []))
    for r in sorted(_ler("mids.jsonl", dados_dir), key=lambda r: r["ts"]):
        for coin, px in r["mids"].items():
            mids[coin][0].append(r["ts"])
            mids[coin][1].append(px)
    return eventos, mids


def preco(mids, coin, t_ms):
    """Último mid conhecido ATÉ t (nunca do futuro); None se estiver desatualizado ou não existir."""
    if coin not in mids:
        return None
    ts, px = mids[coin]
    i = bisect.bisect_right(ts, t_ms) - 1
    if i < 0 or (t_ms - ts[i]) > MAX_LACUNA_S * 1000:
        return None
    return px[i]


def _fecha(pos, frac, px, fee, slip):
    side = 1 if pos["side"] == "long" else -1
    n = pos["notional"] * frac
    saida = px * (1 - slip * side)
    r = saida / pos["entry"]
    pnl = side * n * (r - 1.0) - fee * n * (1.0 + r)
    bruto = side * n * (px / pos["entry_raw"] - 1.0)
    pos["notional"] -= n
    return pnl, bruto


def simular(eventos, preco_fn, atraso_s, fee=FEE, slip=SLIPPAGE, nocional=NOCIONAL):
    """preco_fn(evento, t_ms, atraso_s) -> preço (ou None). Devolve os episódios fechados e nº sem preço."""
    pos, ep, out, sem_preco = {}, {}, [], 0
    for ev in eventos:
        chave = (ev["wallet"], ev["coin"])
        t = ev["ts"] + atraso_s * 1000
        px = preco_fn(ev, t, atraso_s)
        tipo = ev["tipo"]
        if px is None:
            if tipo in ("abrir", "inverter"):
                sem_preco += 1
                pos.pop(chave, None)
            continue
        def abrir(side):
            lado = 1 if side == "long" else -1
            entry = px * (1 + slip * lado)
            pos[chave] = {"side": side, "notional": nocional, "entry": entry, "entry_raw": px}
            ep[chave] = {"wallet": ev["wallet"], "coin": ev["coin"], "t0": t, "pnl": -fee * nocional, "bruto": 0.0}
        def fechar(frac):
            p = pos[chave]
            pnl, bruto = _fecha(p, frac, px, fee, slip)
            ep[chave]["pnl"] += pnl
            ep[chave]["bruto"] += bruto
            if p["notional"] <= 1e-9:
                ep[chave]["t1"] = t
                out.append(ep.pop(chave))
                del pos[chave]
        if tipo == "abrir":
            abrir(ev["side"])
        elif chave not in pos:
            continue                                      # evento de uma posição que não abrimos
        elif tipo == "reduzir":
            fechar(min(1.0, (ev["size_prev"] - ev["size"]) / ev["size_prev"]))
        elif tipo == "fechar":
            fechar(1.0)
        elif tipo == "inverter":
            fechar(1.0)
            abrir(ev["side"])
        elif tipo == "aumentar" and COPIAR_AUMENTOS:
            pos[chave]["notional"] += nocional * (ev["size"] - ev["size_prev"]) / ev["size_prev"]
    return out, sem_preco


def _dd(eps):
    cum = pico = dd = 0.0
    for e in sorted(eps, key=lambda e: e["t1"]):
        cum += e["pnl"]
        pico = max(pico, cum)
        dd = max(dd, pico - cum)
    return dd


def executar(dados_dir=DATA_DIR):
    eventos, mids = carregar(dados_dir)
    if not eventos:
        logging.info("Sem eventos gravados. Corre o copytrade_recorder.py durante dias/semanas primeiro.")
        return
    carteiras = sorted({e["wallet"] for e in eventos})
    logging.info(f"{len(eventos)} eventos de {len(carteiras)} carteiras, de {min(e['ts'] for e in eventos)} a {max(e['ts'] for e in eventos)} (ms)")
    logging.info(f"Copia: nocional {NOCIONAL:.0f} por posição, comissão {FEE:.3%} e slippage {SLIPPAGE:.2%} por execução; aumentos "
          f"{'copiados' if COPIAR_AUMENTOS else 'ignorados'}.\n")
    logging.info("SENSIBILIDADE AO ATRASO (todas as carteiras)")
    logging.info(f"{'atraso':>7} {'episódios':>9} {'sem preço':>9} {'acerto':>6} {'bruto':>9} {'custos':>8} {'líquido':>9} {'/episódio':>9} {'DD':>7}")
    resultados = {}
    for d in ATRASOS_S:
        eps, sp = simular(eventos, lambda ev, t, a: preco(mids, ev["coin"], t), d)
        resultados[d] = eps
        if not eps:
            logging.info(f"{d:6d}s  sem episódios fechados")
            continue
        bruto, liq = sum(e["bruto"] for e in eps), sum(e["pnl"] for e in eps)
        logging.info(f"{d:6d}s {len(eps):9d} {sp:9d} {sum(1 for e in eps if e['pnl'] > 0) / len(eps):6.0%} {bruto:>+9,.0f} "
              f"{bruto - liq:8,.0f} {liq:>+9,.0f} {liq / len(eps):>+9.1f} {_dd(eps):7,.0f}")
    base = ATRASOS_S[min(2, len(ATRASOS_S) - 1)]
    eps = resultados.get(base) or []
    if eps:
        logging.info(f"\nPOR CARTEIRA (atraso {base}s)")
        for w in carteiras:
            ew = [e for e in eps if e["wallet"] == w]
            if ew:
                logging.info(f"  {w[:8]}…  episódios {len(ew):4d}  acerto {sum(1 for e in ew if e['pnl'] > 0) / len(ew):4.0%}  "
                      f"PnL {sum(e['pnl'] for e in ew):>+9,.0f}")
        meio = (min(e["t0"] for e in eps) + max(e["t1"] for e in eps)) / 2
        h1 = sum(e["pnl"] for e in eps if e["t0"] < meio)
        h2 = sum(e["pnl"] for e in eps if e["t0"] >= meio)
        logging.info(f"\nDUAS METADES (por tempo, atraso {base}s): 1ª {h1:>+,.0f} | 2ª {h2:>+,.0f}")
    logging.info("\nLEITURA: se o PnL desaparece com atrasos de 5 a 30 s, a vantagem da carteira não é copiável. "
          "As carteiras foram escolhidas pelo desempenho recente: só conta o que vem DEPOIS da escolha.")


# ---------------------------------------------------------------- análise retroativa (fills)
INFO_URL = "https://api.hyperliquid.xyz/info"
ATRASOS_RETRO_S = [0, 30, 60, 120, 300, 600]
AGRUPAR_S = 10                            # fills da mesma moeda separados por <= 10 s contam como UM evento


def buscar_fills(addr, max_fills=10_000):
    """Últimos fills (a API só guarda os 10.000 mais recentes; 2.000 por resposta). NÃO testado com rede aqui.
    A paginação adapta-se à ordem devolvida (crescente ou decrescente)."""
    import requests, time
    fills, ini, fim = {}, 0, int(time.time() * 1000)
    for _ in range(12):
        r = requests.post(INFO_URL, json={"type": "userFillsByTime", "user": addr, "startTime": ini, "endTime": fim}, timeout=20)
        r.raise_for_status()
        lote = r.json()
        if not lote:
            break
        novos = 0
        for f in lote:
            chave = (f.get("tid"), f.get("hash"), f["time"])
            if chave not in fills:
                fills[chave] = f
                novos += 1
        if novos == 0 or len(lote) < 2000 or len(fills) >= max_fills:
            break
        if lote[0]["time"] > lote[-1]["time"]:      # ordem decrescente: recua pelo fim
            fim = min(f["time"] for f in lote) - 1
        else:                                       # ordem crescente: avança pelo início
            ini = max(f["time"] for f in lote) + 1
    return sorted(fills.values(), key=lambda f: (f["time"], f.get("tid") or 0))


def eventos_de_fills(fills, wallet, agrupar_s=AGRUPAR_S):
    """Reconstrói eventos (abrir/aumentar/reduzir/fechar/inverter) com a posição ANTES de cada fill
    (startPosition) e agrupa fills seguidos da mesma moeda. O preço do evento é o do 1.º fill do grupo."""
    por_coin = defaultdict(list)
    for f in fills:
        if f["coin"].startswith("@") or "/" in f["coin"]:
            continue                                # spot
        por_coin[f["coin"]].append(f)
    eventos = []
    for coin, lista in por_coin.items():
        grupo = []
        for f in lista + [None]:
            if grupo and (f is None or f["time"] - grupo[-1]["time"] > agrupar_s * 1000):
                prev = float(grupo[0]["startPosition"])
                delta = sum(float(g["sz"]) * (1 if g["side"] == "B" else -1) for g in grupo)
                new = prev + delta
                tipo = None
                if abs(prev) < 1e-12 and abs(new) >= 1e-12:
                    tipo = "abrir"
                elif abs(prev) >= 1e-12 and abs(new) < 1e-12:
                    tipo = "fechar"
                elif prev * new < 0:
                    tipo = "inverter"
                elif abs(new) > abs(prev):
                    tipo = "aumentar"
                elif abs(new) < abs(prev):
                    tipo = "reduzir"
                if tipo:
                    ref = prev if tipo == "fechar" else new
                    eventos.append({"ts": grupo[0]["time"], "wallet": wallet, "coin": coin, "symbol": f"{coin}/USDC:USDC",
                                    "tipo": tipo, "side": "long" if ref > 0 else "short", "size_prev": abs(prev),
                                    "size": abs(new), "mid": float(grupo[0]["px"])})
                grupo = []
            if f is not None:
                grupo.append(f)
    return sorted(eventos, key=lambda e: e["ts"])


def candles_1m(coin, t0, t1, cache_dir=DATA_DIR):
    """Velas de 1 min (Binance, par COIN/USDT) entre t0 e t1, com cache em disco. NÃO testado com rede aqui.
    Moedas que a Binance não lista ficam sem preço (os eventos delas são contados como 'sem preço')."""
    import asyncio
    os.makedirs(cache_dir, exist_ok=True)
    caminho = os.path.join(cache_dir, f"candles1m_{coin}.json")
    velas = {int(c[0]): c for c in json.load(open(caminho))} if os.path.exists(caminho) else {}
    if not velas or min(velas) > t0 or max(velas) < t1:
        async def baixar():
            from ccxt.async_support import binance
            ex = binance({"enableRateLimit": True})
            try:
                await ex.load_markets()
                if f"{coin}/USDT" not in ex.markets:
                    return []
                out, since = [], t0 - 120_000
                while since < t1 + 3_600_000:
                    lote = await ex.fetch_ohlcv(f"{coin}/USDT", "1m", since=since, limit=1000)
                    if not lote:
                        break
                    out += lote
                    since = lote[-1][0] + 60_000
                    if len(lote) < 1000:
                        break
                return out
            finally:
                await ex.close()
        for c in asyncio.run(baixar()):
            velas[int(c[0])] = c
        json.dump([velas[k] for k in sorted(velas)], open(caminho, "w"))
    return velas


def preco_candles(velas, t_ms):
    """Preço no instante t por interpolação linear dentro da vela de 1 min (abertura -> fecho)."""
    m = t_ms // 60_000 * 60_000
    c = velas.get(m)
    if c is None:
        return None
    return c[1] + (c[4] - c[1]) * (t_ms - m) / 60_000


def executar_retro(carteiras, buscar=buscar_fills, candles=candles_1m, atrasos=ATRASOS_RETRO_S):
    todos, resumo = [], {}
    for w in carteiras:
        fills = buscar(w)
        ev = eventos_de_fills(fills, w)
        todos += ev
        if fills:
            dias = (fills[-1]["time"] - fills[0]["time"]) / 86_400_000
            pnl = sum(float(f.get("closedPnl", 0)) - float(f.get("fee", 0)) for f in fills)
            resumo[w] = (len(fills), dias, pnl, len(ev))
    if not todos:
        logging.info("Sem fills. Confirma as carteiras e a ligação.")
        return
    logging.info("CARTEIRAS (últimos fills disponíveis)")
    for w, (nf, dias, pnl, ne) in resumo.items():
        logging.info(f"  {w[:8]}…  {nf} fills em {dias:.1f} dias | PnL realizado líquido da carteira {pnl:>+11,.0f} | {ne} eventos")
    logging.info("  (carteiras escolhidas pelo desempenho recente: o PnL acima já vem com viés de seleção)\n")
    velas = {}
    for coin in sorted({e["coin"] for e in todos}):
        ts = [e["ts"] for e in todos if e["coin"] == coin]
        velas[coin] = candles(coin, min(ts), max(ts) + 3_600_000)
    def preco_fn(ev, t, atraso):
        if atraso == 0:
            return ev["mid"]                          # o preço a que a própria carteira executou (limite ideal)
        v = velas.get(ev["coin"])
        return preco_candles(v, t) if v else None
    logging.info(f"Copia: nocional {NOCIONAL:.0f} por posição, comissão {FEE:.3%} e slippage {SLIPPAGE:.2%} por execução; "
          f"atraso 0 = ao preço do fill da carteira (ideal, impossível na prática)")
    logging.info(f"{'atraso':>7} {'episódios':>9} {'sem preço':>9} {'acerto':>6} {'bruto':>9} {'custos':>8} {'líquido':>9} {'/episódio':>9} {'DD':>7}")
    res = {}
    for d in atrasos:
        eps, sp = simular(sorted(todos, key=lambda e: e["ts"]), preco_fn, d)
        res[d] = eps
        if not eps:
            logging.info(f"{d:6d}s  sem episódios fechados")
            continue
        bruto, liq = sum(e["bruto"] for e in eps), sum(e["pnl"] for e in eps)
        logging.info(f"{d:6d}s {len(eps):9d} {sp:9d} {sum(1 for e in eps if e['pnl'] > 0) / len(eps):6.0%} {bruto:>+9,.0f} "
              f"{bruto - liq:8,.0f} {liq:>+9,.0f} {liq / len(eps):>+9.1f} {_dd(eps):7,.0f}")
    base = 60 if 60 in res and res[60] else None
    if base:
        logging.info(f"\nPOR CARTEIRA (atraso {base}s)")
        for w in carteiras:
            ew = [e for e in res[base] if e["wallet"] == w]
            if ew:
                logging.info(f"  {w[:8]}…  episódios {len(ew):4d}  acerto {sum(1 for e in ew if e['pnl'] > 0) / len(ew):4.0%}  "
                      f"PnL {sum(e['pnl'] for e in ew):>+9,.0f}")
    logging.info("\nLEITURA: compara o líquido a 0 s (ideal) com os atrasos realistas (30 s a 5 min). Se cair a pique, a vantagem "
          "não é copiável. Isto NÃO prova que copiar carteiras escolhidas hoje dá lucro amanhã (viés de seleção).")


# ---------------------------------------------------------------- SL/TP das carteiras
def buscar_ordens_historicas(addr):
    """Até 2.000 ordens mais recentes da carteira, com estado e hora (historicalOrders). NÃO testado com rede aqui."""
    import requests
    r = requests.post(INFO_URL, json={"type": "historicalOrders", "user": addr}, timeout=20)
    r.raise_for_status()
    return r.json()


def tipo_gatilho(o):
    if not o.get("isTrigger"):
        return None
    t = o.get("orderType") or ""
    return "SL" if t.startswith("Stop") else ("TP" if t.startswith("Take Profit") else None)


def episodios_da_carteira(eventos):
    """Episódios (abrir ... fechar/inverter) a partir dos eventos: {wallet, coin, side, t0, t1, entrada}."""
    aberto, out = {}, []
    for ev in sorted(eventos, key=lambda e: e["ts"]):
        k = (ev["wallet"], ev["coin"])
        if ev["tipo"] in ("fechar", "inverter") and k in aberto:
            aberto.pop(k)["t1"] = ev["ts"]
        if ev["tipo"] in ("abrir", "inverter"):
            aberto[k] = {"wallet": ev["wallet"], "coin": ev["coin"], "side": ev["side"], "t0": ev["ts"],
                         "t1": None, "entrada": ev["mid"]}
            out.append(aberto[k])
    return out


def sltp_stats(episodios, historicas_por_carteira, janela_pre_s=60, tol_saida_s=15):
    """Para cada episódio, procura ordens SL/TP (gatilho, reduce-only) da mesma moeda criadas perto da abertura
    e durante o episódio, do lado certo do preço de entrada. Devolve uma linha por episódio."""
    linhas = []
    for ep in episodios:
        hist = historicas_por_carteira.get(ep["wallet"], [])
        if not hist:
            continue
        ts_min = min(h["order"]["timestamp"] for h in hist)
        if ep["t0"] < ts_min:
            continue                                    # episódio anterior ao que as ordens cobrem
        fim = ep["t1"] if ep["t1"] is not None else float("inf")
        long = ep["side"] == "long"
        sl = tp = None
        n_sl = n_tp = 0
        saida = "manual" if ep["t1"] is not None else None
        for h in sorted(hist, key=lambda h: h["order"]["timestamp"]):
            o = h["order"]
            tipo = tipo_gatilho(o)
            if not tipo or o["coin"] != ep["coin"] or not o.get("reduceOnly", True):
                continue
            if not (ep["t0"] - janela_pre_s * 1000 <= o["timestamp"] <= fim):
                continue
            px = float(o["triggerPx"])
            lado_ok = (px < ep["entrada"]) if (tipo == "SL") == long else (px > ep["entrada"])
            if not lado_ok:
                continue
            dist = abs(px - ep["entrada"]) / ep["entrada"]
            atraso = (o["timestamp"] - ep["t0"]) / 1000
            if tipo == "SL":
                n_sl += 1
                sl = sl or {"dist": dist, "atraso": atraso}
            else:
                n_tp += 1
                tp = tp or {"dist": dist, "atraso": atraso}
            if (h.get("status") in ("triggered", "filled") and ep["t1"] is not None
                    and abs(h.get("statusTimestamp", 0) - ep["t1"]) <= tol_saida_s * 1000):
                saida = tipo
        linhas.append({"wallet": ep["wallet"], "coin": ep["coin"], "sl": sl, "tp": tp, "n_sl": n_sl, "n_tp": n_tp,
                       "saida": saida, "duracao_min": ((ep["t1"] - ep["t0"]) / 60000) if ep["t1"] else None})
    return linhas


def executar_sltp(carteiras, buscar_f=buscar_fills, buscar_o=buscar_ordens_historicas):
    import statistics
    eventos, hist = [], {}
    for w in carteiras:
        eventos += eventos_de_fills(buscar_f(w), w)
        hist[w] = buscar_o(w)
    linhas = sltp_stats(episodios_da_carteira(eventos), hist)
    if not linhas:
        logging.info("Nenhum episódio coberto pelas ordens históricas (a API só devolve as 2.000 ordens mais recentes).")
        return
    n = len(linhas)
    com_sl, com_tp = [l for l in linhas if l["sl"]], [l for l in linhas if l["tp"]]
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    logging.info(f"EPISÓDIOS COBERTOS PELAS ORDENS: {n}")
    logging.info(f"  com stop loss:   {len(com_sl) / n:4.0%} | distância mediana à entrada {100 * med([l['sl']['dist'] for l in com_sl]):.2f}% "
          f"| aparece {med([l['sl']['atraso'] for l in com_sl]):.0f} s depois de abrir (mediana)")
    logging.info(f"  com take profit: {len(com_tp) / n:4.0%} | distância mediana à entrada {100 * med([l['tp']['dist'] for l in com_tp]):.2f}% "
          f"| aparece {med([l['tp']['atraso'] for l in com_tp]):.0f} s depois de abrir (mediana)")
    logging.info(f"  sem SL nem TP:   {sum(1 for l in linhas if not l['sl'] and not l['tp']) / n:4.0%}")
    fechados = [l for l in linhas if l["saida"]]
    if fechados:
        logging.info(f"  como saem (episódios fechados: {len(fechados)}): "
              + " | ".join(f"{k} {sum(1 for l in fechados if l['saida'] == k) / len(fechados):.0%}" for k in ("SL", "TP", "manual")))
    mod = [l for l in linhas if l["n_sl"] > 1 or l["n_tp"] > 1]
    logging.info(f"  stops/alvos alterados durante o episódio (várias ordens): {len(mod) / n:.0%}")
    logging.info("LEITURA: se poucas carteiras usam SL/TP, ou se os stops só aparecem muito depois da abertura ou mudam muito, "
          "copiá-los dá pouco. Se a maioria define stops perto da abertura e sai por eles, vale a pena copiar a estrutura "
          "(a distância ao stop e ao alvo), não o preço exato.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sltp":
        carts = sys.argv[2:]
        if not carts:
            import requests
            import copytrade_recorder as rec
            rows = requests.get(rec.LEADERBOARD_URL, timeout=30).json().get("leaderboardRows", [])
            carts = [w["address"] for w in rec.escolher_carteiras(rows)[0]]
        executar_sltp(carts)
    elif len(sys.argv) > 1 and sys.argv[1] == "retro":
        carts = sys.argv[2:]
        if not carts:
            import requests
            import copytrade_recorder as rec
            rows = requests.get(rec.LEADERBOARD_URL, timeout=30).json().get("leaderboardRows", [])
            carts = [w["address"] for w in rec.escolher_carteiras(rows)[0]]
            logging.info("Carteiras escolhidas pelo critério do teu bot:", carts)
        executar_retro(carts)
    else:
        executar(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
