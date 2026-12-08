"""
Backtest de copy trade sobre os ficheiros gravados pelo copytrade_recorder.py.
O follower copia com ATRASO (para ver a sensibilidade), a preço mid + slippage, com comissões.

Regras (configuráveis): abrir -> abre NOCIONAL; reduzir -> reduz a mesma fração; fechar -> fecha o resto;
inverter -> fecha e abre ao contrário; aumentar -> ignorado (COPIAR_AUMENTOS=False).
Mede: acerto, PnL bruto e líquido, sensibilidade ao atraso, resultado por carteira, duas metades e drawdown.
"""
import asyncio
import bisect
import json
import os
import sys
import time
from collections import defaultdict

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
        print("Sem eventos gravados. Corre o copytrade_recorder.py durante dias/semanas primeiro.")
        return
    carteiras = sorted({e["wallet"] for e in eventos})
    print(f"{len(eventos)} eventos de {len(carteiras)} carteiras, de {min(e['ts'] for e in eventos)} a {max(e['ts'] for e in eventos)} (ms)")
    print(f"Copia: nocional {NOCIONAL:.0f} por posição, comissão {FEE:.3%} e slippage {SLIPPAGE:.2%} por execução; aumentos "
          f"{'copiados' if COPIAR_AUMENTOS else 'ignorados'}.\n")
    print("SENSIBILIDADE AO ATRASO (todas as carteiras)")
    print(f"{'atraso':>7} {'episódios':>9} {'sem preço':>9} {'acerto':>6} {'bruto':>9} {'custos':>8} {'líquido':>9} {'/episódio':>9} {'DD':>7}")
    resultados = {}
    for d in ATRASOS_S:
        eps, sp = simular(eventos, lambda ev, t, a: preco(mids, ev["coin"], t), d)
        resultados[d] = eps
        if not eps:
            print(f"{d:6d}s  sem episódios fechados")
            continue
        bruto, liq = sum(e["bruto"] for e in eps), sum(e["pnl"] for e in eps)
        print(f"{d:6d}s {len(eps):9d} {sp:9d} {sum(1 for e in eps if e['pnl'] > 0) / len(eps):6.0%} {bruto:>+9,.0f} "
              f"{bruto - liq:8,.0f} {liq:>+9,.0f} {liq / len(eps):>+9.1f} {_dd(eps):7,.0f}")
    base = ATRASOS_S[min(2, len(ATRASOS_S) - 1)]
    eps = resultados.get(base) or []
    if eps:
        print(f"\nPOR CARTEIRA (atraso {base}s)")
        for w in carteiras:
            ew = [e for e in eps if e["wallet"] == w]
            if ew:
                print(f"  {w[:8]}…  episódios {len(ew):4d}  acerto {sum(1 for e in ew if e['pnl'] > 0) / len(ew):4.0%}  "
                      f"PnL {sum(e['pnl'] for e in ew):>+9,.0f}")
        meio = (min(e["t0"] for e in eps) + max(e["t1"] for e in eps)) / 2
        h1 = sum(e["pnl"] for e in eps if e["t0"] < meio)
        h2 = sum(e["pnl"] for e in eps if e["t0"] >= meio)
        print(f"\nDUAS METADES (por tempo, atraso {base}s): 1ª {h1:>+,.0f} | 2ª {h2:>+,.0f}")
    print("\nLEITURA: se o PnL desaparece com atrasos de 5 a 30 s, a vantagem da carteira não é copiável. "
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


MAX_DIAS_RETRO = 14                       # só analisa os eventos dos últimos N dias (None = todos): limita o download


def _janelas(ts, ini=120_000, fim=720_000, gap=300_000):
    """Intervalos [t-2 min, t+12 min] à volta de cada evento, fundidos quando se tocam (ou ficam a < 5 min)."""
    ws = []
    for t in sorted(ts):
        a, b = t - ini, t + fim
        if ws and a <= ws[-1][1] + gap:
            ws[-1][1] = max(ws[-1][1], b)
        else:
            ws.append([a, b])
    return [(a // 60_000 * 60_000, b // 60_000 * 60_000) for a, b in ws]


def _cache_candles(coin, cache_dir):
    caminho = os.path.join(cache_dir, f"candles1m_{coin}.json")
    return caminho, ({int(c[0]): c for c in json.load(open(caminho))} if os.path.exists(caminho) else {})


async def baixar_candles_varias(pedidos, cache_dir=DATA_DIR, exchange_factory=None, log=print):
    """Descarrega (Binance, COIN/USDT) só as velas de 1 min que faltam, com UMA ligação para todas as moedas.
    Para cada moeda escolhe entre janelas à volta dos eventos e o intervalo completo, o que tiver menos pedidos.
    NÃO testado com a rede real aqui (testado com uma exchange simulada)."""
    import math
    os.makedirs(cache_dir, exist_ok=True)
    if exchange_factory is None:
        from ccxt.async_support import binance
        exchange_factory = lambda: binance({"enableRateLimit": True})
    ex = exchange_factory()
    try:
        await ex.load_markets()
        for coin, ts in sorted(pedidos.items()):
            caminho, velas = _cache_candles(coin, cache_dir)
            if f"{coin}/USDT" not in ex.markets:
                log(f"[{coin}] sem par {coin}/USDT na Binance: eventos desta moeda ficam sem preço")
                continue
            janelas = _janelas(ts)
            req_j = sum(math.ceil(((b - a) / 60_000 + 1) / 1000) for a, b in janelas)
            req_full = math.ceil(((janelas[-1][1] - janelas[0][0]) / 60_000 + 1) / 1000)
            usar = janelas if req_j < req_full else [(janelas[0][0], janelas[-1][1])]
            n_req = 0
            for a, b in usar:
                if all(m in velas for m in range(a, b + 1, 60_000)):
                    continue
                since = a
                while since <= b:
                    lote = await ex.fetch_ohlcv(f"{coin}/USDT", "1m", since=since, limit=1000)
                    n_req += 1
                    if not lote:
                        break
                    for c in lote:
                        velas[int(c[0])] = c
                    since = int(lote[-1][0]) + 60_000
                    if len(lote) < 1000:
                        break
            json.dump([velas[k] for k in sorted(velas)], open(caminho, "w"))
            log(f"[{coin}] {len(ts)} eventos | {len(usar)} {'janelas' if usar is janelas else 'intervalo completo'} | {n_req} pedidos")
    finally:
        await ex.close()


def candles_1m(coin, t0, t1, cache_dir=DATA_DIR):
    """Lê as velas de 1 min já em cache (ver baixar_candles_varias)."""
    return _cache_candles(coin, cache_dir)[1]


def preco_candles(velas, t_ms):
    """Preço no instante t por interpolação linear dentro da vela de 1 min (abertura -> fecho)."""
    m = t_ms // 60_000 * 60_000
    c = velas.get(m)
    if c is None:
        return None
    return c[1] + (c[4] - c[1]) * (t_ms - m) / 60_000


def executar_retro(carteiras, buscar=buscar_fills, candles=candles_1m, atrasos=ATRASOS_RETRO_S, max_dias=None):
    import asyncio, time
    t_ini = time.time()
    max_dias = MAX_DIAS_RETRO if max_dias is None else max_dias
    todos, resumo = [], {}
    for w in carteiras:
        print(f"A buscar fills de {w[:8]}… ", end="", flush=True)
        fills = buscar(w)
        print(f"{len(fills)} fills")
        ev = eventos_de_fills(fills, w)
        todos += ev
        if fills:
            dias = (fills[-1]["time"] - fills[0]["time"]) / 86_400_000
            pnl = sum(float(f.get("closedPnl", 0)) - float(f.get("fee", 0)) for f in fills)
            resumo[w] = (len(fills), dias, pnl, len(ev))
    if not todos:
        print("Sem fills. Confirma as carteiras e a ligação.")
        return
    if max_dias:
        corte = max(e["ts"] for e in todos) - max_dias * 86_400_000
        antes = len(todos)
        todos = [e for e in todos if e["ts"] >= corte]
        print(f"Só os últimos {max_dias} dias: {len(todos)} de {antes} eventos (para limitar o download de velas)")
    print("CARTEIRAS (últimos fills disponíveis)")
    for w, (nf, dias, pnl, ne) in resumo.items():
        print(f"  {w[:8]}…  {nf} fills em {dias:.1f} dias | PnL realizado líquido da carteira {pnl:>+11,.0f} | {ne} eventos")
    print("  (carteiras escolhidas pelo desempenho recente: o PnL acima já vem com viés de seleção)\n")
    velas = {}
    if candles is candles_1m:
        pedidos = {c: [e["ts"] for e in todos if e["coin"] == c] for c in {e["coin"] for e in todos}}
        print(f"A descarregar velas de 1 min de {len(pedidos)} moedas (só na 1.ª vez; fica em cache)…")
        asyncio.run(baixar_candles_varias(pedidos))
    for coin in sorted({e["coin"] for e in todos}):
        ts = [e["ts"] for e in todos if e["coin"] == coin]
        velas[coin] = candles(coin, min(ts), max(ts) + 3_600_000)
    print(f"Dados prontos em {time.time() - t_ini:.0f} s.\n")
    def preco_fn(ev, t, atraso):
        if atraso == 0:
            return ev["mid"]                          # o preço a que a própria carteira executou (limite ideal)
        v = velas.get(ev["coin"])
        return preco_candles(v, t) if v else None
    print(f"Copia: nocional {NOCIONAL:.0f} por posição, comissão {FEE:.3%} e slippage {SLIPPAGE:.2%} por execução; "
          f"atraso 0 = ao preço do fill da carteira (ideal, impossível na prática)")
    print(f"{'atraso':>7} {'episódios':>9} {'sem preço':>9} {'acerto':>6} {'bruto':>9} {'custos':>8} {'líquido':>9} {'/episódio':>9} {'DD':>7}")
    res = {}
    for d in atrasos:
        eps, sp = simular(sorted(todos, key=lambda e: e["ts"]), preco_fn, d)
        res[d] = eps
        if not eps:
            print(f"{d:6d}s  sem episódios fechados")
            continue
        bruto, liq = sum(e["bruto"] for e in eps), sum(e["pnl"] for e in eps)
        print(f"{d:6d}s {len(eps):9d} {sp:9d} {sum(1 for e in eps if e['pnl'] > 0) / len(eps):6.0%} {bruto:>+9,.0f} "
              f"{bruto - liq:8,.0f} {liq:>+9,.0f} {liq / len(eps):>+9.1f} {_dd(eps):7,.0f}")
    base = 60 if 60 in res and res[60] else None
    if base:
        print(f"\nPOR CARTEIRA (atraso {base}s)")
        for w in carteiras:
            ew = [e for e in res[base] if e["wallet"] == w]
            if ew:
                print(f"  {w[:8]}…  episódios {len(ew):4d}  acerto {sum(1 for e in ew if e['pnl'] > 0) / len(ew):4.0%}  "
                      f"PnL {sum(e['pnl'] for e in ew):>+9,.0f}")
    print("\nLEITURA: compara o líquido a 0 s (ideal) com os atrasos realistas (30 s a 5 min). Se cair a pique, a vantagem "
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
        print("Nenhum episódio coberto pelas ordens históricas (a API só devolve as 2.000 ordens mais recentes).")
        return
    n = len(linhas)
    com_sl, com_tp = [l for l in linhas if l["sl"]], [l for l in linhas if l["tp"]]
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    print(f"EPISÓDIOS COBERTOS PELAS ORDENS: {n}")
    print(f"  com stop loss:   {len(com_sl) / n:4.0%} | distância mediana à entrada {100 * med([l['sl']['dist'] for l in com_sl]):.2f}% "
          f"| aparece {med([l['sl']['atraso'] for l in com_sl]):.0f} s depois de abrir (mediana)")
    print(f"  com take profit: {len(com_tp) / n:4.0%} | distância mediana à entrada {100 * med([l['tp']['dist'] for l in com_tp]):.2f}% "
          f"| aparece {med([l['tp']['atraso'] for l in com_tp]):.0f} s depois de abrir (mediana)")
    print(f"  sem SL nem TP:   {sum(1 for l in linhas if not l['sl'] and not l['tp']) / n:4.0%}")
    fechados = [l for l in linhas if l["saida"]]
    if fechados:
        print(f"  como saem (episódios fechados: {len(fechados)}): "
              + " | ".join(f"{k} {sum(1 for l in fechados if l['saida'] == k) / len(fechados):.0%}" for k in ("SL", "TP", "manual")))
    mod = [l for l in linhas if l["n_sl"] > 1 or l["n_tp"] > 1]
    print(f"  stops/alvos alterados durante o episódio (várias ordens): {len(mod) / n:.0%}")
    print("LEITURA: se poucas carteiras usam SL/TP, ou se os stops só aparecem muito depois da abertura ou mudam muito, "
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
        dias = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--dias=")), None)
        carts = [a for a in sys.argv[2:] if not a.startswith("--")]
        if not carts:
            import requests
            import copytrade_recorder as rec
            rows = requests.get(rec.LEADERBOARD_URL, timeout=30).json().get("leaderboardRows", [])
            carts = [w["address"] for w in rec.escolher_carteiras(rows)[0]]
            print("Carteiras escolhidas pelo critério do teu bot:", carts)
        executar_retro(carts, max_dias=dias)
    else:
        executar(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
