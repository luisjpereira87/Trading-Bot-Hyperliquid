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


def simular(eventos, mids, atraso_s, fee=FEE, slip=SLIPPAGE, nocional=NOCIONAL):
    """Devolve a lista de episódios fechados: {wallet, coin, t_abertura, t_fecho, pnl, bruto}."""
    pos, ep, out, sem_preco = {}, {}, [], 0
    for ev in eventos:
        chave = (ev["wallet"], ev["coin"])
        t = ev["ts"] + atraso_s * 1000
        px = preco(mids, ev["coin"], t)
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
        eps, sp = simular(eventos, mids, d)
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


if __name__ == "__main__":
    executar(sys.argv[1] if len(sys.argv) > 1 else DATA_DIR)
