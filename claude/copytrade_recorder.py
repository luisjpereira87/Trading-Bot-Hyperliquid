"""
Grava em ficheiros o que as carteiras seguidas fazem (só dados PÚBLICOS: não precisa de chaves).
Serve para construir o histórico que o bot não tem, para testarmos o copy trade com dados reais.

  dados_copytrade/eventos.jsonl      abrir / aumentar / reduzir / fechar / inverter, com o preço mid nesse instante
  dados_copytrade/mids.jsonl         preços mid das moedas seguidas, a cada MIDS_INTERVAL segundos
  dados_copytrade/snapshots.jsonl    posições completas de cada carteira, a cada SNAPSHOT_INTERVAL segundos
  dados_copytrade/leaderboard.jsonl  linhas do leaderboard (para testar a seleção por janelas mais tarde)
  dados_copytrade/ordens.jsonl       ordens-gatilho (SL/TP) abertas de cada carteira: no evento, 30 s depois e a cada snapshot

Correr:  python copytrade_recorder.py     (deixa a correr dias/semanas; o backtest vem depois)
"""
import asyncio
import json
import logging
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.getenv("COPYTRADE_PATH", os.path.join(BASE_DIR, "dados_copytrade"))
INFO_URL = "https://api.hyperliquid.xyz/info"
LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
WALLETS_FIXAS = []              # se preencheres, ignora a seleção pelo leaderboard
N_CARTEIRAS, JANELA, MIN_ROI, MAX_ROI, MIN_SALDO = 10, "month", 2.0, 10.0, 10_000
MIDS_INTERVAL = 10              # segundos
SNAPSHOT_INTERVAL = 900         # segundos
LEADERBOARD_INTERVAL = 86_400   # segundos
HEARTBEAT_S = 900                # linha de estado "♥" de 60 em 60 s
STALE_WS_S = 300                # avisa se uma carteira não enviar nada durante 5 min


log = logging.getLogger("copytrade")

def eh_reconexao(e):
    """O servidor fecha ligações periodicamente (código 1000): é uma reconexão normal, não um erro."""
    txt = str(e)
    return "Connection closed" in txt or "closing code 1000" in txt


def _hms(seg):
    seg = int(seg)
    return f"{seg // 3600}h{(seg % 3600) // 60:02d}m{seg % 60:02d}s"


def _fmt(seg):
    return "—" if seg is None else (f"{seg:.0f}s" if seg < 120 else _hms(seg))


def _append(nome, obj):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, nome), "a") as f:
        f.write(json.dumps(obj) + "\n")


def parse_positions(positions):
    """Lista de posições do ccxt -> {símbolo: {size, side, leverage, entry_price}} (só posições abertas)."""
    out = {}
    for pos in positions:
        contracts = float(pos.get("contracts") or 0)
        if contracts <= 0:
            continue
        raw = pos.get("info", {}).get("position", {})
        lev = raw.get("leverage", {})
        out[pos["symbol"]] = {
            "size": contracts, "side": pos.get("side"),
            "leverage": lev.get("value", pos.get("leverage", 1)) if isinstance(lev, dict) else pos.get("leverage", 1),
            "entry_price": float(raw.get("entryPx", pos.get("entryPrice", 0)) or 0),
        }
    return out


def diff_positions(prev, curr, rel_tol=1e-6):
    """Compara dois estados e devolve os eventos: abrir, aumentar, reduzir, fechar, inverter (mudança de lado)."""
    eventos = []
    for sym in sorted(set(prev) | set(curr)):
        p, c = prev.get(sym), curr.get(sym)
        if p is None and c is not None:
            eventos.append({"tipo": "abrir", "symbol": sym, "side": c["side"], "size_prev": 0.0, "size": c["size"],
                            "leverage": c["leverage"], "entry_px": c["entry_price"]})
        elif p is not None and c is None:
            eventos.append({"tipo": "fechar", "symbol": sym, "side": p["side"], "size_prev": p["size"], "size": 0.0,
                            "leverage": p["leverage"], "entry_px": p["entry_price"]})
        elif p["side"] != c["side"]:
            eventos.append({"tipo": "inverter", "symbol": sym, "side": c["side"], "side_prev": p["side"],
                            "size_prev": p["size"], "size": c["size"], "leverage": c["leverage"],
                            "entry_px": c["entry_price"]})
        elif abs(c["size"] - p["size"]) > rel_tol * max(p["size"], 1e-12):
            eventos.append({"tipo": "aumentar" if c["size"] > p["size"] else "reduzir", "symbol": sym,
                            "side": c["side"], "size_prev": p["size"], "size": c["size"],
                            "leverage": c["leverage"], "entry_px": c["entry_price"]})
    return eventos


def escolher_carteiras(rows, n=N_CARTEIRAS, janela=JANELA):
    """O MESMO critério do teu bot (ROI entre MIN_ROI e MAX_ROI, saldo mínimo, maior PnL)."""
    parsed = []
    for row in rows:
        perf = {item[0]: item[1] for item in row.get("windowPerformances", [])}.get(janela, {})
        parsed.append({"address": row.get("ethAddress"), "accountValue": float(row.get("accountValue", 0)),
                       "pnl": float(perf.get("pnl", 0)), "roi": float(perf.get("roi", 0))})
    ok = [w for w in parsed if MIN_ROI <= w["roi"] <= MAX_ROI and w["accountValue"] >= MIN_SALDO]
    return sorted(ok, key=lambda w: w["pnl"], reverse=True)[:n], parsed


def filtrar_triggers(ordens):
    """Das ordens abertas (frontendOpenOrders), só as de gatilho que reduzem posição (stop loss / take profit)."""
    campos = ("coin", "side", "orderType", "triggerPx", "sz", "reduceOnly", "isPositionTpsl", "oid", "timestamp")
    return [{k: o.get(k) for k in campos} for o in (ordens or []) if o.get("isTrigger") and o.get("reduceOnly", True)]


class CopyTradeRecorder:
    def __init__(self, callback=None):
        """callback: corrotina chamada com cada evento gravado (ex.: o seguidor que cria ordens)."""
        self.wallets, self.last_mids, self.tracked, self.estado = [], {}, set(), {}
        self.callback = callback
        self.t0, self.msgs, self.ultima_msg = time.time(), {}, {}
        self.n_eventos, self.n_erros, self.mids_ok, self.extra_status = 0, 0, None, None
        self.n_reconexoes = 0

    async def _chamar(self, ev):
        try:
            await self.callback(ev)
        except Exception as e:
            self.n_erros += 1
            self._cb_erros = getattr(self, "_cb_erros", 0) + 1
            log.error(f"callback: {e}", exc_info=self._cb_erros <= 3)      # traceback completo nas 3 primeiras vezes

    async def processar_estado(self, wallet, prev, curr, ts):
        """Compara dois estados de posições, grava os eventos e avisa o callback. Devolve os eventos."""
        eventos = diff_positions(prev, curr)
        self.n_eventos += len(eventos)
        for ev in eventos:
            coin = ev["symbol"].split("/")[0]
            self.tracked.add(coin)
            mid = self.last_mids.get(coin)
            ev.update({"ts": ts, "wallet": wallet, "coin": coin, "mid": float(mid) if mid else None})
            _append("eventos.jsonl", ev)
            log.info(f"[{wallet[:6]}] {ev['tipo']} {ev['side']} {coin} {ev['size_prev']} -> {ev['size']}")
            for espera in (0, 30):
                asyncio.create_task(self.registar_ordens(wallet, f"evento:{ev['tipo']}:{coin}", espera))
            if self.callback:
                asyncio.create_task(self._chamar(ev))
        return eventos

    async def _post(self, payload):
        import requests
        r = await asyncio.to_thread(requests.post, INFO_URL, json=payload, timeout=10)
        r.raise_for_status()
        return r.json()

    async def registar_ordens(self, wallet, motivo, espera_s=0):
        """Fotografia das ordens SL/TP da carteira (os stops costumam aparecer segundos DEPOIS da abertura)."""
        try:
            if espera_s:
                await asyncio.sleep(espera_s)
            ordens = await self._post({"type": "frontendOpenOrders", "user": wallet})
            _append("ordens.jsonl", {"ts": int(time.time() * 1000), "wallet": wallet, "motivo": motivo,
                                     "ordens": filtrar_triggers(ordens)})
        except Exception as e:
            log.error(f"ordens [{wallet[:6]}]: {e}")

    async def registar_leaderboard(self):
        import requests
        r = await asyncio.to_thread(requests.get, LEADERBOARD_URL, timeout=30)
        r.raise_for_status()
        escolhidas, parsed = escolher_carteiras(r.json().get("leaderboardRows", []))
        top = sorted([w for w in parsed if w["accountValue"] >= MIN_SALDO], key=lambda w: w["pnl"], reverse=True)[:300]
        _append("leaderboard.jsonl", {"ts": int(time.time() * 1000), "janela": JANELA, "linhas": top,
                                      "escolhidas": [w["address"] for w in escolhidas]})
        return [w["address"] for w in escolhidas]

    async def poll_mids(self):
        while True:
            try:
                mids = await self._post({"type": "allMids"})
                self.last_mids = mids
                self.mids_ok = time.time()
                sel = {c: float(mids[c]) for c in self.tracked if c in mids}
                if sel:
                    _append("mids.jsonl", {"ts": int(time.time() * 1000), "mids": sel})
            except Exception as e:
                self.n_erros += 1
                log.error(f"mids: {e}")
            await asyncio.sleep(MIDS_INTERVAL)

    async def heartbeat(self):
        """Linha de estado periódica + avisos: serve para saber que o bot está vivo (e quando algo para)."""
        ultimo_ficheiro = 0.0
        while True:
            await asyncio.sleep(HEARTBEAT_S)
            ag = time.time()
            ult = (ag - max(self.ultima_msg.values())) if self.ultima_msg else None
            mids = (ag - self.mids_ok) if self.mids_ok else None
            partes = [f"♥ {time.strftime('%H:%M:%S')}", f"a correr há {_hms(ag - self.t0)}", f"carteiras {len(self.wallets)}",
                      f"msgs {sum(self.msgs.values())} (última há {_fmt(ult)})", f"eventos {self.n_eventos}",
                      f"erros {self.n_erros}", f"reconexões {self.n_reconexoes}", f"mids há {_fmt(mids)}", f"moedas {len(self.tracked)}"]
            if self.extra_status:
                try:
                    partes.append(await self.extra_status())
                except Exception as e:
                    partes.append(f"estado do executor: erro {e}")
            log.info(" | ".join(partes))
            if mids is None or mids > 3 * MIDS_INTERVAL:
                log.warning(f"⚠ preços mid sem atualização há {_fmt(mids)}: a ligação REST pode ter parado")
            for w in self.wallets:
                u = self.ultima_msg.get(w)
                if u is None or ag - u > STALE_WS_S:
                    quando = "desde o arranque" if u is None else f"há {_hms(ag - u)}"
                    log.warning(f"⚠ [{w[:6]}] sem mensagens {quando} (pode ser normal se o WebSocket só emite com alterações; "
                          f"se persistir, reinicia)")
            if ag - ultimo_ficheiro >= 600:                    # no ficheiro, de 10 em 10 min
                ultimo_ficheiro = ag
                _append("heartbeat.jsonl", {"ts": int(ag * 1000), "msgs": sum(self.msgs.values()), "eventos": self.n_eventos,
                                            "erros": self.n_erros, "ultima_msg_s": ult, "mids_s": mids})

    async def snapshot_loop(self):
        while True:
            await asyncio.sleep(SNAPSHOT_INTERVAL)
            for w, est in list(self.estado.items()):
                _append("snapshots.jsonl", {"ts": int(time.time() * 1000), "wallet": w, "posicoes": est})
                asyncio.create_task(self.registar_ordens(w, "snapshot"))

    async def leaderboard_loop(self):
        while True:
            await asyncio.sleep(LEADERBOARD_INTERVAL)
            try:
                await self.registar_leaderboard()
            except Exception as e:
                log.error(f"leaderboard: {e}")

    async def watch_wallet(self, wallet):
        import ccxt.pro as ccxtpro
        client = ccxtpro.hyperliquid()
        prev, inicial = {}, True
        try:
            while True:
                try:
                    positions = await client.watch_positions(params={"user": wallet})
                    curr, ts = parse_positions(positions), int(time.time() * 1000)
                    self.estado[wallet] = curr
                    self.msgs[wallet] = self.msgs.get(wallet, 0) + 1
                    self.ultima_msg[wallet] = time.time()
                    if inicial:
                        prev, inicial = curr, False
                        for sym in curr:
                            self.tracked.add(sym.split("/")[0])
                        _append("snapshots.jsonl", {"ts": ts, "wallet": wallet, "posicoes": curr})
                        log.info(f"[{wallet[:6]}] estado inicial: {len(curr)} posições abertas ({', '.join(c.split('/')[0] for c in curr) or '—'})")
                        continue
                    await self.processar_estado(wallet, prev, curr, ts)
                    prev = curr
                except Exception as e:
                    if eh_reconexao(e):
                        self.n_reconexoes += 1
                        log.warning(f"[{wallet[:6]}] ligação fechada pelo servidor: a reconectar")
                        await asyncio.sleep(1)
                    else:
                        self.n_erros += 1
                        log.error(f"[{wallet[:6]}] erro: {e} (nova tentativa em 5 s)")
                        await asyncio.sleep(5)
        finally:
            await client.close()

    async def run(self):
        escolhidas = await self.registar_leaderboard()
        self.wallets = WALLETS_FIXAS or escolhidas
        if not self.wallets:
            log.warning("Nenhuma carteira cumpre os critérios.")
            return
        log.info(f"A gravar: {self.wallets}", )
        await asyncio.gather(self.poll_mids(), self.snapshot_loop(), self.leaderboard_loop(), self.heartbeat(),
                             *[self.watch_wallet(w) for w in self.wallets])


if __name__ == "__main__":
    try:
        asyncio.run(CopyTradeRecorder().run())
    except KeyboardInterrupt:
        print("\nGravação interrompida.")
