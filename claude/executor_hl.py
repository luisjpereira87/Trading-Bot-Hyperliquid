"""
executor_hl.py — criação de ordens na Hyperliquid (via ccxt) com travões de segurança.

POR DEFEITO: dry_run=True (só regista o que faria) e testnet. Nunca ponhas chaves no código:
usa variáveis de ambiente (HL_WALLET_ADDRESS, HL_PRIVATE_KEY) e, de preferência, uma API wallet (agente).

Regras que o código impõe:
  - nunca fica uma posição sem stop confirmado: se o SL não aparecer nas ordens abertas, fecha a posição;
  - o SL tem de ficar bem antes da liquidação (a fórmula e, depois do fill, o preço de liquidação da exchange);
  - limites de nocional, exposição total, nº de posições, alavancagem, slippage e perda diária;
  - ficheiro de paragem de emergência (cria um ficheiro chamado STOP e nada novo é aberto);
  - uma ordem de cada vez por moeda; depois de um erro, confirma o estado antes de repetir.

AVISO: validado só contra uma exchange simulada. Antes de qualquer dinheiro real: dry-run, depois testnet com
tamanho mínimo, e confirma na interface da Hyperliquid que as ordens SL/TP aparecem com o preço e o tamanho certos.
"""
import asyncio
import json
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass


log = logging.getLogger("copytrade")

@dataclass
class Limites:
    max_notional_trade: float = 50.0        # USDC por posição
    max_exposicao_total: float = 150.0      # USDC somados
    max_alavancagem: float = 5.0
    max_posicoes: int = 3
    max_slippage: float = 0.003             # 0,3% do preço mid
    perda_diaria_max_pct: float = 0.05      # pára de abrir se o capital cair 5% desde o arranque
    sl_max_pct: float = 0.05
    fracao_da_liquidacao: float = 0.5       # o SL tem de ficar a <= 50% da distância à liquidação
    cooldown_s: float = 30.0                # intervalo mínimo entre aberturas da mesma moeda


def liquidation_distance(leverage, max_leverage, side=1):
    """Distância (fração do preço) até à liquidação em margem isolada: mmr = 1/(2*máx. alavancagem do ativo)."""
    mmr = 1.0 / (2.0 * max_leverage)
    return (1.0 / leverage - mmr) / (1.0 - mmr * side)


class ExecutorHL:
    def __init__(self, exchange, dry_run=True, limites=None, kill_file="STOP", log_file="dados_copytrade/execucao.jsonl",
                 max_leverage_ativo=20.0):
        faltam = [a for a in ("create_order", "fetch_open_orders", "fetch_positions", "fetch_ticker") if not hasattr(exchange, a)]
        if faltam:
            raise TypeError(f"ExecutorHL precisa de um objeto exchange do ccxt, mas recebeu {type(exchange).__name__} "
                            f"({str(exchange)[:40]!r}): faltam {faltam}. Verifica os argumentos de ExecutorHL(...)/montar(...).")
        self.ex, self.dry_run, self.lim = exchange, dry_run, limites or Limites()
        self.kill_file, self.log_file, self.max_lev_ativo = kill_file, log_file, max_leverage_ativo
        self.locks, self.ultimo, self.protecoes, self.equity_inicio = {}, {}, {}, None
        self.contadores = Counter()
        if not self.dry_run and not getattr(exchange, "isSandboxModeEnabled", False):
            log.warning("ATENÇÃO: o executor vai enviar ordens para a MAINNET (dinheiro real).")

    # ------------------------------------------------------------------ utilitários
    def modo(self):
        if self.dry_run:
            return "DRY-RUN"
        return "TESTNET" if getattr(self.ex, "isSandboxModeEnabled", False) else "MAINNET: DINHEIRO REAL"

    def resumo(self):
        c = self.contadores
        erros = sum(v for k, v in c.items() if k.startswith("erro"))
        return (f"executor [{self.modo()}]: abertas {c['protecoes_ok'] + c['dry_run_abrir']} | "
                f"recusadas {c['recusado']} | ignoradas {c['reducao_ignorada_abaixo_do_minimo']} | erros {erros} | "
                f"emergência {c['fecho_de_emergencia']}")

    def _log(self, tipo, **kw):
        self.contadores[tipo] += 1
        reg = {"ts": int(time.time() * 1000), "tipo": tipo, "dry_run": self.dry_run, **kw}
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        with open(self.log_file, "a") as f:
            f.write(json.dumps(reg, default=str) + "\n")
        nivel = (log.error if tipo.startswith("erro") or tipo.startswith("ORDENS_POR_CANCELAR") else
                 log.warning if tipo in ("recusado", "fecho_de_emergencia", "reducao_ignorada_abaixo_do_minimo") else log.info)
        nivel(f"[exec] {tipo} {kw}")

    def _lock(self, symbol):
        return self.locks.setdefault(symbol, asyncio.Lock())

    async def _mid(self, symbol):
        t = await self.ex.fetch_ticker(symbol)
        bid, ask = t.get("bid"), t.get("ask")
        return (bid + ask) / 2 if bid and ask else float(t["last"])

    async def _posicao(self, symbol):
        for p in await self.ex.fetch_positions([symbol]):
            if p.get("symbol") == symbol and float(p.get("contracts") or 0) > 0:
                return p
        return None

    async def _posicoes_abertas(self):
        return [p for p in await self.ex.fetch_positions() if float(p.get("contracts") or 0) > 0]

    async def _equity(self):
        bal = await self.ex.fetch_balance()
        return float((bal.get("total") or {}).get("USDC", 0) or 0)

    @staticmethod
    def _precos_gatilho(o):
        out = []
        for k in ("triggerPrice", "stopLossPrice", "takeProfitPrice"):
            if o.get(k):
                out.append(float(o[k]))
        raw = (o.get("info") or {}).get("triggerPx")
        if raw:
            out.append(float(raw))
        return out

    # ------------------------------------------------------------------ verificações
    async def _recusa(self, symbol, side, notional, sl_pct, leverage):
        L = self.lim
        if os.path.exists(self.kill_file):
            return "paragem de emergência ativa (ficheiro STOP)"
        if side not in ("long", "short"):
            return "lado inválido"
        if not (0 < sl_pct <= L.sl_max_pct):
            return f"SL fora de 0-{L.sl_max_pct:.1%}"
        if notional > L.max_notional_trade:
            return f"nocional {notional} acima do limite {L.max_notional_trade}"
        if leverage > L.max_alavancagem:
            return f"alavancagem {leverage} acima do limite {L.max_alavancagem}"
        if time.time() - self.ultimo.get(symbol, 0) < L.cooldown_s:
            return "cooldown da moeda"
        liq = liquidation_distance(leverage, self.max_lev_ativo, 1 if side == "long" else -1)
        if sl_pct > L.fracao_da_liquidacao * liq:
            return f"SL {sl_pct:.2%} demasiado perto da liquidação ({liq:.2%} com {leverage}x)"
        mercado = (getattr(self.ex, "markets", None) or {}).get(symbol) or {}
        minimo = (((mercado.get("limits") or {}).get("cost") or {}).get("min")) or 10.0
        if notional < minimo:
            return f"nocional abaixo do mínimo da exchange ({minimo})"
        if await self._posicao(symbol):
            return "já existe posição nesta moeda"
        abertas = await self._posicoes_abertas()
        if len(abertas) >= L.max_posicoes:
            return f"já há {len(abertas)} posições abertas"
        expo = sum(abs(float(p.get("notional") or 0)) for p in abertas)
        if expo + notional > L.max_exposicao_total:
            return "exposição total acima do limite"
        eq = await self._equity()
        if self.equity_inicio is None:
            self.equity_inicio = eq
        if self.equity_inicio and eq < self.equity_inicio * (1 - L.perda_diaria_max_pct):
            return "perda diária máxima atingida"
        return None

    # ------------------------------------------------------------------ abrir
    async def abrir(self, symbol, side, notional, sl_pct, tp_pct=None, leverage=3):
        async with self._lock(symbol):
            motivo = await self._recusa(symbol, side, notional, sl_pct, leverage)
            if motivo:
                self._log("recusado", symbol=symbol, side=side, motivo=motivo)
                return {"ok": False, "motivo": motivo}
            mid = await self._mid(symbol)
            amount = float(self.ex.amount_to_precision(symbol, notional / mid))
            sinal = 1 if side == "long" else -1
            sl_px = mid * (1 - sinal * sl_pct)
            tp_px = mid * (1 + sinal * tp_pct) if tp_pct else None
            if self.dry_run:
                self._log("dry_run_abrir", symbol=symbol, side=side, amount=amount, mid=mid, sl=sl_px, tp=tp_px, leverage=leverage)
                return {"ok": True, "dry_run": True, "amount": amount, "sl": sl_px, "tp": tp_px}
            if not await self._cancelar_ordens(symbol):       # ordens SL/TP antigas poderiam "confirmar" proteções falsas
                return {"ok": False, "motivo": "há ordens antigas nesta moeda que não consegui cancelar"}
            try:
                await self.ex.set_leverage(leverage, symbol, {"marginMode": "isolated"})
            except Exception as e:
                self._log("erro_alavancagem", symbol=symbol, erro=str(e))
                return {"ok": False, "motivo": f"não consegui definir alavancagem/margem isolada: {e}"}
            lado = "buy" if side == "long" else "sell"
            slip = self.lim.max_slippage
            self.ultimo[symbol] = time.time()
            try:
                ordem = await self.ex.create_order(symbol, "market", lado, amount, mid, {"slippage": slip})
                self._log("entrada_enviada", symbol=symbol, side=side, amount=amount, ordem=str(ordem.get("id") if isinstance(ordem, dict) else ordem))
            except Exception as e:
                self._log("erro_entrada", symbol=symbol, erro=str(e))
                await asyncio.sleep(1)                           # nunca repetir às cegas: vê se abriu mesmo
                if not await self._posicao(symbol):
                    return {"ok": False, "motivo": f"entrada falhou: {e}"}
            pos = None
            for _ in range(5):
                pos = await self._posicao(symbol)
                if pos:
                    break
                await asyncio.sleep(1)
            if not pos:
                self._log("sem_fill", symbol=symbol)
                return {"ok": False, "motivo": "ordem não preencheu (nada a proteger)"}
            entry, size = float(pos["entryPrice"]), float(pos["contracts"])
            sl_px = entry * (1 - sinal * sl_pct)
            tp_px = entry * (1 + sinal * tp_pct) if tp_pct else None
            liq = pos.get("liquidationPrice")
            if liq and abs(entry - sl_px) > self.lim.fracao_da_liquidacao * abs(entry - float(liq)):
                await self._fechar_ja(symbol, "SL demasiado perto do preço de liquidação real")
                return {"ok": False, "motivo": "SL demasiado perto da liquidação real: posição fechada"}
            if not await self._colocar_protecoes(symbol, side, size, sl_px, tp_px):
                await self._fechar_ja(symbol, "proteções não confirmadas")
                return {"ok": False, "motivo": "proteções não confirmadas: posição fechada"}
            self.protecoes[symbol] = (side, sl_px, tp_px)
            return {"ok": True, "entry": entry, "size": size, "sl": sl_px, "tp": tp_px}

    async def _cancelar_ordens(self, symbol):
        """Cancela as ordens abertas da moeda UMA A UMA (cancel_all_orders não existe na Hyperliquid via ccxt)
        e confirma que não sobra nenhuma (ordens SL/TP órfãs seriam perigosas numa posição futura)."""
        for o in await self.ex.fetch_open_orders(symbol):
            try:
                await self.ex.cancel_order(o["id"], symbol)
            except Exception as e:
                self._log("erro_cancelar_ordem", symbol=symbol, id=o.get("id"), erro=str(e))
        restantes = await self.ex.fetch_open_orders(symbol)
        if restantes:
            self._log("ORDENS_POR_CANCELAR_VERIFICA_NA_INTERFACE", symbol=symbol, n=len(restantes))
        return not restantes

    async def _colocar_protecoes(self, symbol, side, size, sl_px, tp_px):
        saida = "sell" if side == "long" else "buy"
        sl_px = float(self.ex.price_to_precision(symbol, sl_px))
        tp_px = float(self.ex.price_to_precision(symbol, tp_px)) if tp_px else None
        for tentativa in range(2):
            try:
                if tentativa:
                    await self._cancelar_ordens(symbol)           # limpa antes de repetir (evita duplicados)
                await self.ex.create_order(symbol, "market", saida, size, sl_px, {"reduceOnly": True, "stopLossPrice": sl_px})
                if tp_px:
                    await self.ex.create_order(symbol, "market", saida, size, tp_px, {"reduceOnly": True, "takeProfitPrice": tp_px})
            except Exception as e:
                self._log("erro_protecao", symbol=symbol, tentativa=tentativa, erro=str(e))
            if await self._confirmar(symbol, sl_px, tp_px):
                self._log("protecoes_ok", symbol=symbol, sl=sl_px, tp=tp_px, size=size)
                return True
            await asyncio.sleep(1)
        return False

    async def _confirmar(self, symbol, sl_px, tp_px):
        """Lê as ordens abertas e confirma que o SL (e o TP) existem, reduce-only, com o preço pedido."""
        ordens = await self.ex.fetch_open_orders(symbol)
        def existe(alvo):
            return any(o.get("reduceOnly") and any(abs(p - alvo) / alvo < 0.002 for p in self._precos_gatilho(o)) for o in ordens)
        return existe(sl_px) and (tp_px is None or existe(tp_px))

    # ------------------------------------------------------------------ fechar
    async def _fechar_ja(self, symbol, motivo):
        self._log("fecho_de_emergencia", symbol=symbol, motivo=motivo)
        return await self._fechar(symbol, 1.0)

    async def fechar(self, symbol, fraction=1.0):
        async with self._lock(symbol):
            return await self._fechar(symbol, fraction)

    async def _fechar(self, symbol, fraction=1.0):
        pos = await self._posicao(symbol)
        if not pos:
            return {"ok": True, "nada_a_fechar": True}
        size = float(pos["contracts"])
        amount = float(self.ex.amount_to_precision(symbol, size * min(1.0, fraction)))
        lado = "sell" if pos["side"] == "long" else "buy"
        mid = await self._mid(symbol)
        minimo = ((((getattr(self.ex, "markets", None) or {}).get(symbol) or {}).get("limits") or {}).get("cost") or {}).get("min") or 10.0
        if fraction < 0.999 and (amount * mid < minimo or (size - amount) * mid < minimo):
            self._log("reducao_ignorada_abaixo_do_minimo", symbol=symbol, valor_reducao=round(amount * mid, 2),
                      valor_restante=round((size - amount) * mid, 2), minimo=minimo)
            return {"ok": True, "ignorada": True}
        if self.dry_run:
            self._log("dry_run_fechar", symbol=symbol, amount=amount, fraction=fraction)
            return {"ok": True, "dry_run": True}
        try:
            await self.ex.create_order(symbol, "market", lado, amount, mid, {"reduceOnly": True, "slippage": self.lim.max_slippage})
        except Exception as e:
            self._log("erro_fecho", symbol=symbol, erro=str(e))
            return {"ok": False, "motivo": str(e)}
        if fraction >= 0.999:
            try:
                await self._cancelar_ordens(symbol)
            except Exception as e:
                self._log("erro_cancelar", symbol=symbol, erro=str(e))
            self.protecoes.pop(symbol, None)
        elif symbol in self.protecoes:                          # fecho parcial: refaz as proteções para o tamanho restante
            side, sl_px, tp_px = self.protecoes[symbol]
            restante = await self._posicao(symbol)
            if restante:
                await self._cancelar_ordens(symbol)
                if not await self._colocar_protecoes(symbol, side, float(restante["contracts"]), sl_px, tp_px):
                    await self._fechar_ja(symbol, "proteções do restante não confirmadas")
        return {"ok": True}


class SeguidorDeEventos:
    """Liga os eventos do gravador (abrir/reduzir/fechar/inverter) ao executor. Aumentos são ignorados.
    - Os eventos de uma moeda são tratados UM DE CADA VEZ e por ordem (um 'fechar' que chega enquanto a abertura ainda
      está em curso espera por ela, em vez de ser ignorado).
    - Cada posição nossa tem uma carteira 'dona': só os eventos dessa carteira a mexem (duas baleias na mesma moeda
      não se atropelam). A inversão da dona fecha e reabre; a inversão de outra carteira é ignorada."""
    def __init__(self, executor, notional=20.0, sl_pct=0.02, tp_pct=0.04, leverage=3, moedas=None):
        self.ex, self.notional, self.sl_pct, self.tp_pct, self.lev, self.moedas = executor, notional, sl_pct, tp_pct, leverage, moedas
        self.dono, self.locks = {}, {}

    @property
    def nossas(self):
        return set(self.dono)

    async def on_event(self, ev):
        if self.moedas and ev.get("coin") not in self.moedas:
            return
        async with self.locks.setdefault(ev["symbol"], asyncio.Lock()):
            await self._tratar(ev)

    async def _abrir(self, sym, ev):
        r = await self.ex.abrir(sym, ev["side"], self.notional, self.sl_pct, self.tp_pct, self.lev)
        if r.get("ok"):
            self.dono[sym] = ev.get("wallet")

    async def _tratar(self, ev):
        sym, tipo, w = ev["symbol"], ev["tipo"], ev.get("wallet")
        if sym in self.dono and not self.ex.dry_run and not await self.ex._posicao(sym):
            self.dono.pop(sym)                                   # a posição fechou por SL/TP: a "dona" já não conta
        dono = self.dono.get(sym)
        if tipo == "abrir":
            if dono:
                self.ex._log("ignorado_moeda_ja_seguida", symbol=sym, dona=str(dono)[:8], evento_de=str(w)[:8])
            else:
                await self._abrir(sym, ev)
        elif tipo == "inverter":
            if dono and dono != w:
                self.ex._log("ignorado_moeda_ja_seguida", symbol=sym, dona=str(dono)[:8], evento_de=str(w)[:8])
                return
            if dono:
                await self.ex.fechar(sym, 1.0)
                self.dono.pop(sym, None)
            await self._abrir(sym, ev)                           # a inversão é uma entrada nova na direção contrária
        elif dono is not None and dono == w and tipo == "reduzir":
            await self.ex.fechar(sym, (ev["size_prev"] - ev["size"]) / ev["size_prev"])
        elif dono is not None and dono == w and tipo == "fechar":
            await self.ex.fechar(sym, 1.0)
            self.dono.pop(sym, None)


def criar_exchange(testnet=True):
    import ccxt.async_support as ccxt

    wallet_address = os.getenv("WALLET_ADDRESS")
    private_key = os.getenv("PRIVATE_KEY")

    if not wallet_address or not private_key:
        raise ValueError(
            "Variáveis de ambiente WALLET_ADDRESS e PRIVATE_KEY devem estar definidas"
        )

    ex = ccxt.hyperliquid({"walletAddress": wallet_address, "privateKey": private_key,
                           "enableRateLimit": True, "timeout": 10000})
    if testnet:
        ex.set_sandbox_mode(True)
    return ex


async def _selftest(executar, mainnet):
    """Teste de ponta a ponta com tamanho mínimo: abre, confirma SL/TP, espera e fecha."""
    if mainnet and os.environ.get("CONFIRMO_DINHEIRO_REAL") != "sim":
        print("Mainnet exige CONFIRMO_DINHEIRO_REAL=sim no ambiente. Abortado.")
        return
    ex = criar_exchange(testnet=not mainnet)
    try:
        await ex.load_markets()
        executor = ExecutorHL(ex, dry_run=not executar)
        r = await executor.abrir("SOL/USDC:USDC", "long", notional=15.0, sl_pct=0.03, tp_pct=0.03, leverage=3)
        print("abrir ->", r)
        if r.get("ok") and not r.get("dry_run"):
            await asyncio.sleep(10)
            print("fechar ->", await executor.fechar("SOL/USDC:USDC"))
    finally:
        await ex.close()


if __name__ == "__main__":
    # python executor_hl.py selftest            (dry-run na testnet: só regista)
    # python executor_hl.py selftest --exec     (envia mesmo as ordens na TESTNET, tamanho mínimo)
    # python executor_hl.py selftest --exec --mainnet   (dinheiro real; exige CONFIRMO_DINHEIRO_REAL=sim)
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        asyncio.run(_selftest("--exec" in sys.argv, "--mainnet" in sys.argv))
    else:
        print(__doc__)
