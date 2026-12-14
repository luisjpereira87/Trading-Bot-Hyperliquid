"""
copytrade_live.py — liga o gravador (eventos das baleias na MAINNET, só leitura) ao executor (ordens na TESTNET).

ATENÇÃO: as baleias operam na mainnet e tu na testnet: preços, liquidez e moedas disponíveis são diferentes.
Isto testa a CANALIZAÇÃO (evento -> ordem -> SL/TP -> reduzir/fechar) e o atraso, NÃO o desempenho do copy trade.

Uso a partir do teu main:
    from claude.copytrade_live import CopyTradeLive
    await CopyTradeLive(executar=False).run()               # baleias reais, dry-run (só regista)
    await CopyTradeLive(executar=True).run()                # baleias reais, ordens na TESTNET
    await CopyTradeLive(executar=True).run(simulado=True)   # eventos falsos (abrir/reduzir/fechar) para testar já

Uso na linha de comandos:   python copytrade_live.py [simular] [--exec]
Variáveis HL_WALLET_ADDRESS e HL_PRIVATE_KEY: carteira de TESTNET (API wallet), NÃO a chave da mainnet.
Para parar de abrir posições: cria um ficheiro chamado STOP na pasta.
A configuração do logging é do teu main (este módulo não chama logging.basicConfig ao ser importado).
"""
import asyncio
import logging
import sys
import time

try:                                         # projeto com pasta "claude/" ou ficheiros lado a lado
    from claude import copytrade_recorder as rec
    from claude import executor_hl as eh
except ImportError:
    import copytrade_recorder as rec
    import executor_hl as eh

log = logging.getLogger("copytrade")
NOTIONAL, SL_PCT, TP_PCT, LEVERAGE = 15.0, 0.03, 0.03, 3
MOEDAS = {"BTC", "ETH", "SOL"}                      # só copia estas moedas
LIMITES = eh.Limites(max_notional_trade=20, max_exposicao_total=60, max_posicoes=2, max_alavancagem=5)


class CopyTradeLive:
    def __init__(self, executar=False, exchange_factory=None, notional=NOTIONAL, sl_pct=SL_PCT, tp_pct=TP_PCT,
                 leverage=LEVERAGE, moedas=MOEDAS, limites=LIMITES):
        self.executar = executar
        self.exchange_factory = exchange_factory or (lambda: eh.criar_exchange(testnet=True))   # SÓ testnet
        self.params = dict(notional=notional, sl_pct=sl_pct, tp_pct=tp_pct, leverage=leverage, moedas=moedas)
        self.limites = limites

    def montar(self, ex):
        if isinstance(ex, str) or not hasattr(ex, "markets"):
            raise TypeError(f"montar(ex): 'ex' tem de ser a exchange do ccxt (recebi {type(ex).__name__}: {str(ex)[:40]!r}).")
        executor = eh.ExecutorHL(ex, dry_run=not self.executar, limites=self.limites)
        seguidor = eh.SeguidorDeEventos(executor, **self.params)

        async def callback(ev):
            if ev["symbol"] not in (getattr(ex, "markets", None) or {}):
                executor._log("ignorado_sem_mercado_na_testnet", symbol=ev["symbol"])
                return
            executor._log("evento_recebido", evento=ev["tipo"], symbol=ev["symbol"], wallet=ev["wallet"][:8],
                          atraso_ms=int(time.time() * 1000) - ev["ts"])
            await seguidor.on_event(ev)

        return executor, seguidor, callback

    async def simular(self, callback, pausa_s=10):
        base = {"symbol": "SOL/USDC:USDC", "coin": "SOL", "wallet": "0xSIMULADA00", "side": "long"}
        for i, (tipo, antes, depois) in enumerate((("abrir", 0, 10), ("reduzir", 10, 5), ("fechar", 5, 0)), 1):
            log.info(f"▶ evento simulado {i}/3: {tipo}")
            await callback({**base, "tipo": tipo, "size_prev": antes, "size": depois, "ts": int(time.time() * 1000)})
            if i < 3:
                log.info(f"⏳ a aguardar {pausa_s} s antes do próximo evento…")
            await asyncio.sleep(pausa_s)
        log.info("✔ simulação concluída: confirma na interface da testnet que não sobra posição nem ordens")

    async def run(self, simulado=False, pausa_s=10):
        ex = self.exchange_factory()
        try:
            await ex.load_markets()
            executor, seguidor, callback = self.montar(ex)
            log.info(f"{'ENVIA ORDENS para a TESTNET' if self.executar else 'DRY-RUN (só regista)'} | "
                     f"{'eventos simulados' if simulado else 'baleias reais'}")
            if simulado:
                await self.simular(callback, pausa_s)
                return
            recorder = rec.CopyTradeRecorder(callback=callback)

            async def estado():
                return executor.resumo()
            recorder.extra_status = estado
            await recorder.run()
        finally:
            await ex.close()


async def main(executar, sim):
    await CopyTradeLive(executar=executar).run(simulado=sim)


def montar(ex, executar):                      # compatibilidade com o uso anterior (função de módulo)
    return CopyTradeLive(executar=executar).montar(ex)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    asyncio.run(main("--exec" in sys.argv, "simular" in sys.argv))