"""
copytrade_live.py — liga o gravador (eventos das baleias na MAINNET, só leitura) ao executor (ordens na TESTNET).

ATENÇÃO: as baleias operam na mainnet e tu na testnet: preços, liquidez e moedas disponíveis são diferentes.
Isto testa a CANALIZAÇÃO (evento -> ordem -> SL/TP -> reduzir/fechar) e o atraso, NÃO o desempenho do copy trade.

  python copytrade_live.py simular            # eventos FALSOS (abrir/reduzir/fechar), em dry-run: só regista
  python copytrade_live.py simular --exec     # idem, mas envia as ordens para a TESTNET (tamanho mínimo)
  python copytrade_live.py                    # escuta as baleias reais (dry-run); acrescenta --exec para ordens na testnet

Precisas das variáveis HL_WALLET_ADDRESS e HL_PRIVATE_KEY (carteira de TESTNET, de preferência uma API wallet) e de saldo
na testnet. Para parar: cria um ficheiro chamado STOP na pasta (o executor deixa de abrir posições).
"""
import asyncio
import logging
import sys
import time

import claude.copytrade_recorder as rec
import claude.executor_hl as eh

NOTIONAL, SL_PCT, TP_PCT, LEVERAGE = 15.0, 0.03, 0.03, 3
MOEDAS = {"BTC", "ETH", "SOL"}                      # só copia estas moedas
LIMITES = eh.Limites(max_notional_trade=20, max_exposicao_total=60, max_posicoes=2, max_alavancagem=5)

class CopyTradeLive:

    def montar(self, ex, executar):
        executor = eh.ExecutorHL(ex, dry_run=not executar, limites=LIMITES)
        seguidor = eh.SeguidorDeEventos(executor, notional=NOTIONAL, sl_pct=SL_PCT, tp_pct=TP_PCT, leverage=LEVERAGE,
                                        moedas=MOEDAS)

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
            logging.info(f"▶ evento simulado {i}/3: {tipo}")
            await callback({**base, "tipo": tipo, "size_prev": antes, "size": depois, "ts": int(time.time() * 1000)})
            if i < 3:
                logging.info(f"⏳ a aguardar {pausa_s} s antes do próximo evento…")
            await asyncio.sleep(pausa_s)
        logging.info("✔ simulação concluída: confirma na interface da testnet que não sobra posição nem ordens")

    async def run(self):
        ex = eh.criar_exchange(testnet=True)  # SÓ testnet: este ficheiro não tem opção de mainnet
        try:
            await ex.load_markets()

            copy_trade_live = CopyTradeLive()
            executor, seguidor, callback = copy_trade_live.montar(ex, False)
            logging.info(
                f"{'ENVIA ORDENS para a TESTNET baleias reais'}")
            recorder = rec.CopyTradeRecorder(callback=callback)
            async def estado():
                return executor.resumo()
            recorder.extra_status = estado
            await recorder.run()
        finally:
            await ex.close()



logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)



async def main(executar, sim):
    ex = eh.criar_exchange(testnet=True)             # SÓ testnet: este ficheiro não tem opção de mainnet
    try:
        await ex.load_markets()
        copy_trade_live = CopyTradeLive()
        executor, seguidor, callback = copy_trade_live.montar(ex, executar)
        logging.info(f"{'ENVIA ORDENS para a TESTNET' if executar else 'DRY-RUN (só regista)'} | {'eventos simulados' if sim else 'baleias reais'}")
        if sim:
            await copy_trade_live.simular(callback)
        else:
            recorder = rec.CopyTradeRecorder(callback=callback)
            async def estado():
                return executor.resumo()
            recorder.extra_status = estado
            await recorder.run()
    finally:
        await ex.close()


if __name__ == "__main__":
    asyncio.run(main("--exec" in sys.argv, "simular" in sys.argv))
