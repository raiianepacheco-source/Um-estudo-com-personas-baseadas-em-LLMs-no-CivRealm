"""PT-03 — executa o MESMO AgentePT (modo teste) com observacao pelo Freeciv-web.

Requer o arquivo original agente_pt.py na mesma pasta.
Nao instala nada e nao utiliza LLM/persona para escolher as acoes.
"""
import os

# Deve estar configurado antes de qualquer importacao do CivRealm.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import argparse
import time
from datetime import datetime

import gymnasium as gym
import civrealm  # registra o ambiente FreecivLLM-v0
from civrealm.configs import fc_args
from agente_pt import AgentePT, registrar, LOGS, perfil


def executar_visual(passos: int, pausa: float):
    if passos < 1 or pausa < 0:
        raise ValueError("Informe --passos >= 1 e --pausa >= 0")

    # Configuracoes de observacao antes de gym.make():
    # ClientState consulta wait_for_observer durante sua inicializacao.
    fc_args["wait_for_observer"] = True
    fc_args["server_timeout"] = 240
    fc_args["begin_turn_timeout"] = 240
    fc_args["minp"] = 1

    LOGS.mkdir(parents=True, exist_ok=True)
    data = datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo = LOGS / f"PT03_teste_visual_{data}.jsonl"

    registrar(arquivo, {
        "evento": "inicio_visual",
        "agente": "AgentePT (codigo original)",
        "modo": "teste",
        "persona": perfil,
        "persona_influencia_decisao": False,
        "ambiente": "civrealm/FreecivLLM-v0",
        "porta_servidor": 6001,
        "jogador": "ptagente",
        "wait_for_observer": True,
        "limite_passos": passos,
        "pausa_entre_passos_segundos": pausa,
    })

    agente = AgentePT("teste")
    env = gym.make("civrealm/FreecivLLM-v0", username="ptagente")
    try:
        print("PARTIDA VISUAL: aguardando observador no Freeciv-web (porta 6001).", flush=True)
        print("No navegador, entre como observadorpt e digite /observe ptagente", flush=True)
        print("NAO clique em Start Game. A partida inicia apos o observador entrar.", flush=True)
        obs, info = env.reset(client_port=6001)

        for passo in range(passos):
            acao, detalhe = agente.decidir(info)
            registrar(arquivo, {"evento": "decisao", "passo": passo, **detalhe})
            obs, recompensa, terminou, truncou, info = env.step(acao)
            registrar(arquivo, {
                "evento": "resultado", "passo": passo,
                "turno": info.get("turn"), "recompensa": recompensa,
                "terminou": terminou, "truncou": truncou,
            })
            print(
                f"Passo {passo} | Turno {info.get('turn')} | "
                f"Acao: {acao} | Recompensa: {recompensa}",
                flush=True,
            )
            if terminou or truncou:
                break
            time.sleep(pausa)

        print(f"\nRegistro: {arquivo}", flush=True)
        input("O mapa fica aberto para observacao. Pressione ENTER para encerrar a partida...")
    except KeyboardInterrupt:
        registrar(arquivo, {"evento": "interrupcao_manual"})
        print("Interrupcao manual registrada.")
    except Exception as exc:
        registrar(arquivo, {"evento": "erro", "mensagem": repr(exc)})
        raise
    finally:
        try:
            env.close()
        except Exception as exc:
            # Ja foi observada falha WebSocket ao encerrar, sem afetar passos anteriores.
            registrar(arquivo, {"evento": "aviso_fechamento", "mensagem": repr(exc)})
            print("Aviso ao fechar a conexao:", repr(exc))
        print("Log salvo em:", arquivo, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste visual do AgentePT, sem LLM")
    parser.add_argument("--passos", type=int, default=30)
    parser.add_argument("--pausa", type=float, default=2.0)
    args = parser.parse_args()
    executar_visual(args.passos, args.pausa)
