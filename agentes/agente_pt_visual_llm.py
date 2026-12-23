"""PT-04.1 | Execucao visual do agente LLM JA VALIDADO no CivRealm 0.1.2.

Reutiliza AgentePT (modo 'llm') do arquivo agente_pt.py na mesma pasta.
Nao altera nenhum arquivo de instalacao do CivRealm e nao usa personas historicas.
"""
import os
# CivRealm consulta o servidor local durante a importacao: definir ANTES.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import argparse
import json
import time
import urllib.request
from datetime import datetime


def checar_servicos():
    sem_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with sem_proxy.open("http://127.0.0.1:8080/pubstatus", timeout=15) as r:
            if r.status != 200:
                raise RuntimeError(f"Freeciv-web retornou HTTP {r.status}")
        print("[OK] Freeciv-web /pubstatus: 200", flush=True)
    except Exception as e:
        raise RuntimeError(
            "Freeciv-web indisponivel. Abra Docker Desktop e inicie freeciv-web. "
            f"Detalhe: {e}"
        ) from e
    try:
        with sem_proxy.open("http://127.0.0.1:11434/api/tags", timeout=15) as r:
            if r.status != 200:
                raise RuntimeError(f"Ollama retornou HTTP {r.status}")
            modelos = json.load(r).get("models", [])
        nomes = [m.get("name", "") for m in modelos]
        if "qwen2.5:1.5b" not in nomes:
            raise RuntimeError("Modelo qwen2.5:1.5b nao esta listado em Ollama: " + repr(nomes))
        print("[OK] Ollama ativo; modelo qwen2.5:1.5b encontrado", flush=True)
    except Exception as e:
        raise RuntimeError("Ollama/modelo indisponivel. Verifique 'ollama list'. " + str(e)) from e


def executar(passos, pausa, porta, manter_aberto):
    if passos < 1 or pausa < 0 or porta < 1:
        raise ValueError("Use --passos >= 1, --pausa >= 0 e uma porta positiva")

    # Conferir servicos ANTES de importar CivRealm (que acessa /pubstatus no import).
    checar_servicos()
    import gymnasium as gym
    import civrealm  # registra civrealm/FreecivLLM-v0
    from civrealm.configs import fc_args
    from agente_pt import AgentePT, registrar, LOGS, perfil

    fc_args["wait_for_observer"] = True
    fc_args["server_timeout"] = 600
    fc_args["begin_turn_timeout"] = 600
    fc_args["minp"] = 1

    LOGS.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo = LOGS / f"PT04_1_visual_llm_{timestamp}.jsonl"
    registrar(arquivo, {
        "evento": "inicio_visual_llm", "fase": "PT-04.1",
        "modo": "llm", "agente": "AgentePT v0.2, reutilizado",
        "modelo": "qwen2.5:1.5b", "persona": perfil,
        "persona_historica": False, "ambiente": "civrealm/FreecivLLM-v0",
        "porta_reservada": porta, "username": "ptagente",
        "wait_for_observer": True, "passos_solicitados": passos,
        "pausa_segundos": pausa,
    })

    env = None
    try:
        print("\n=== PT-04.1: AGENTE LLM + INTERFACE GRAFICA ===", flush=True)
        print(f"Aguardando observador na partida da porta {porta}...", flush=True)
        print("Abra http://localhost:8080/game/list?v=multiplayer", flush=True)
        print("Localize a partida Pregame NA MESMA PORTA exibida acima.", flush=True)
        print("Entre como 'observadorpt' e digite no chat: /observe ptagente", flush=True)
        print("NAO clique em 'Start Game'.", flush=True)

        env = gym.make("civrealm/FreecivLLM-v0", username="ptagente")
        obs, info = env.reset(client_port=porta)
        registrar(arquivo, {"evento": "observador_conectado_reset_concluido", "turno": info.get("turn")})
        print("[OK] Partida iniciada e observador sincronizado.", flush=True)

        agente = AgentePT("llm")
        motivo = "limite_de_passos"
        executados = 0
        for passo in range(passos):
            print(f"Consultando Qwen para decisao {passo + 1}/{passos}...", flush=True)
            inicio_consulta = time.perf_counter()
            acao, detalhe = agente.decidir(info)
            duracao = round(time.perf_counter() - inicio_consulta, 3)
            registrar(arquivo, {
                "evento": "decisao", "passo": passo,
                "duracao_decisao_segundos": duracao, **detalhe,
            })
            print(f"Decisao {passo}: {acao} | validacao: {detalhe.get('validacao', 'nao_aplicavel')} | {duracao}s", flush=True)
            obs, recompensa, terminou, truncou, info = env.step(acao)
            registrar(arquivo, {
                "evento": "resultado", "passo": passo,
                "turno": info.get("turn"), "recompensa": recompensa,
                "terminou": terminou, "truncou": truncou,
            })
            print(f"  Resultado: turno={info.get('turn')}, recompensa={recompensa}, terminou={terminou}", flush=True)
            executados += 1
            if terminou or truncou:
                motivo = "encerramento_ambiente" if terminou else "truncamento_ambiente"
                print("Ambiente sinalizou encerramento.", flush=True)
                break
            if pausa:
                time.sleep(pausa)
        registrar(arquivo, {"evento": "fim_da_execucao", "motivo": motivo, "passos_executados": executados, "passos_maximos": passos})
        print(f"\nRegistro gravado: {arquivo}", flush=True)
        if manter_aberto:
            input("Pode registrar prints no navegador. Pressione ENTER para encerrar... ")
    except KeyboardInterrupt:
        registrar(arquivo, {"evento": "interrupcao_manual"})
        print("Interrupcao registrada.", flush=True)
    except Exception as exc:
        registrar(arquivo, {"evento": "erro", "mensagem": repr(exc)})
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                registrar(arquivo, {"evento": "aviso_fechamento", "mensagem": repr(exc)})
                print("Aviso no fechamento:", repr(exc), flush=True)
        print("Log local:", arquivo, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PT-04.1: LLM com observacao grafica")
    parser.add_argument("--passos", type=int, default=10)
    parser.add_argument("--pausa", type=float, default=1)
    parser.add_argument("--porta", type=int, default=6001)
    parser.add_argument("--fechar-ao-final", action="store_true")
    a = parser.parse_args()
    executar(a.passos, a.pausa, a.porta, not a.fechar_ao_final)
