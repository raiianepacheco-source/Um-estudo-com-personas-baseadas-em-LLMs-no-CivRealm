# -*- coding: utf-8 -*-
"""PT-04.2 | Execução histórica experimental do CivRealm com Qwen/Ollama.
Preserva o agente antigo: roda em arquivo separado.
Requer: Python venv com civrealm 0.1.2, Freeciv-web no Docker, Ollama qwen2.5:1.5b.
"""
import os
# CivRealm consulta localhost durante a importação.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import argparse
import csv
import hashlib
import json
import random
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.error import URLError

BASE = Path(__file__).resolve().parent.parent
MODELO = "qwen2.5:1.5b"
URL = "http://127.0.0.1:11434/api/generate"


def agora():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def guardar(destino, evento):
    registro = {"horario": agora(), **evento}
    with Path(destino).open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, default=str) + "\n")


def verificar_servicos():
    sem_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for endereco, nome in [
        ("http://127.0.0.1:8080/pubstatus", "Freeciv-web"),
        ("http://127.0.0.1:11434/api/tags", "Ollama")
    ]:
        try:
            with sem_proxy.open(endereco, timeout=20) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"{nome} respondeu {resp.status}")
                if nome == "Ollama":
                    modelos = [x.get("name") for x in json.load(resp).get("models", [])]
                    if MODELO not in modelos:
                        raise RuntimeError(f"Modelo {MODELO} não listado: {modelos}")
        except Exception as exc:
            raise RuntimeError(
                f"{nome} indisponível. Verifique Docker/Ollama: {exc}"
            ) from exc
        print(f"[OK] {nome}", flush=True)


def gerar_prompt(persona, obs_ator, escolhas, historico, n_cidades):
    # Somente estas DUAS categorias são entradas da persona no prompt.
    contexto = {
        "perfil_psicologico": persona["perfil_psicologico"],
        "preferencias_governanca": persona["preferencias_governanca"],
        "numero_cidades_observadas": n_cidades,
        "observacao_local_do_ator": obs_ator,
        "acoes_validas_exatas": escolhas,
        "ultimas_decisoes": historico[-4:]
    }
    regras = (
        "Você controla uma civilização no jogo Freeciv. Sua personalidade é definida "
        "EXCLUSIVAMENTE por perfil_psicologico e preferencias_governanca; não existe "
        "perfil estratégico pré-definido. Tome decisões coerentes com as entradas e "
        "com as observações, sem inventar informações do mapa. "
        "As cidades permitem desenvolver a civilização; considere as oportunidades "
        "de fundação de cidade, infraestrutura e exploração conforme o estado do jogo. "
        "Dê atenção a consequências de longo prazo, sem deixar que uma ação se repita "
        "automaticamente sem justificativa. "
        "Escolha EXATAMENTE uma string da lista acoes_validas_exatas, "
        "respeitando maiúsculas e espaços. Responda SOMENTE com JSON válido: "
        '{"acao":"uma ação exata","justificativa":"uma frase curta"}.'
    )
    return regras + "\nCONTEXTO:\n" + json.dumps(
        contexto, ensure_ascii=False, default=str, separators=(",", ":")
    )


def chamar_ollama(prompt, seed):
    dados = {
        "model": MODELO,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "seed": seed,
            "num_predict": 220
        }
    }
    requisicao = urllib.request.Request(
        URL, data=json.dumps(dados, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST"
    )
    sem_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with sem_proxy.open(requisicao, timeout=240) as resposta:
        bruto = json.load(resposta)
    texto = bruto.get("response", "")
    try:
        interpretado = json.loads(texto)
    except json.JSONDecodeError:
        interpretado = {}
    return texto, interpretado, {
        "total_duration": bruto.get("total_duration"),
        "eval_count": bruto.get("eval_count"),
        "prompt_eval_count": bruto.get("prompt_eval_count")
    }


def selecionar_ator(info, processados, turno_atual):
    llm_info = (info or {}).get("llm_info") or {}
    # Decisões de cidade primeiro quando existirem, regra comum para TODAS as personas.
    for tipo in ("city", "unit"):
        atores = llm_info.get(tipo) or {}
        for identificador in sorted(atores, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))):
            chave = (turno_atual, tipo, str(identificador))
            if chave in processados:
                continue
            dados = atores[identificador] or {}
            acoes = list(dados.get("available_actions") or [])
            if not acoes:
                continue
            processados.add(chave)
            return tipo, identificador, dados, acoes
    return None


def analisar_local(saida, eventos):
    """Gera CSV + figuras a partir de dados efetivamente registrados, sem inferir ciência."""
    saida.mkdir(parents=True, exist_ok=True)
    colunas = ["passo", "turno", "tipo_ator", "id_ator", "acao", "validacao",
               "duracao_decisao_s", "n_cidades", "n_unidades", "recompensa"]
    with (saida/"decisoes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(eventos)

    resumo = {
        "n_passos": len(eventos),
        "n_com_acoes": sum(1 for x in eventos if x.get("acao") is not None),
        "acoes_validas_llm": sum(1 for x in eventos if x.get("validacao") == "valida"),
        "acoes_de_reserva": sum(1 for x in eventos if x.get("validacao") == "fallback"),
        "turno_maximo": max((x.get("turno") or 0 for x in eventos), default=0),
        "n_cidades_max": max((x.get("n_cidades") or 0 for x in eventos), default=0),
        "soma_recompensas": sum(float(x.get("recompensa") or 0) for x in eventos)
    }
    (saida/"resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not eventos:
        return resumo

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [x["passo"] for x in eventos]
        ts = [x.get("turno") or 0 for x in eventos]
        cs = [x.get("n_cidades") or 0 for x in eventos]
        dur_x = [x["passo"] for x in eventos if x.get("duracao_decisao_s") is not None]
        dur_y = [x["duracao_decisao_s"] for x in eventos if x.get("duracao_decisao_s") is not None]

        plt.figure(figsize=(9, 4))
        plt.step(xs, ts, where="post")
        plt.xlabel("Passo")
        plt.ylabel("Turno do jogo")
        plt.title("Evolução dos turnos")
        plt.tight_layout()
        plt.savefig(saida/"grafico_turnos.png", dpi=140)
        plt.close()

        plt.figure(figsize=(9, 4))
        plt.step(xs, cs, where="post")
        plt.xlabel("Passo")
        plt.ylabel("Cidades acessíveis no llm_info")
        plt.title("Cidades observadas (indicador parcial)")
        plt.tight_layout()
        plt.savefig(saida/"grafico_cidades.png", dpi=140)
        plt.close()

        if dur_x:
            plt.figure(figsize=(9, 4))
            plt.plot(dur_x, dur_y, marker=".", linewidth=1)
            plt.xlabel("Passo")
            plt.ylabel("Segundos")
            plt.title("Tempo de decisão da LLM")
            plt.tight_layout()
            plt.savefig(saida/"grafico_tempo_llm.png", dpi=140)
            plt.close()

        from collections import Counter
        contas = Counter(
            "sem ação" if not x.get("acao") else
            ("movimento" if str(x["acao"]).startswith("move ") else str(x["acao"]))
            for x in eventos
        )
        plt.figure(figsize=(10, 4))
        plt.bar(list(contas), list(contas.values()))
        plt.xticks(rotation=35, ha="right")
        plt.ylabel("Número de decisões")
        plt.title("Frequência de ações selecionadas")
        plt.tight_layout()
        plt.savefig(saida/"grafico_acoes.png", dpi=140)
        plt.close()
    except ImportError:
        print("Matplotlib não disponível; CSV e JSON foram gerados.", flush=True)
    return resumo


def executar(args):
    if args.passos < 1 or args.turnos < 1 or args.pausa < 0:
        raise ValueError("--passos e --turnos >= 1; --pausa >= 0")
    verificar_servicos()
    import gymnasium as gym
    import civrealm  # registra ambiente
    from civrealm.configs import fc_args
    from civrealm.freeciv.utils.port_utils import Ports

    fc_args["wait_for_observer"] = True
    fc_args["server_timeout"] = 600
    fc_args["begin_turn_timeout"] = 600
    fc_args["minp"] = 1

    persona_path = Path(args.persona).resolve()
    persona = json.loads(persona_path.read_text(encoding="utf-8"))
    obrigatorias = ("perfil_psicologico", "preferencias_governanca")
    if not all(isinstance(persona.get(k), dict) and persona[k] for k in obrigatorias):
        raise ValueError("A persona precisa de perfil_psicologico e preferencias_governanca.")

    # Resolve porta ANTES de bloquear em reset() aguardando observador.
    portas_livres = Ports.empties
    if not portas_livres:
        raise RuntimeError(
            "Nenhuma porta multiplayer disponível no Freeciv-web. "
            "Verifique se o contêiner e seus servidores estão prontos."
        )
    porta_pedida = None if str(args.porta).lower() == "auto" else int(args.porta)
    if porta_pedida is not None and porta_pedida not in portas_livres:
        raise RuntimeError(
            f"Porta {porta_pedida} não está disponível. "
            f"Portas livres detectadas: {portas_livres}"
        )
    porta_real = Ports.get(porta_pedida)
    pasta = BASE / "logs" / ("PT04_2_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    pasta.mkdir(parents=True, exist_ok=True)
    log = pasta / "eventos.jsonl"

    hash_persona = hashlib.sha256(persona_path.read_bytes()).hexdigest()
    guardar(log, {
        "evento": "inicio", "fase": "PT-04.2",
        "modelo": MODELO,
        "persona_id": persona.get("id"),
        "persona_nome": persona.get("nome"),
        "persona_arquivo": str(persona_path),
        "sha256_persona": hash_persona,
        "perfil_psicologico": persona["perfil_psicologico"],
        "preferencias_governanca": persona["preferencias_governanca"],
        "seed_solicitada": args.seed,
        "porta_real_reservada": porta_real,
        "limite_passos": args.passos,
        "limite_turnos": args.turnos,
        "politica_acao_invalida": args.acao_invalida,
        "versao_script": "1.0"
    })

    print("\n=== PT-04.2 | EXPERIMENTO HISTORICO COM LLM ===", flush=True)
    print(f"PERSONA: {persona.get('nome','sem nome')} | QWEN: {MODELO}", flush=True)
    print(f"PORTA REAL DA PARTIDA: {porta_real}", flush=True)
    print(f"Abra: http://localhost:8080/game/list?v=multiplayer", flush=True)
    print(f"Selecione a partida PREGAME da porta {porta_real}.", flush=True)
    print("Entre como observadorpt e envie no chat: /observe ptagente", flush=True)
    print("Não clique em Start Game. Aguarde a conexão do Python.", flush=True)
    print(f"Log sendo gravado em: {log}", flush=True)
    env = None
    registros = []
    processados = set()
    turno_anterior = None
    historico = []
    motivo = "limite_passos"
    try:
        env = gym.make("civrealm/FreecivLLM-v0", username="ptagente")
        observacao, info = env.reset(client_port=porta_real, seed=args.seed)
        porta_ativa = env.unwrapped.get_port()
        guardar(log, {
            "evento": "reset_concluido", "porta_reportada_ambiente": porta_ativa,
            "turno": info.get("turn")
        })
        print(f"[OK] Observador sincronizado. Porta do ambiente: {porta_ativa}", flush=True)
        for passo in range(args.passos):
            turno = int((info or {}).get("turn") or 0)
            if turno > args.turnos:
                motivo = "limite_turnos"
                break
            if turno != turno_anterior:
                processados.clear()
                turno_anterior = turno
                cidade_infos = ((info or {}).get("llm_info") or {}).get("city") or {}
                snapshot = {
                    "evento": "snapshot_turno",
                    "turno": turno,
                    "n_cidades_acessiveis": len(cidade_infos),
                    "n_unidades_acessiveis": len(((info or {}).get("llm_info") or {}).get("unit") or {}),
                    "dados_cidades": cidade_infos
                }
                guardar(log, snapshot)

            ator = selecionar_ator(info, processados, turno)
            acao = None
            detalhe = {
                "passo": passo, "turno": turno,
                "tipo_ator": None, "id_ator": None,
                "acao": None, "validacao": "nao_aplicavel",
                "duracao_decisao_s": None, "justificativa": None
            }
            if ator:
                tipo, ident, dados, acoes = ator
                prompt = gerar_prompt(
                    persona, dados.get("observations"), acoes, historico,
                    len(((info or {}).get("llm_info") or {}).get("city") or {})
                )
                t0 = time.perf_counter()
                texto, resposta, estatisticas = chamar_ollama(prompt, args.seed)
                dur = round(time.perf_counter() - t0, 3)
                escolha = resposta.get("acao") if isinstance(resposta, dict) else None
                justificativa = resposta.get("justificativa", "") if isinstance(resposta, dict) else ""
                validacao = "valida" if isinstance(escolha, str) and escolha in acoes else "invalida"
                if validacao == "invalida":
                    print(f"[ATENÇÃO] Ação inválida da LLM: {escolha!r}", flush=True)
                    if args.acao_invalida == "parar":
                        guardar(log, {
                            "evento": "decisao_invalida",
                            "passo": passo, "turno": turno,
                            "acao_modelo": escolha, "acoes_validas": acoes,
                            "resposta_bruta": texto, "prompt": prompt
                        })
                        motivo = "acao_invalida"
                        break
                    # Continuação opcional: escolha determinística, bem marcada.
                    escolha = "keep activity" if "keep activity" in acoes else sorted(acoes)[0]
                    validacao = "fallback"
                acao = (tipo, int(ident), escolha)
                detalhe.update({
                    "tipo_ator": tipo, "id_ator": int(ident), "acao": escolha,
                    "acao_modelo": resposta.get("acao") if isinstance(resposta, dict) else None,
                    "validacao": validacao, "justificativa": justificativa,
                    "duracao_decisao_s": dur
                })
                guardar(log, {
                    "evento": "decisao", **detalhe,
                    "observacao_ator": dados.get("observations"),
                    "acoes_validas": acoes,
                    "prompt_integral": prompt,
                    "resposta_bruta_llm": texto,
                    "metricas_ollama": estatisticas
                })
            else:
                guardar(log, {"evento": "decisao", **detalhe})

            observacao, recompensa, terminou, truncou, novo_info = env.step(acao)
            detalhe["recompensa"] = float(recompensa) if isinstance(recompensa,(int,float)) else str(recompensa)
            detalhe["n_cidades"] = len(((novo_info or {}).get("llm_info") or {}).get("city") or {})
            detalhe["n_unidades"] = len(((novo_info or {}).get("llm_info") or {}).get("unit") or {})
            guardar(log, {
                "evento": "resultado", "passo": passo,
                "turno_antes": turno, "turno_depois": (novo_info or {}).get("turn"),
                "acao_enviada": acao,
                "recompensa": recompensa,
                "n_cidades_acessiveis": detalhe["n_cidades"],
                "n_unidades_acessiveis": detalhe["n_unidades"],
                "terminou": terminou, "truncou": truncou
            })
            registros.append(detalhe)
            if acao:
                historico.append({
                    "turno": turno, "acao": detalhe["acao"],
                    "justificativa_resumida": str(detalhe["justificativa"])[:160],
                    "validacao": detalhe["validacao"]
                })
            print(
                f"Passo {passo+1}/{args.passos} | turno {turno}→"
                f"{(novo_info or {}).get('turn')} | {acao} | "
                f"{detalhe['validacao']} | cidades {detalhe['n_cidades']} | "
                f"tempo {detalhe['duracao_decisao_s']}",
                flush=True
            )
            info = novo_info
            if terminou or truncou:
                motivo = "terminou_ambiente" if terminou else "truncou_ambiente"
                break
            if args.pausa > 0:
                time.sleep(args.pausa)
        else:
            motivo = "limite_passos"
        guardar(log, {"evento": "encerramento", "motivo": motivo, "passos": len(registros)})
        resumo = analisar_local(pasta, registros)
        print(f"\n[CONCLUÍDO] Motivo: {motivo} | passos: {len(registros)}", flush=True)
        print(f"Logs, CSV e gráficos em: {pasta}", flush=True)
        print("Resumo:", resumo, flush=True)
        if not args.fechar_ao_final:
            input("Registre capturas no navegador. ENTER para fechar a sessão... ")
    except KeyboardInterrupt:
        guardar(log, {"evento": "interrupcao_manual", "passos": len(registros)})
        analisar_local(pasta, registros)
        print(f"\nInterrupção registrada em {pasta}", flush=True)
    except Exception as erro:
        guardar(log, {"evento": "erro", "mensagem": repr(erro), "passos": len(registros)})
        analisar_local(pasta, registros)
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as erro:
                guardar(log, {"evento": "aviso_fechamento", "mensagem": repr(erro)})
        print(f"Arquivos em: {pasta}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--persona", default=str(BASE/"personas"/"dom_pedro_ii.json"))
    p.add_argument("--passos", type=int, default=120)
    p.add_argument("--turnos", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--porta", default="auto",
                   help="'auto' recomendado, ou número da porta livre")
    p.add_argument("--pausa", type=float, default=0)
    p.add_argument("--acao-invalida", choices=("parar","marcar"), default="parar")
    p.add_argument("--fechar-ao-final", action="store_true")
    executar(p.parse_args())
