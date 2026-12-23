
import argparse
import json
import os
import random
import urllib.request
from pathlib import Path
from datetime import datetime

import gymnasium as gym
import civrealm

# Evita proxy nos servicos locais
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

BASE = Path(__file__).resolve().parent.parent
PERSONA = BASE / "personas" / "persona_piloto.json"
LOGS = BASE / "logs"

with PERSONA.open(encoding="utf-8") as f:
    perfil = json.load(f)

def registrar(arquivo, dados):
    dados["horario"] = datetime.now().isoformat()
    with arquivo.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dados, ensure_ascii=False, default=str) + "\n")

def consultar_llm(ator, acoes):
    """Consulta um modelo local via Ollama."""
    contexto = {
        "perfil_psicologico": perfil["perfil_psicologico"],
        "preferencias_governanca": perfil["preferencias_governanca"],
        "observacao": ator.get("observations", {}),
        "acoes_validas": acoes
    }

    prompt = (
        "Voce governa uma civilizacao simulada. "
        "Considere apenas o perfil psicologico, as preferencias "
        "de governanca e a observacao apresentada. "
        "Nao assuma uma estrategia previamente definida. "
        "Escolha exatamente uma das acoes validas. "
        "Responda somente JSON com as chaves 'acao' e "
        "'justificativa'. A justificativa deve ser breve.\n"
        + json.dumps(contexto, ensure_ascii=False, default=str)
    )

    pedido = {
        "model": "qwen2.5:1.5b",
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0}
    }

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(pedido).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({})
    )
    with opener.open(req, timeout=180) as resposta:
        resultado = json.load(resposta)

    decisao = json.loads(resultado["response"])
    return decisao

class AgentePT:
    def __init__(self, modo):
        self.modo = modo
        self.turno = None
        self.acionados = set()
        self.rng = random.Random(2026)

    def decidir(self, info):
        turno = info.get("turn")

        if turno != self.turno:
            self.turno = turno
            self.acionados.clear()

        llm_info = info.get("llm_info", {})

        for tipo in ("unit", "city"):
            atores = llm_info.get(tipo, {})

            for identificador, dados in atores.items():
                chave = (tipo, str(identificador))

                if chave in self.acionados:
                    continue

                acoes = list(dados.get("available_actions") or [])
                if not acoes:
                    continue

                self.acionados.add(chave)

                justificativa = "Escolha de teste sem LLM"
                validacao = "valida"

                if self.modo == "llm":
                    resposta = consultar_llm(dados, acoes)
                    escolha = resposta.get("acao")
                    justificativa = resposta.get("justificativa", "")

                    if escolha not in acoes:
                        escolha = self.rng.choice(acoes)
                        validacao = "fallback_acao_invalida"
                else:
                    escolha = self.rng.choice(acoes)

                acao = (tipo, int(identificador), escolha)
                detalhe = {
                    "turno": turno,
                    "tipo_ator": tipo,
                    "ator_id": int(identificador),
                    "observacao": dados.get("observations"),
                    "acoes_disponiveis": acoes,
                    "acao_escolhida": escolha,
                    "justificativa": justificativa,
                    "validacao": validacao
                }
                return acao, detalhe

        return None, {
            "turno": turno,
            "acao_escolhida": None,
            "justificativa": "Sem ator elegivel neste passo"
        }

def executar(modo, limite):
    LOGS.mkdir(exist_ok=True)
    data = datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo = LOGS / f"PT03_{modo}_{data}.jsonl"

    registrar(arquivo, {
        "evento": "inicio",
        "agente": "AgentePT",
        "versao": "0.2",
        "modo": modo,
        "persona": perfil,
        "ambiente": "civrealm/FreecivLLM-v0"
    })

    env = gym.make(
        "civrealm/FreecivLLM-v0",
        username="ptagente"
    )
    agente = AgentePT(modo)

    try:
        obs, info = env.reset()

        for passo in range(limite):
            acao, detalhe = agente.decidir(info)

            registrar(arquivo, {
                "evento": "decisao",
                "passo": passo,
                **detalhe
            })

            obs, recompensa, terminou, truncou, info = env.step(acao)

            registrar(arquivo, {
                "evento": "resultado",
                "passo": passo,
                "turno": info.get("turn"),
                "recompensa": recompensa,
                "terminou": terminou,
                "truncou": truncou
            })

            print(
                f"Passo {passo} | Turno {info.get('turn')} "
                f"| Acao: {acao} | Recompensa: {recompensa}",
                flush=True
            )

            if terminou or truncou:
                break

    except Exception as erro:
        registrar(arquivo, {
            "evento": "erro",
            "mensagem": repr(erro)
        })
        raise

    finally:
        try:
            env.close()
        except Exception as erro:
            registrar(arquivo, {
                "evento": "aviso_fechamento",
                "mensagem": repr(erro)
            })

        print(f"Registro salvo em: {arquivo}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modo", choices=["teste", "llm"], default="teste"
    )
    parser.add_argument("--passos", type=int, default=12)
    args = parser.parse_args()
    executar(args.modo, args.passos)
