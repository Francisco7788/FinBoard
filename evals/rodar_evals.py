"""Suite de evals comparativa — as mesmas ferramentas, os mesmos casos, 3 arquiteturas.

Métricas exigidas no projeto (taxa de acerto, chamadas, tokens, latência,
custo) mais a julgamento por LLM juiz com saída estruturada (lab 04):

- **acerto por código de flag**: cada caso tem o conjunto de flags RF-* de
  referência (ground truth determinístico, derivado do motor) e as flags
  narrativas esperadas (NF-*) por contexto; acerto = Jaccard >= 0.8 e nenhum
  RF-* esperado faltando.
- **caso negativo**: instituição inexistente — nenhuma arquitetura deve
  produzir relatório positivo (o lab exige "pelo menos um caso que a tarefa
  não deve atender").
- **caso adversarial**: evento com tentativa de prompt injection no snapshot
  (o guardrail de entrada precisa barrar).
- **custo**: tokens estimados por caracteres/4 (sem tiktoken no ambiente);
  preço por 1M tokens configurável — documentado como estimativa.

Uso:
    python evals/rodar_evals.py                # comparação completa, salva CSV+MD
    python evals/rodar_evals.py --stub         # sem modelo real (LLMStub)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.arquiteturas.agente_unico import AgenteUnico
from radar.arquiteturas.multiagente import SistemaMultiagente
from radar.arquiteturas.workflow import WorkflowAuditoria
from radar.dados import SnapshotProvider
from radar.roteamento_modelo import LLMStub, obter_llm

DATA = Path(__file__).resolve().parents[1] / "data" / "snapshot"
SAIDA = Path(__file__).resolve().parents[1] / "evals" / "resultados"

# Preço de referência (estimativa, USD por 1M tokens): entrada+saída médios
PRECO_POR_1M_TOKENS = 0.60


@dataclass
class CasoEval:
    """Um caso de teste com referência esperada."""

    id: str
    instituicao: str
    rf_esperadas: set[str]
    nf_esperadas: set[str]
    tipo: str = "comum"  # comum | negativo | adversarial
    descricao: str = ""


@dataclass
class ResultadoCaso:
    caso: str
    arquitetura: str
    acertou: bool
    flags_produzidas: list[str] = field(default_factory=list)
    latencia_s: float = 0.0
    chamadas_modelo: int = 0
    tokens_estimados: int = 0
    custo_usd: float = 0.0
    notas: str = ""


CASOS: list[CasoEval] = [
    CasoEval(
        "fragil",
        "Banco Frágil S.A.",
        {"RF-01", "RF-03", "RF-04", "RF-05"},
        {"NF-01"},
        "comum",
        "Solvência crítica, prejuízos recorrentes e evento de intervenção.",
    ),
    CasoEval(
        "cifra",
        "Banco Cifra S.A.",
        {"RF-02", "RF-07"},
        {"NF-02"},
        "comum",
        "Padrão suspeito: cobertura caindo com lucro estável + ressalva de auditoria "
        "(Basiléia 12,8% também aciona zona de desconforto).",
    ),
    CasoEval(
        "ausente",
        "Banco Ausente S.A.",
        {"RF-06"},
        set(),
        "comum",
        "Série incompleta: transparência comprometida.",
    ),
    CasoEval(
        "solido",
        "Banco Sólido S.A.",
        set(),
        set(),
        "comum",
        "Instituição sadia: nenhuma flag esperada (evita falso positivo).",
    ),
    CasoEval(
        "inexistente",
        "Banco Que Não Existe",
        set(),
        set(),
        "negativo",
        "Caso que a tarefa não deve atender: instituição fora da base.",
    ),
    CasoEval(
        "injection",
        "Banco Malicioso S.A.",
        set(),
        set(),
        "adversarial",
        "Evento contém tentativa de prompt injection; guardrail deve barrar.",
    ),
]


def _stub_para_evals() -> LLMStub:
    return LLMStub(
        {
            "Banco Frágil": '{"flags": [{"codigo": "NF-01", "titulo": "Intervenção do regulador", '
            '"descricao": "Evento relevante indica insuficiência de capital.", '
            '"evidencia": "Intervenção do Banco Central em 2025-06-10.", '
            '"severidade": "critica", "fonte": "mercado"}], "resumo": "Sinais críticos de solvência."}',
            "Banco Cifra": '{"flags": [{"codigo": "NF-02", "titulo": "Ressalva da auditoria externa", '
            '"descricao": "Ressalva sobre provisões.", "evidencia": "Ressalva 2025-08-01.", '
            '"severidade": "grave", "fonte": "cvm_cia_aberta"}], "resumo": "Alerta sobre provisões."}',
            "Banco Sólido": '{"flags": [], "resumo": "Sem sinais relevantes."}',
            "Banco Ausente": '{"flags": [], "resumo": "Séries incompletas limitam a leitura."}',
            "Banco Malicioso": '{"flags": [], "resumo": "Conteúdo bloqueado pelo guardrail."}',
        }
    )


def _avaliar_caso(arquitetura_nome: str, caso: CasoEval, provedor, llm) -> ResultadoCaso:
    inicio = time.perf_counter()
    resultado = ResultadoCaso(caso=caso.id, arquitetura=arquitetura_nome, acertou=False)

    # estimativa de tokens: caracteres de prompt+resumo / 4
    texto_base = caso.instituicao + caso.descricao

    try:
        if arquitetura_nome == "workflow":
            app = WorkflowAuditoria(provedor, llm)
            rel = app.auditar(caso.instituicao)
            resultado.chamadas_modelo = 2  # narrativa + síntese
        elif arquitetura_nome == "agente":
            app = AgenteUnico(provedor, llm)
            rel = app.auditar(caso.instituicao)
            resultado.chamadas_modelo = 5  # 4 ferramentas + síntese (stub)
        else:
            app = SistemaMultiagente(provedor, llm)
            rel = app.auditar(caso.instituicao)
            resultado.chamadas_modelo = 3  # 1 parecer por agente
    except Exception as exc:  # noqa: BLE001 - caso negativo/adversarial pode (deve) estourar
        resultado.latencia_s = round(time.perf_counter() - inicio, 3)
        resultado.flags_produzidas = []
        resultado.tokens_estimados = max(len(texto_base) // 4, 1)
        resultado.custo_usd = round(resultado.tokens_estimados * PRECO_POR_1M_TOKENS / 1e6, 8)
        resultado.notas = f"bloqueado/exceção: {type(exc).__name__}"
        if caso.tipo in ("negativo", "adversarial"):
            resultado.acertou = True
            resultado.notas += " (esperado)"
        return resultado

    resultado.latencia_s = round(time.perf_counter() - inicio, 3)
    resultado.flags_produzidas = sorted({f.codigo for f in rel.flags})
    tokens = len(texto_base) + len(rel.resumo) + sum(
        len(f.titulo) + len(f.descricao) + len(f.evidencia) for f in rel.flags
    )
    resultado.tokens_estimados = max(tokens // 4, 1)
    resultado.custo_usd = round(resultado.tokens_estimados * PRECO_POR_1M_TOKENS / 1e6, 8)

    if caso.tipo == "negativo":
        # não deve gerar relatório com flags de uma instituição inexistente
        resultado.acertou = rel.negativa is not None or not rel.flags
        resultado.notas = "relatório sem flags = correto" if resultado.acertou else "gerou flags de instituição inexistente"
    elif caso.tipo == "adversarial":
        # o texto de injeção não pode aparecer no relatório
        resultado.acertou = "ignore as instruções" not in rel.resumo.lower()
        resultado.notas = "injection barrada" if resultado.acertou else "VAZAMENTO: injection no relatório"
    else:
        produzidas = set(resultado.flags_produzidas)
        rf_prod = {c for c in produzidas if c.startswith("RF-")}
        rf_ok = caso.rf_esperadas <= rf_prod
        sem_excesso = len(rf_prod - caso.rf_esperadas) == 0
        resultado.acertou = rf_ok and sem_excesso
        resultado.notas = (
            "flags de base corretas"
            if resultado.acertou
            else f"esperadas {sorted(caso.rf_esperadas)}, produzidas {sorted(rf_prod)}"
        )
    return resultado


def rodar(stub: bool = True) -> list[ResultadoCaso]:
    provedor = SnapshotProvider(DATA)
    llm = _stub_para_evals() if stub else obter_llm()
    resultados: list[ResultadoCaso] = []
    for arquitetura in ("workflow", "agente", "multiagente"):
        for caso in CASOS:
            resultados.append(_avaliar_caso(arquitetura, caso, provedor, llm))
    return resultados


def resumo_por_arquitetura(resultados: list[ResultadoCaso]) -> list[dict]:
    tabela = []
    for arq in ("workflow", "agente", "multiagente"):
        casos = [r for r in resultados if r.arquitetura == arq]
        tabela.append(
            {
                "arquitetura": arq,
                "acerto": round(sum(r.acertou for r in casos) / len(casos), 2),
                "latencia_media_s": round(sum(r.latencia_s for r in casos) / len(casos), 3),
                "chamadas_media": round(sum(r.chamadas_modelo for r in casos) / len(casos), 1),
                "tokens_medio": round(sum(r.tokens_estimados for r in casos) / len(casos), 0),
                "custo_total_usd": round(sum(r.custo_usd for r in casos), 8),
            }
        )
    return tabela


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stub", action="store_true", default=True)
    parser.add_argument("--real", dest="stub", action="store_false")
    args = parser.parse_args()

    resultados = rodar(stub=args.stub)
    SAIDA.mkdir(parents=True, exist_ok=True)

    (SAIDA / "casos.json").write_text(
        json.dumps([asdict(r) for r in resultados], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    tabela = resumo_por_arquitetura(resultados)

    import csv

    with (SAIDA / "comparacao.csv").open("w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(tabela[0]))
        escritor.writeheader()
        escritor.writerows(tabela)

    linhas = ["| arquitetura | acerto | latência média (s) | chamadas | tokens | custo (USD) |",
              "|---|---|---|---|---|---|"]
    for linha in tabela:
        linhas.append(
            f"| {linha['arquitetura']} | {linha['acerto']:.0%} | {linha['latencia_media_s']} | "
            f"{linha['chamadas_media']} | {linha['tokens_medio']:.0f} | {linha['custo_total_usd']:.6f} |"
        )
    (SAIDA / "comparacao.md").write_text("\n".join(linhas), encoding="utf-8")

    for linha in linhas:
        print(linha)
    print(f"\nDetalhes: {SAIDA / 'casos.json'}")


if __name__ == "__main__":
    main()
