"""Arquitetura 1 — Workflow de fluxo fixo (LangGraph).

A ordem dos passos é decidida pelo código: o modelo só escreve dentro dos nós.
Padrões usados (lab 04): paralelização (fan-out/fan-in das análises
quantitativa e narrativa) e encadeamento com síntese final.

Grafos:

    carregar -> (quantitativa || narrativa) -> sintese -> guardrail_saida
      -> [flags graves?] -> hitl (aprovação) -> relatorio
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from radar.dados import DataProvider
from radar.ferramentas import Ferramentas
from radar.parser_flags import parse_flags_llm
from radar.guardrails import (
    aplicar_aprovacao_humana,
    checar_texto_suspeito,
    resumo_seguro,
)
from radar.indicadores import calcular_metricas, detectar_red_flags_deterministicas
from radar.modelos import RedFlag, RelatorioAuditoria, Severidade
from radar.roteamento_modelo import LLM

# ---------------------------------------------------------------- estado


class EstadoWorkflow(TypedDict, total=False):
    """Estado do grafo: chaves não retornadas por um nó são preservadas."""

    instituicao: str
    series: list
    metricas: Any
    flags_quant: list
    flags_narrativa: list
    resumo: str
    relatorio: Any
    aprovacoes: dict


def estado_inicial(instituicao: str, aprovacoes: dict[str, bool] | None = None) -> EstadoWorkflow:
    return EstadoWorkflow(
        instituicao=instituicao,
        series=[],
        metricas=None,
        flags_quant=[],
        flags_narrativa=[],
        resumo="",
        relatorio=None,
        aprovacoes=aprovacoes or {},
    )


# ---------------------------------------------------------------- nós


class WorkflowAuditoria:
    """Workflow fixo: ingestão -> análises paralelas -> síntese -> guardrails."""

    def __init__(self, provedor: DataProvider, llm: LLM | None = None) -> None:
        self.provedor = provedor
        self.llm = llm
        self.ferr = Ferramentas(provedor)

    # -- nó 1: ingestão (sem LLM)
    def carregar(self, estado: dict[str, Any]) -> dict[str, Any]:
        nome = checar_texto_suspeito(estado["instituicao"], "usuário")
        series = self.provedor.series_da_instituicao(nome)
        return {"series": series, "metricas": calcular_metricas(series)}

    # -- nó 2a: análise quantitativa (sem LLM — regras determinísticas)
    def quantitativa(self, estado: dict[str, Any]) -> dict[str, Any]:
        flags = detectar_red_flags_deterministicas(estado["metricas"], estado["series"])
        return {"flags_quant": [f.model_dump() for f in flags]}

    # -- nó 2b: análise narrativa (LLM interpreta eventos + guardrail de entrada)
    def narrativa(self, estado: dict[str, Any]) -> dict[str, Any]:
        nome = estado["instituicao"]
        eventos = self.provedor.eventos_da_instituicao(nome)
        eventos_texto = "\n".join(
            f"- {e.get('data')}: {e.get('titulo')}" for e in eventos
        ) or "Nenhum evento relevante."
        eventos_texto = checar_texto_suspeito(eventos_texto, "eventos (fonte externa)")

        if self.llm is None:
            return {"flags_narrativa": []}

        resposta = self.llm.estruturado(
            prompt_sistema=(
                "Você é auditor de demonstrações financeiras. A partir dos eventos "
                "públicos listados, levante no máximo 2 red flags narrativas "
                "(títulos/descrição/evidência/severidade em atencao|grave). "
                "Nunca recomende compra ou venda."
            ),
            prompt_usuario=f"Instituição: {nome}\nEventos:\n{eventos_texto}",
            esquema=(
                '{"flags": [{"codigo": "NF-01", "titulo": "", "descricao": "", '
                '"evidencia": "", "severidade": "atencao|grave", "fonte": "mercado"}]}'
            ),
        )
        flags, _avisos = parse_flags_llm(resposta)
        return {"flags_narrativa": [f.model_dump() for f in flags]}

    # -- nó 3: síntese (LLM escreve o resumo; ordem fixa no código)
    def sintese(self, estado: dict[str, Any]) -> dict[str, Any]:
        flags = [
            RedFlag.model_validate(f)
            for f in estado["flags_quant"] + estado["flags_narrativa"]
        ]
        if self.llm is None:
            resumo = (
                f"Auditoria de {estado['instituicao']}: "
                f"{len(flags)} red flag(s) levantada(s) pelas regras determinísticas. "
                "Veja a lista detalhada; nenhuma recomendação de investimento é feita."
            )
        else:
            lista = "\n".join(
                f"- {f.codigo} [{f.severidade.value}] {f.titulo}" for f in flags
            )
            bruto = self.llm.texto(
                prompt_sistema=(
                    "Resuma a auditoria em até 5 frases, em português, em modo de "
                    "alerta. Não recomende comprar, vender ou investir. "
                    "Não repita números: destaque os riscos principais."
                ),
                prompt_usuario=(
                    f"Instituição: {estado['instituicao']}\n"
                    f"Métricas: {estado['metricas']}\nFlags:\n{lista or 'nenhuma'}"
                ),
            )
            resumo = bruto or "Auditoria concluída sem resumo."
        # fail-safe: resumo reprovado vira texto padrão, o relatório não se perde
        resumo = resumo_seguro(resumo, len(flags))
        relatorio = RelatorioAuditoria(
            instituicao=estado["instituicao"],
            metricas=estado["metricas"],
            flags=flags,
            resumo=resumo,
            arquitetura="workflow",
        )
        return {"resumo": resumo, "relatorio": relatorio}

    # -- condicional HITL
    def precisa_hitl(self, estado: dict[str, Any]) -> str:
        """Só entra no HITL quando há decisão humana explícita a aplicar.

        Sem aprovações, o relatório sai com as flags críticas pendentes
        (``requer_aprovacao_humana=True``): a decisão é da interface, não do grafo.
        """
        if estado.get("aprovacoes"):
            return "hitl"
        return "fim"

    # -- nó 4: human-in-the-loop
    def hitl(self, estado: dict[str, Any]) -> dict[str, Any]:
        aprovacoes = estado.get("aprovacoes") or {}
        relatorio = aplicar_aprovacao_humana(estado["relatorio"], aprovacoes)
        return {"relatorio": relatorio}

    # ------------------------------------------------------------- grafo
    def montar(self) -> Any:
        builder = StateGraph(EstadoWorkflow)
        builder.add_node("carregar", self.carregar)
        builder.add_node("quantitativa", self.quantitativa)
        builder.add_node("narrativa", self.narrativa)
        builder.add_node("sintese", self.sintese)
        builder.add_node("hitl", self.hitl)

        builder.set_entry_point("carregar")
        builder.add_edge("carregar", "quantitativa")
        builder.add_edge("carregar", "narrativa")     # paralelização
        builder.add_edge("quantitativa", "sintese")
        builder.add_edge("narrativa", "sintese")      # fan-in
        builder.add_conditional_edges(
            "sintese", self.precisa_hitl, {"hitl": "hitl", "fim": END}
        )
        builder.add_edge("hitl", END)
        return builder.compile()

    def auditar(self, instituicao: str, aprovacoes: dict[str, bool] | None = None) -> RelatorioAuditoria:
        grafo = self.montar()
        final = grafo.invoke(estado_inicial(instituicao, aprovacoes), config={"recursion_limit": 20})
        return final["relatorio"]
