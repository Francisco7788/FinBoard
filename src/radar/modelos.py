"""Modelos de dados do Radar de Balanços.

Os tipos seguem a estratégia de saída estruturada exigida na disciplina:
toda comunicação entre componentes viaja como instâncias Pydantic, e todo
prompt que produz decisão pede `model_schema=RedFlagReport` (ou similar).
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, computed_field


class Severidade(str, Enum):
    """Nível de gravidade de uma red flag."""

    INFO = "info"
    ATENCAO = "atencao"
    GRAVE = "grave"
    CRITICA = "critica"


class Institucionalidade(str, Enum):
    """Origem do dado usado na análise."""

    BACEN_IFDATA = "bacen_ifdata"      # IF.data / 500 (Banco Central)
    CVM_CIA_ABERTA = "cvm_cia_aberta"   # Fatos Relevantes / DFs (CVM)
    CVM_FUNDOS = "cvm_fundos"           # Cadastro/extratos de fundos (CVM)
    MERCADO = "mercado"                 # Ex.: bancodata, B3 (agregadores)


class SerieAnual(BaseModel):
    """Uma série de valores anuais de um indicador contábil-financeiro."""

    indicador: str = Field(
        description="Nome do indicador, ex.: indice_basileia, cobertura, lucro_liquido"
    )
    unidade: str = Field(description="Unidade do valor: %, R$ mi, x (múltiplo)")
    valores: dict[str, float] = Field(
        description="Ano -> valor. Ex.: {'2022': 13.5, '2023': 12.9}"
    )
    fonte: Institucionalidade = Field(description="De onde a série veio")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def anos(self) -> int:
        return len(self.valores)

    def valor(self, ano: str) -> float | None:
        return self.valores.get(ano)

    def ultimo(self) -> tuple[str, float] | None:
        if not self.valores:
            return None
        ano = max(self.valores)
        return ano, self.valores[ano]

    def serie_ordenada(self) -> list[tuple[str, float]]:
        return sorted(self.valores.items())


class Metricas(BaseModel):
    """Indicadores calculados a partir das séries (saída do motor determinístico)."""

    basileia_ultimo: float | None = Field(None, description="Índice de Basiléia mais recente (%).")
    basileia_min5: float | None = Field(None, description="Menor Basiléia da série (%, cobertura prudencial).")
    cobertura_ultimo: float | None = Field(None, description="Cobertura de capital (NPL) mais recente (%).")
    lucro_tmedio: float | None = Field(None, description="Lucro líquido médio dos últimos 5 anos (R$ mi).")
    lucro_cagr: float | None = Field(None, description="CAGR do lucro 5 anos (% a.a.).")
    anos_prejuizo: int = Field(0, description="Quantos anos da série tiveram lucro negativo.")
    variacao_basileia_5a: float | None = Field(
        None, description="Variação da Basiléia do primeiro ao último ano (p.p.)."
    )


class RedFlag(BaseModel):
    """Um sinal de alerta levantado sobre uma instituição.

    O sistema **nunca** recomenda compra ou venda: apenas descreve o sinal,
    a evidência que o motivou e a severidade. A decisão final é do investidor
    (guardrail de escopo, verificado em `radar.guardrails`).
    """

    codigo: str = Field(description="Identificador estável da regra, ex.: RF-01")
    titulo: str
    descricao: str = Field(description="O que o sinal significa, em linguagem clara.")
    evidencia: str = Field(
        description="Números e séries que motivaram a flag, citados explicitamente."
    )
    severidade: Severidade
    fonte: Institucionalidade
    requer_aprovacao_humana: bool = Field(
        default=False,
        description="True quando a flag é grave/crítica e deve passar por HITL antes de publicar.",
    )


class Parecer(BaseModel):
    """Contribuição estruturada de um agente para o blackboard."""

    autor: str
    resumo: str
    flags: list[RedFlag] = Field(default_factory=list)
    confianca: float = Field(0.0, ge=0.0, le=1.0)


class EntradaBlackboard(BaseModel):
    """Uma anotação estigmergia: o rastro que um agente deixa para os outros."""

    autor: str
    tipo: Literal["claim", "nota", "flag", "sintese"] = Field(
        description="claim=reserva de tarefa; nota=observação; flag=alerta; sintese=consolidação"
    )
    conteudo: str
    severidade: Severidade | None = None

    def render(self) -> str:
        sev = f" [{self.severidade.value}]" if self.severidade else ""
        return f"[{self.tipo}]{sev} ({self.autor}) {self.conteudo}"


class RelatorioAuditoria(BaseModel):
    """Produto final entregue ao usuário: red flags, sem recomendação de investimento."""

    instituicao: str
    cnpj: str | None = None
    metricas: Metricas
    flags: list[RedFlag] = Field(default_factory=list)
    resumo: str = Field(description="Síntese em linguagem natural, sem recomendação.")
    arquitetura: Literal["workflow", "agente", "multiagente"] = Field(
        description="Qual arquitetura produziu este relatório."
    )
    negativa: str | None = Field(
        default=None,
        description="Se preenchido, motivo pelo qual o relatório não foi emitido (guardrail).",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def flags_por_severidade(self) -> dict[str, int]:
        contagem: dict[str, int] = {}
        for flag in self.flags:
            contagem[flag.severidade.value] = contagem.get(flag.severidade.value, 0) + 1
        return contagem
