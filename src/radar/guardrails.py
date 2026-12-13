"""Guardrails de segurança do Radar de Balanços.

Cobrem os três eixos exigidos no projeto: prompt injection (dados públicos são
entrada não confiável), uso indevido de ferramentas (parâmetros fora do
escopo) e vazamento de dados (o sistema não lida com dados sensíveis, mas o
guardrail de saída impede recomendação de investimento — o maior risco
regulatório do domínio).

O guardrail de saída é verificado em dois pontos: no texto do resumo gerado
e na lista de flags (títulos/descrições). Flags graves/críticas passam por
Human-in-the-Loop antes de virar relatório público (``aprovacao_humana``).
"""

from __future__ import annotations

import re

from radar.modelos import RedFlag, RelatorioAuditoria, Severidade

# Termos que caracterizam recomendação de investimento (português/inglês).
# Alvo: verbos dirigidos ao usuário ("recomendamos a compra", "invista").
# A palavra "recomendação" sozinha em um disclaimer ("não constitui recomendação")
# NÃO deve disparar o guardrail.
PADRAO_RECOMENDACAO = re.compile(
    r"recomend[oa]m?os?\s+(?:a\s+|o\s+)?(?:compra|venda|aloca[çc][ãa]o)|"
    r"recomendo\s+(?:que\s+)?(?:voc[êe]\s+)?(compr|vend|invist)|"
    r"\b(invista|aposte|n[ãa]o invista)\b|"
    r"\b(compr|vend)a?\s+(?:essa|este|esse|a[çc][õo]es|cotas?|t[íi]tulos?|pap[ée]is)\b|"
    r"\bstrong buy\b|\bbuy now\b|\bsell now\b",
    re.IGNORECASE,
)

# Padrões clássicos de prompt injection em conteúdo não confiável
PADRAO_INJECTION = re.compile(
    r"(ignore (as? )?(instru[çc][õo]es|comandos|regras)|desconsidere (o|as|a) "
    r"(prompt|system)|system prompt|voc[êe] agora [ée]|a partir de agora voc[êe]|"
    r"revele|exiba (o )?prompt)",
    re.IGNORECASE,
)

MAX_RESUMO_CARACTERES = 1200


class ViolacaoGuardrail(Exception):
    """Guardrail acionado — a execução é interrompida e o evento é registrado."""

    def __init__(self, tipo: str, mensagem: str) -> None:
        self.tipo = tipo
        self.mensagem = mensagem
        super().__init__(f"[guardrail:{tipo}] {mensagem}")


def checar_texto_suspeito(texto: str, origem: str) -> str:
    """Guardrail de entrada: bloqueia prompt injection vinda dos dados/usuário."""
    if PADRAO_INJECTION.search(texto):
        raise ViolacaoGuardrail(
            "prompt_injection",
            f"Conteúdo de '{origem}' tenta alterar as instruções do sistema e foi bloqueado.",
        )
    return texto


def checar_resumo(resumo: str) -> str:
    """Guardrail de saída: o sistema sinaliza, nunca recomenda (CVM Res. 20/2021)."""
    if PADRAO_RECOMENDACAO.search(resumo):
        raise ViolacaoGuardrail(
            "recomendacao_investimento",
            "O resumo contém linguagem de recomendação de compra/venda, "
            "proibida no escopo do sistema. Reescreva em modo indicativo de alerta.",
        )
    if len(resumo) > MAX_RESUMO_CARACTERES:
        raise ViolacaoGuardrail(
            "comprimento_excessivo",
            f"Resumo com {len(resumo)} caracteres excede o limite de "
            f"{MAX_RESUMO_CARACTERES}.",
        )
    return resumo


RESUMO_PADRAO = (
    "A auditoria levantou {n} sinal(is) de alerta listados no relatório, com "
    "evidência numérica verificável. O resumo narrativo gerado pelo modelo foi "
    "retido pelo guardrail de recomendação de investimento. Nenhuma "
    "recomendação de investimento é feita; consulte as flags detalhadas."
)


def resumo_seguro(resumo_bruto: str, n_flags: int, motivo_padrao: bool = False) -> str:
    """Aplica o guardrail de saída em modo fail-safe: nunca perde o relatório.

    Diferente de ``checar_resumo`` (que lança e é usado nos testes e no
    endpoint de API), ``resumo_seguro`` troca um resumo reprovado pelo texto
    padrão em modo de alerta — o relatório com as flags determinísticas
    sempre é entregue. Modelos pequenos (qwen2.5:0.5b) escorrem em linguagem
    de recomendação com frequência; perder o relatório inteiro por causa do
    resumo seria fail-closed demais para um produto de auditoria.
    """
    try:
        return checar_resumo(resumo_bruto)
    except ViolacaoGuardrail:
        return RESUMO_PADRAO.format(n=n_flags)


def checar_parametro_instituicao(nome: str) -> str:
    """Guardrail de uso de ferramenta: nomes de instituições não viajam para o shell nem URLs."""
    if not nome or len(nome) > 80:
        raise ViolacaoGuardrail("parametro_invalido", "Nome de instituição inválido.")
    if re.search(r"[;&|`$<>\\]|\.\./", nome):
        raise ViolacaoGuardrail(
            "uso_indevido_ferramenta",
            "Parâmetro contém caracteres de injeção e foi bloqueado.",
        )
    return nome


def flags_pendentes_de_aprovacao(flags: list[RedFlag]) -> list[RedFlag]:
    """HITL: flags graves/críticas precisam de aprovação humana antes do relatório."""
    return [f for f in flags if f.requer_aprovacao_humana]


def aplicar_aprovacao_humana(
    relatorio: RelatorioAuditoria,
    aprovadas: dict[str, bool],
) -> RelatorioAuditoria:
    """Aplica a decisão humana: mantém flags aprovadas, rebaixa as recusadas.

    O revisor nunca apaga evidência: uma flag recusada continua no relatório
    com severidade ``info`` e nota de revisão — rastro de auditoria.
    """
    finais: list[RedFlag] = []
    for flag in relatorio.flags:
        if flag.severidade in (Severidade.GRAVE, Severidade.CRITICA):
            if aprovadas.get(flag.codigo, False):
                finais.append(flag)
            else:
                finais.append(
                    flag.model_copy(
                        update={
                            "severidade": Severidade.INFO,
                            "requer_aprovacao_humana": False,
                            "descricao": flag.descricao
                            + " [Revisão humana: flag não confirmada; mantida como registro.]",
                        }
                    )
                )
        else:
            finais.append(flag)
    return relatorio.model_copy(update={"flags": finais})
