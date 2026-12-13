"""Parser tolerante de flags vindas de um LLM.

Modelos pequenos (qwen2.5:0.5b) erram formas: severidade com acento
("crítica"), campo faltando, valor nulo. O parser normaliza e nunca deixa uma
flag malformada derrubar a execução — uma flag ilegível é descartada com
aviso, o resto do relatório sobrevive. Padrão de robustez de produção:
"fail soft" no conteúdo, "fail hard" apenas nos guardrails.
"""

from __future__ import annotations

import unicodedata

from radar.modelos import Institucionalidade, RedFlag, Severidade

_SEVERIDADES = {
    "info": Severidade.INFO,
    "atencao": Severidade.ATENCAO,
    "atenção": Severidade.ATENCAO,
    "attention": Severidade.ATENCAO,
    "grave": Severidade.GRAVE,
    "serious": Severidade.GRAVE,
    "critica": Severidade.CRITICA,
    "crítica": Severidade.CRITICA,
    "critical": Severidade.CRITICA,
}

_FONTES = {f.value for f in Institucionalidade}


def _sem_acento(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )


def parse_severidade(valor: object) -> Severidade:
    """Normaliza severidade (aceita acento/maiúscula); padrão atencao."""
    if not isinstance(valor, str):
        return Severidade.ATENCAO
    chave = valor.strip().lower()
    direto = _SEVERIDADES.get(chave)
    if direto is not None:
        return direto
    return _SEVERIDADES.get(_sem_acento(chave), Severidade.ATENCAO)


def parse_flag_bruta(bruta: dict, indice: int = 0) -> RedFlag | None:
    """Converte uma flag crua do LLM em ``RedFlag``; None se ilegível."""
    if not isinstance(bruta, dict):
        return None
    titulo = bruta.get("titulo") or bruta.get("title") or ""
    descricao = bruta.get("descricao") or bruta.get("description") or ""
    evidencia = bruta.get("evidencia") or bruta.get("evidence") or ""
    if not (titulo or descricao):
        return None  # sem conteúdo: descarta silenciosamente
    codigo = bruta.get("codigo") or bruta.get("code") or f"NF-{indice + 1:02d}"
    fonte = bruta.get("fonte") or bruta.get("source") or "mercado"
    if not isinstance(fonte, str) or _sem_acento(fonte.strip().lower()) not in _FONTES:
        fonte = "mercado"
    return RedFlag(
        codigo=str(codigo),
        titulo=str(titulo),
        descricao=str(descricao),
        evidencia=str(evidencia),
        severidade=parse_severidade(
            bruta.get("severidade") or bruta.get("severity") or bruta.get("severidade_")
        ),
        fonte=fonte,
    )


def parse_flags_llm(resposta: dict | None) -> tuple[list[RedFlag], list[str]]:
    """Extrai e normaliza flags da resposta estruturada de um LLM.

    Devolve (flags válidas, avisos). Aceita resposta ausente, ``flags`` não
    lista, itens sem campos — e registra o que descartou.
    """
    avisos: list[str] = []
    if not isinstance(resposta, dict):
        return [], ["resposta não é objeto"]
    brutas = resposta.get("flags")
    if brutas is None:
        return [], []
    if not isinstance(brutas, list):
        return [], ["campo flags não é lista"]
    flags: list[RedFlag] = []
    for indice, bruta in enumerate(brutas):
        try:
            flag = parse_flag_bruta(bruta, indice)
        except Exception:  # noqa: BLE001 - nunca derruba a auditoria
            flag = None
        if flag is None:
            avisos.append(f"flag {indice + 1} ilegível, descartada")
        else:
            flags.append(flag)
    return flags, avisos
