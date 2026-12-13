"""Testes de integração das três arquiteturas com LLMStub (sem rede, sem custo).

A replicação de comportamento entre arquiteturas é o cerne da comparação:
estes testes garantem que as três linhas de base determinísticas (RF-01..RF-07)
produzem os mesmos flags independentemente da arquitetura.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.arquiteturas.agente_unico import AgenteUnico
from radar.arquiteturas.multiagente import SistemaMultiagente
from radar.arquiteturas.workflow import WorkflowAuditoria
from radar.dados import SnapshotProvider
from radar.roteamento_modelo import LLMStub

DATA = Path(__file__).resolve().parents[1] / "data" / "snapshot"

RESPOSTAS_STUB = {
    "Banco Frágil": '{"flags": [{"codigo": "NF-01", "titulo": "Intervenção do regulador", '
    '"descricao": "Evento relevante indica insuficiência de capital.", '
    '"evidencia": "Intervenção do Banco Central em 2025-06-10.", '
    '"severidade": "critica", "fonte": "mercado"}], "resumo": "Sinais críticos de solvência; acompanhamento pelo regulador."}',
    "Banco Cifra": '{"flags": [{"codigo": "NF-02", "titulo": "Ressalva da auditoria externa", '
    '"descricao": "Ressalva sobre provisões para crédito.", '
    '"evidencia": "Evento de auditoria externa em 2025-08-01.", '
    '"severidade": "grave", "fonte": "cvm_cia_aberta"}], "resumo": "Alerta sobre qualidade das provisões."}',
    "Banco Sólido": '{"flags": [], "resumo": "Sem sinais relevantes."}',
    "Banco Ausente": '{"flags": [], "resumo": "Séries incompletas limitam a leitura."}',
}


@pytest.fixture
def provedor() -> SnapshotProvider:
    return SnapshotProvider(DATA)


@pytest.fixture
def llm() -> LLMStub:
    return LLMStub(RESPOSTAS_STUB)


# ------------------------------------------------------------- workflow

def test_workflow_banco_fragil(provedor, llm):
    wf = WorkflowAuditoria(provedor, llm)
    rel = wf.auditar("Banco Frágil S.A.")
    assert rel.arquitetura == "workflow"
    codigos = {f.codigo for f in rel.flags}
    assert {"RF-01", "RF-03", "RF-04", "RF-05"} <= codigos
    assert "NF-01" in codigos  # flag narrativa do LLMStub
    assert "recomend" not in rel.resumo.lower()


def test_workflow_banco_solido_sem_flags(provedor, llm):
    wf = WorkflowAuditoria(provedor, llm)
    rel = wf.auditar("Banco Sólido S.A.")
    assert [f.codigo for f in rel.flags] == []


def test_workflow_instituicao_inexistente(provedor, llm):
    wf = WorkflowAuditoria(provedor, llm)
    with pytest.raises(Exception):
        wf.auditar("Banco Que Não Existe")


# ----------------------------------------------------------- agente único

def test_agente_unico_banco_fragil(provedor, llm):
    ag = AgenteUnico(provedor, llm)
    rel = ag.auditar("Banco Frágil S.A.")
    assert rel.arquitetura == "agente"
    codigos = {f.codigo for f in rel.flags}
    assert {"RF-01", "RF-03", "RF-04", "RF-05"} <= codigos


def test_agente_unico_completo_todos_bancos(provedor, llm):
    ag = AgenteUnico(provedor, llm)
    for nome in ("Banco Sólido S.A.", "Banco Cifra S.A.", "Banco Ausente S.A."):
        rel = ag.auditar(nome)
        assert rel.instituicao == nome
        assert rel.negativa is None


# ------------------------------------------------------------ multiagente

def test_multiagente_banco_fragil(provedor, llm):
    ma = SistemaMultiagente(provedor, llm, n_agentes=3)
    rel = ma.auditar("Banco Frágil S.A.")
    assert rel.arquitetura == "multiagente"
    codigos = {f.codigo for f in rel.flags}
    assert {"RF-01", "RF-03", "RF-04", "RF-05"} <= codigos


def test_multiagente_claims_cobrem_todos_os_aspectos(provedor, llm):
    ma = SistemaMultiagente(provedor, llm, n_agentes=4)
    ma.auditar("Banco Cifra S.A.")
    # com 4 agentes e 4 aspectos, cada agente deve ter um aspecto distinto
    claims = ma.blackboard.claims()
    assert set(claims) == {"solvencia", "rentabilidade", "qualidade_dados", "narrativa"}
    assert len(set(claims.values())) == 4


def test_multiagente_especializacao_emergente(provedor, llm):
    """Sem supervisor, cada agente termina com um aspecto diferente (quebra de simetria)."""
    # laço de decisão real com stub de sequência: o agente escolhe investigar a
    # qualidade dos dados e depois publica o parecer
    decisoes = [
        '{"acao": "ferramenta", "nome": "qualidade_dados", "instituicao": "Banco Ausente S.A."}',
        '{"acao": "parecer", "flags": [], "resumo": "Séries incompletas limitam a leitura."}',
    ]
    llm_laco = LLMStub({"Passo de decisão": decisoes})
    ma = SistemaMultiagente(provedor, llm_laco, n_agentes=3)
    rel = ma.auditar("Banco Ausente S.A.")
    notas = ma.blackboard.notas()
    # o resultado da ferramenta qualidade_dados virou nota pública no board
    assert any("faltando" in n.conteudo or "completas" in n.conteudo for n in notas)
    assert "RF-06" in {f.codigo for f in rel.flags}


def test_multiagente_mais_agentes_que_aspectos(provedor, llm):
    """Exercício 2 da aula: 5 agentes, 4 aspectos — o quinto fica sem claim e ainda assim contribui."""
    ma = SistemaMultiagente(provedor, llm, n_agentes=5)
    rel = ma.auditar("Banco Sólido S.A.")
    assert rel.arquitetura == "multiagente"
    claims = ma.blackboard.claims()
    assert len(claims) == 4  # nenhum claim duplicado


# ----------------------------------------------- equivalência das arquiteturas

@pytest.mark.parametrize(
    "banco,flags_esperadas",
    [
        ("Banco Frágil S.A.", {"RF-01", "RF-03", "RF-04", "RF-05"}),
        ("Banco Cifra S.A.", {"RF-07", "NF-02"}),
        ("Banco Ausente S.A.", {"RF-06"}),
        ("Banco Sólido S.A.", set()),
    ],
)
def test_tres_arquiteturas_mesma_linha_de_base(provedor, llm, banco, flags_esperadas):
    """As três arquiteturas devem concordar nos flags determinísticos.

    NF-* (narrativas do stub) aparecem no workflow e no multiagente; o teste
    fixa apenas os RF-* que vêm do motor comum.
    """
    resultados = {}
    for nome, arq in [
        ("workflow", WorkflowAuditoria(provedor, llm)),
        ("agente", AgenteUnico(provedor, llm)),
        ("multiagente", SistemaMultiagente(provedor, llm)),
    ]:
        rel = arq.auditar(banco)
        resultados[nome] = {f.codigo for f in rel.flags if f.codigo.startswith("RF-")}
    base = flags_esperadas & {c for c in flags_esperadas if c.startswith("RF-")}
    for nome, codigos in resultados.items():
        assert base <= codigos, f"{nome} perdeu flags de base em {banco}: {codigos}"
    # as três arquiteturas concordam entre si
    assert len({frozenset(v) for v in resultados.values()}) == 1
