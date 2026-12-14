"""Testes do laço de decisão autônoma (o coração do novo tema).

Um ``LLMStub`` com SEQUÊNCIA de respostas faz o papel de um modelo que
decide passo a passo: cada teste roda um laço inteiro de investigação sem
rede e sem custo, e verifica os invariantes do laço — crédito cobrado por
ferramenta, decisão ilegível não gasta crédito, parecer obrigatório no fim,
especialização emergente a partir de decisões reais (não de roteiro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.arquiteturas.agente_unico import AgenteUnico
from radar.arquiteturas.multiagente import SistemaMultiagente
from radar.dados import SnapshotProvider
from radar.roteamento_modelo import LLMStub

DATA = Path(__file__).resolve().parents[1] / "data" / "snapshot"


@pytest.fixture
def provedor() -> SnapshotProvider:
    return SnapshotProvider(DATA)


def test_laco_multiagente_gasta_credito_e_publica_parecer(provedor):
    """O laço de decisão chama ferramentas (gasta crédito) e termina em parecer."""
    # sequência: ferramenta → ferramenta → nota → parecer
    # uma FILA POR AGENTE (chave = "do agente Agente-N"): os agentes rodam em
    # threads paralelas e consomem a MESMA sequência; com fila única eles
    # disputam as respostas em corrida e o teste falhava ~20% das execuções
    # (um agente recebia "parecer" de primeira e não gastava crédito).
    decisoes = [
        '{"acao": "ferramenta", "nome": "carregar_series", "instituicao": "Banco Frágil S.A."}',
        '{"acao": "ferramenta", "nome": "regras_red_flags", "instituicao": "Banco Frágil S.A."}',
        '{"acao": "nota", "conteudo": "Basiléia caindo 3 anos seguidos, série confirmada."}',
        '{"acao": "parecer", "flags": [{"codigo": "NF-01", "titulo": "Queda de solvência", '
        '"descricao": "Basiléia em queda", "evidencia": "9.2% em 2024", '
        '"severidade": "grave", "fonte": "mercado"}], "resumo": "Sinais de alerta na solvência."}',
    ]
    llm = LLMStub({
        f"do agente Agente-{i}": decisoes for i in (1, 2)
    })
    ma = SistemaMultiagente(provedor, llm, n_agentes=2)
    rel = ma.auditar("Banco Frágil S.A.")

    # cada agente gastou créditos com as 2 ferramentas do roteiro do stub
    for agente in ma.agentes:
        assert agente.creditos < 6, "nenhuma ferramenta foi cobrada"
        assert agente.parecer is not None, "laço terminou sem parecer"
    # a nota do stub apareceu no blackboard (estigmergia via laço de decisão)
    notas = ma.blackboard.notas()
    assert any("Basiléia caindo" in n.conteudo for n in notas)
    # o parecer trouxe a flag do modelo
    assert "NF-01" in {f.codigo for f in rel.flags}


def test_laco_decisao_ilegivel_nao_gasta_credito(provedor):
    """Ação inválida devolve feedback sem cobrar crédito; o laço continua."""
    decisoes = [
        '{"acao": "ferramenta", "nome": "hackear_bcb", "instituicao": "Banco Frágil S.A."}',
        '{"acao": "parecer", "flags": [], "resumo": "Investigação encerrada."}',
    ]
    llm = LLMStub({"Passo de decisão": decisoes})
    ma = SistemaMultiagente(provedor, llm, n_agentes=1)
    ma.auditar("Banco Frágil S.A.")
    agente = ma.agentes[0]
    assert agente.creditos == 6, "ação ilegível não pode cobrar crédito"
    assert agente.parecer is not None


def test_laco_esgota_creditos_e_forca_parecer(provedor):
    """Sem créditos, o agente é obrigado a publicar parecer com o que tem."""
    # gasta todos os 6 créditos e nunca publica parecer
    ferramenta = '{"acao": "ferramenta", "nome": "carregar_series", "instituicao": "Banco Sólido S.A."}'
    decisoes = [ferramenta] * 10
    llm = LLMStub({"Passo de decisão": decisoes})
    ma = SistemaMultiagente(provedor, llm, n_agentes=1)
    rel = ma.auditar("Banco Sólido S.A.")
    agente = ma.agentes[0]
    assert agente.creditos == 0, "orçamento não foi respeitado"
    assert agente.parecer is not None, "créditos esgotados sem parecer forçado"


def test_laco_agente_unico_escolhe_ferramenta(provedor):
    """O agente único com sequência de decisões roda o _passo_llm de verdade."""
    decisoes = [
        '{"nome": "carregar_series", "args": {"instituicao": "Banco Frágil S.A."}}',
        '{"nome": "regras_red_flags", "args": {"instituicao": "Banco Frágil S.A."}}',
        '{"nome": "montar_relatorio", "args": {"instituicao": "Banco Frágil S.A.", '
        '"flags": [], "resumo": "Investigação concluída em modo de alerta."}}',
    ]
    llm = LLMStub({"Próximo passo": decisoes})
    ag = AgenteUnico(provedor, llm)
    rel = ag.auditar("Banco Frágil S.A.")
    assert rel.arquitetura == "agente"
    # o laço de decisão montou o relatório a partir da escolha do modelo
    assert {"RF-01", "RF-03", "RF-04", "RF-05"} <= {f.codigo for f in rel.flags}


def test_ferramenta_qualidade_dados(provedor):
    """A ferramenta nova reporta lacunas de anos, indicador a indicador."""
    from radar.ferramentas import Ferramentas

    ferr = Ferramentas(provedor)
    relatorio = ferr.qualidade_dados("Banco Ausente S.A.")
    assert "faltando" in relatorio, "a série incompleta do Banco Ausente não apareceu"
    relatorio_solido = ferr.qualidade_dados("Banco Sólido S.A.")
    assert "completas" in relatorio_solido
