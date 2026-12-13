"""Testes do parser tolerante de flags e do backend Ollama.

O parser é a linha de defesa contra respostas malformadas de modelos
pequenos (qwen2.5:0.5b erra acentos, campos e tipos com frequência) —
robustez verificada caso a caso aqui.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.modelos import Severidade
from radar.parser_flags import parse_flag_bruta, parse_flags_llm, parse_severidade


def test_severidade_com_acento():
    assert parse_severidade("crítica") == Severidade.CRITICA
    assert parse_severidade("ATENÇÃO") == Severidade.ATENCAO
    assert parse_severidade("grave") == Severidade.GRAVE
    assert parse_severidade("inexistente") == Severidade.ATENCAO  # padrão
    assert parse_severidade(None) == Severidade.ATENCAO
    assert parse_severidade(42) == Severidade.ATENCAO


def test_flag_com_campos_ingles():
    flag = parse_flag_bruta(
        {"title": "Regulator intervention", "severity": "critical", "code": "NF-09"}
    )
    assert flag is not None
    assert flag.titulo == "Regulator intervention"
    assert flag.severidade == Severidade.CRITICA
    assert flag.codigo == "NF-09"
    assert flag.fonte == "mercado"  # fonte desconhecida cai no padrão


def test_flag_ilegivel_e_descartada():
    assert parse_flag_bruta({"codigo": "NF-01"}) is None  # sem titulo nem descricao
    assert parse_flag_bruta("não é dict") is None
    assert parse_flag_bruta(None) is None


def test_parse_flags_llm_respostas_degeneradas():
    flags, avisos = parse_flags_llm(None)
    assert flags == [] and avisos
    flags, avisos = parse_flags_llm({"flags": "não lista"})
    assert flags == [] and avisos
    flags, avisos = parse_flags_llm({})
    assert flags == [] and avisos == []
    flags, avisos = parse_flags_llm({"flags": [{"titulo": "ok"}, "lixo", {"codigo": "X"}]})
    assert len(flags) == 1 and flags[0].titulo == "ok"
    assert len(avisos) == 2  # "lixo" e a flag sem conteúdo


def test_codigo_automatico_progressivo():
    flags, _ = parse_flags_llm({"flags": [{"titulo": "a"}, {"titulo": "b"}]})
    assert [f.codigo for f in flags] == ["NF-01", "NF-02"]


def test_backend_ollama_offline_nao_quebra_import():
    """Sem servidor, o construtor não conecta (conexão é preguiçosa)."""
    from radar.roteamento_modelo import LLMOllama

    llm = LLMOllama(url="http://127.0.0.1:1")  # porta impossível
    assert llm.nome.startswith("ollama:")


def test_resumo_seguro_fail_safe():
    """Resumo reprovado vira texto padrão; o relatório nunca se perde."""
    from radar.guardrails import resumo_seguro

    ruim = "Recomendamos a compra de ações deste banco agora."
    saida = resumo_seguro(ruim, 3)
    assert "compra" not in saida.lower()
    assert "3" in saida and "guardrail" in saida

    bom = "Há sinais de alerta na solvência; monitore a série de Basiléia."
    assert resumo_seguro(bom, 2) == bom
