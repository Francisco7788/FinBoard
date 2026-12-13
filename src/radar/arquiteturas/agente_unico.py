"""Arquitetura 2 — Agente único com function calling.

O mesmo ferramental do workflow, mas agora é o modelo que decide quais
ferramentas chamar, em que ordem e quando parar (lab 05). Implementado com
``create_agent`` do LangChain quando há modelo real; com um laço manual
determinístico (mesma interface) quando roda com ``LLMStub``.

Guardrails aplicados: parâmetros validados nas ferramentas, checagem de
injection no texto de eventos e guardrail de saída no resumo.
"""

from __future__ import annotations

import json
from typing import Any

from radar.dados import DataProvider
from radar.ferramentas import Ferramentas
from radar.guardrails import (
    checar_parametro_instituicao,
    checar_texto_suspeito,
    resumo_seguro,
)
from radar.modelos import RedFlag, RelatorioAuditoria
from radar.parser_flags import parse_flags_llm
from radar.roteamento_modelo import LLM, LLMStub

PROMPT_AGENTE = """Você é um auditor de demonstrações financeiras de instituições financeiras.

Sua tarefa: dada uma instituição, levantar red flags (sinais de alerta) a partir de
dados públicos — séries de Basiléia, cobertura de capital e lucros dos últimos
5 anos, mais eventos relevantes. Você NUNCA recomenda compra ou venda: apenas
sinaliza riscos com evidência numérica.

Plano sugerido:
1. carregar_series para ver os dados brutos;
2. calcular_indicadores para as métricas agregadas;
3. regras_red_flags para as flags determinísticas;
4. eventos_recentes para o contexto narrativo;
5. montar_relatorio com as flags encontradas e um resumo em modo de alerta.

Regras: cite números das ferramentas como evidência; não invente dados; se a
instituição não existir, diga isso no resumo e não monte relatório."""


class AgenteUnico:
    """Agente único: o modelo controla o fluxo por function calling."""

    def __init__(self, provedor: DataProvider, llm: LLM) -> None:
        self.provedor = provedor
        self.llm = llm
        self.ferr = Ferramentas(provedor)

    # -- catálogo de ferramentas (nome -> função) ------------------
    def _catalogo(self) -> dict[str, Any]:
        return {
            "listar_instituicoes": lambda args: self.ferr.listar_instituicoes(),
            "carregar_series": lambda args: self.ferr.carregar_series(
                checar_parametro_instituicao(args["instituicao"])
            ),
            "calcular_indicadores": lambda args: self.ferr.calcular_indicadores(
                checar_parametro_instituicao(args["instituicao"])
            ),
            "regras_red_flags": lambda args: self.ferr.regras_red_flags(
                checar_parametro_instituicao(args["instituicao"])
            ),
            "eventos_recentes": lambda args: self.ferr.eventos_recentes(
                checar_parametro_instituicao(args["instituicao"])
            ),
            "montar_relatorio": lambda args: self._montar(args),
        }

    def _montar(self, args: dict) -> str:
        flags = [RedFlag.model_validate(f) for f in args.get("flags", [])]
        # fail-safe 1: a linha de base determinística SEMPRE entra no relatório
        # (mesmo que o modelo esqueça as flags das ferramentas que chamou)
        nome = checar_parametro_instituicao(args["instituicao"])
        try:
            base = self._flags_deterministicas(nome)
        except Exception:  # noqa: BLE001 - instituição inexistente: sem base
            base = []
        codigos = {f.codigo for f in flags}
        for flag in base:
            if flag.codigo not in codigos:
                flags.append(flag)
                codigos.add(flag.codigo)
        # fail-safe 2: resumo reprovado vira texto padrão, o relatório não se perde
        resumo = resumo_seguro(args.get("resumo", "Auditoria concluída."), len(flags))
        relatorio = self.ferr.montar_relatorio(nome, flags, resumo, "agente")
        self._ultimo_relatorio = relatorio
        return "Relatório montado. " + json.dumps(
            {"flags": len(relatorio.flags), "arquitetura": "agente"}, ensure_ascii=False
        )

    # ------------------------------------------------------ execução
    def _passo_stub(self, historico: list[dict], catalogo: dict) -> dict | None:
        """Laço com LLMStub: decide a próxima ferramenta por heurística de estado.

        Como o stub não raciocina, o laço segue uma política documentada:
        carrega tudo na ordem do plano e monta o relatório ao final. Serve
        para exercitar o caminho de dados nos testes sem modelo real.
        """
        chamadas = [h for h in historico if h["papel"] == "tool"]
        nomes = [h["nome"] for h in chamadas]
        nome = historico[0]["conteudo"].get("instituicao")
        ordem = [
            ("carregar_series", {"instituicao": nome}),
            ("calcular_indicadores", {"instituicao": nome}),
            ("regras_red_flags", {"instituicao": nome}),
            ("eventos_recentes", {"instituicao": nome}),
        ]
        for nome_ferramenta, args in ordem:
            if nome_ferramenta not in nomes:
                return {"nome": nome_ferramenta, "args": args}
        if "montar_relatorio" not in nomes:
            flags = self._flags_deterministicas(nome)
            resumo = self.llm.texto(
                "Resuma em modo de alerta, sem recomendação de investimento.",
                f"Instituição: {nome}",
            )
            return {
                "nome": "montar_relatorio",
                "args": {
                    "instituicao": nome,
                    "flags": [f.model_dump() for f in flags],
                    "resumo": resumo,
                },
            }
        return None

    def _flags_deterministicas(self, nome: str) -> list[RedFlag]:
        try:
            series = self.provedor.series_da_instituicao(nome)
        except Exception:  # noqa: BLE001
            return []
        from radar.indicadores import calcular_metricas, detectar_red_flags_deterministicas

        metricas = calcular_metricas(series)
        flags = detectar_red_flags_deterministicas(metricas, series)
        # enriquecimento narrativo pelo LLM (ou stub com resposta gravada)
        resposta = self.llm.estruturado(
            "Levante no máximo 2 red flags narrativas.",
            f"Instituição: {nome}\n" + self.ferr.eventos_recentes(nome),
            '{"flags": []}',
        )
        narrativas, _avisos = parse_flags_llm(resposta)
        flags.extend(narrativas)
        return flags

    def _passo_llm(self, historico: list[dict], catalogo: dict, instituicao: str) -> dict | None:
        """Laço de decisão real: o modelo escolhe a próxima ferramenta.

        Cada passo é uma chamada ``estruturado`` com o histórico de ações e
        resultados renderizado no prompt; o modelo responde com a próxima
        ferramenta e argumentos, ou ``montar_relatorio`` para encerrar. É o
        mesmo contrato do ``_passo_stub`` — os dois exercitam o mesmo caminho
        de código, mudando só quem decide.

        Decisão ilegível NÃO encerra a investigação: o agente pede de novo
        com um aviso (até 2 retries por passo). Modelos pequenos erram o
        formato com frequência; encerrar sem relatório seria fail-closed.
        """
        rastro_texto = ""
        for h in historico[1:]:  # pula o passo "user" inicial
            rastro_texto += f"- {h['nome']}({h['conteudo']})\n"
        if not rastro_texto:
            rastro_texto = "(nenhuma ação ainda)\n"
        aviso = ""
        for tentativa in range(3):  # 1 tentativa + 2 retries
            resposta = self.llm.estruturado(
                PROMPT_AGENTE
                + "\n\nHistórico de ações já executadas (com o resultado resumido):\n"
                + rastro_texto
                + f"\nInstituição a investigar: {instituicao}\n"
                + aviso
                + "Ferramentas disponíveis: "
                + ", ".join(catalogo)
                + '.\nResponda SÓ com JSON: {"nome": "<ferramenta>", "args": '
                '{"instituicao": "..."} }. Comece por carregar_series e '
                "calcule os indicadores antes de montar o relatório. Quando "
                "tiver evidência suficiente, responda montar_relatorio com as "
                "flags e o resumo.",
                f"Próximo passo da investigação de '{instituicao}'.",
                '{"nome": "", "args": {}}',
            )
            if isinstance(resposta, dict):
                nome = str(resposta.get("nome", "")).strip()
                if nome in catalogo:
                    return {"nome": nome, "args": resposta.get("args") or {}}
            # formato errado: avisa e pede de novo
            aviso = (
                f"ATENÇÃO: sua resposta anterior ({resposta!r:.200}) não era "
                "uma ferramenta válida. "
            )
        # 3 formatos errados seguidos: encerra montando o que já tem —
        # _montar funde a linha de base determinística, então o relatório
        # sai com as flags determinísticas mesmo assim (fail-safe)
        return {"nome": "montar_relatorio", "args": {"instituicao": instituicao, "flags": [], "resumo": ""}}

    # ----------------------------------------------------------- pública
    def auditar(self, instituicao: str, max_passos: int = 8) -> RelatorioAuditoria:
        instituicao = checar_parametro_instituicao(instituicao)
        catalogo = self._catalogo()
        self._ultimo_relatorio = None
        historico: list[dict] = [
            {"papel": "user", "conteudo": {"instituicao": instituicao}}
        ]

        # com LLMStub (respostas gravadas) o laço heurístico documenta o
        # caminho; com modelo real (ou stub de sequência) o modelo decide.
        usar_decisao_llm = not isinstance(self.llm, LLMStub) or bool(
            getattr(self.llm, "_filas", None)
        )

        for _ in range(max_passos):
            if usar_decisao_llm:
                proximo = self._passo_llm(historico, catalogo, instituicao)
            else:
                proximo = self._passo_stub(historico, catalogo)
            if proximo is None:
                break
            try:
                resultado = catalogo[proximo["nome"]](proximo["args"])
            except Exception as exc:  # noqa: BLE001 - erro vira observação do agente
                resultado = f"Erro na ferramenta: {exc}"
            historico.append({"papel": "tool", "nome": proximo["nome"], "conteudo": proximo["args"]})
            # checa injection no retorno de ferramentas (dados públicos)
            checar_texto_suspeito(str(resultado), "retorno de ferramenta")

        if self._ultimo_relatorio is None:
            relatorio = self.ferr.montar_relatorio(
                instituicao,
                [],
                "O agente não conseguiu montar o relatório com as ferramentas disponíveis.",
                "agente",
            )
            relatorio = relatorio.model_copy(
                update={
                    "negativa": "Execução do agente não produziu relatório; "
                    "verificar rastro de execução."
                }
            )
            return relatorio

        relatorio = self._ultimo_relatorio
        # HITL: as flags críticas saem pendentes; a aprovação é aplicada
        # explicitamente pela interface (POST /api/aprovar), nunca no automático.
        return relatorio
