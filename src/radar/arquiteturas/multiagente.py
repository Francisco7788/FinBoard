"""Arquitetura 3 — Sistema multiagente emergente sobre blackboard.

A contribuição central do projeto, transposta da aula 21 para a investigação
financeira:

- **Knowledge sources (KS)**: quatro aspectos da investigação — ``solvencia``
  (Basiléia), ``rentabilidade`` (lucros), ``qualidade_dados`` (séries) e
  ``narrativa`` (eventos). Cada KS é um papel que um agente pode reivindicar.
- **Agentes idênticos e autônomos**: mesmo prompt, mesmas ferramentas, nenhum
  supervisor. A divisão do trabalho emerge das reservas (``claim``) e das
  notas (estigmergia). Cada agente roda um LAÇO DE DECISÃO: em cada passo o
  modelo vê o blackboard atual + catálogo de ferramentas + créditos restantes
  e escolhe a próxima ação (ferramenta, nota ou parecer final); o roteiro de
  investigação não está escrito em código.
- **Créditos**: cada agente tem orçamento de ações; cada ferramenta custa 1
  crédito; esgotar o orçamento sem publicar parecer conta como falha do
  agente, registrada no rastro.
- **Síntese**: um passo final consolida os pareceres e as flags do
  blackboard no relatório (sem agente coordenador: é montagem).

Diferente da aula, os agentes não competem por cidades: competem por
*aspectos* da mesma instituição, e as notas de um aspecto podem mudar o que
vale a pena investigar em outro (ex.: uma nota de "qualidade_dados" com série
incompleta atrai outro agente para a narrativa).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from radar.blackboard import Blackboard
from radar.dados import DataProvider
from radar.ferramentas import Ferramentas
from radar.guardrails import checar_texto_suspeito, resumo_seguro
from radar.indicadores import calcular_metricas, detectar_red_flags_deterministicas
from radar.modelos import (
    EntradaBlackboard,
    Parecer,
    RelatorioAuditoria,
    SerieAnual,
    Severidade,
)
from radar.parser_flags import parse_flags_llm
from radar.roteamento_modelo import LLM

ASPECTOS = ["solvencia", "rentabilidade", "qualidade_dados", "narrativa"]

CREDITOS_INICIAL = 6  # ações de ferramenta por agente

# Ferramentas que o agente pode invocar no laço de decisão. O resultado vira
# uma nota pública no blackboard — é assim que os outros ficam sabendo.
FERRAMENTAS_AGENTE = (
    "carregar_series",
    "calcular_indicadores",
    "regras_red_flags",
    "eventos_recentes",
    "qualidade_dados",
)

ESQUEMA_DECISAO = (
    '{"acao": "ferramenta|nota|parecer", "nome": "", "instituicao": "", '
    '"conteudo": "", "flags": [], "resumo": ""}'
)


@dataclass
class AgenteAuditor:
    """Contexto local de um agente (iguais no início, divergem pela experiência)."""

    nome: str
    creditos: int = CREDITOS_INICIAL
    aspecto: str = ""
    acoes: list[dict] = field(default_factory=list)
    parecer: Parecer | None = None


PROMPT_MULTI = """Você é um agente investigador de instituições financeiras. Outros agentes
iguais a você investigam a mesma instituição ao mesmo tempo. Vocês não se
falam: têm em comum apenas um blackboard, que todos leem e onde todos
escrevem. É só por ele que você fica sabendo o que os outros fizeram.

Aspectos da investigação: solvencia (Basiléia), rentabilidade (lucros),
qualidade_dados (completude/consistência das séries) e narrativa (eventos
relevantes). Aspecto reservado por você: {aspecto}.

LAÇO DE DECISÃO — em cada passo, escolha UMA ação e responda em JSON:
- {{"acao": "ferramenta", "nome": "<uma de: {ferramentas}>", "instituicao": "{instituicao}"}}
  Custa 1 crédito. O resultado é publicado como nota no blackboard.
- {{"acao": "nota", "conteudo": "<descoberta ou suspeita para os outros agentes>"}}
  Grátis. Registra o que você percebeu no blackboard.
- {{"acao": "parecer", "flags": [{{"codigo": "...", "titulo": "...", "descricao": "...",
  "evidencia": "...", "severidade": "atencao|grave|critica", "fonte": "mercado"}}],
  "resumo": "<2 frases em modo de alerta>"}}
  Encerra sua investigação e publica seu parecer final.

Créditos restantes: {creditos}. Sem créditos, só resta publicar o parecer.

Regras: cite números das ferramentas como evidência; não invente dados;
NUNCA recomende compra ou venda; investigue primeiro e publique o parecer
só quando tiver evidência suficiente.

Blackboard, como está agora:
{blackboard}"""


class SistemaMultiagente:
    """Coordenação emergente: N agentes idênticos + blackboard compartilhado.

    Cada agente roda um LAÇO DE DECISÃO autônomo: o modelo escolhe a próxima
    ação (ferramenta, nota ou parecer final) a cada passo; o roteiro de
    investigação não está escrito em código. A coordenação continua emergente
    (claims + estigmergia), agora sobre decisões reais do modelo.
    """

    def __init__(self, provedor: DataProvider, llm: LLM, n_agentes: int = 3) -> None:
        assert n_agentes >= 1
        self.provedor = provedor
        self.llm = llm
        self.n_agentes = n_agentes
        self.ferr = Ferramentas(provedor)
        self.blackboard = Blackboard()
        self._lock = threading.Lock()

    # ------------------------------------------------------- ações locais
    def _agir(self, agente: AgenteAuditor, acao: str, args: dict) -> str:
        """Cobra 1 crédito e executa uma ação de ferramenta."""
        if agente.creditos <= 0:
            return "Créditos esgotados; publique seu parecer."
        if acao not in FERRAMENTAS_AGENTE:
            return f"Ferramenta desconhecida: {acao}. Use uma de: {', '.join(FERRAMENTAS_AGENTE)}."
        resultado = getattr(self.ferr, acao)(**args)
        agente.creditos -= 1
        agente.acoes.append({"acao": acao, "args": args})
        checar_texto_suspeito(str(resultado), "retorno de ferramenta")
        return resultado

    def _notar(self, agente: AgenteAuditor, conteudo: str, severidade: Severidade | None = None) -> None:
        self.blackboard.escrever(
            EntradaBlackboard(autor=agente.nome, tipo="nota", conteudo=conteudo, severidade=severidade)
        )

    def _claim(self, agente: AgenteAuditor, aspecto: str) -> tuple[bool, str]:
        return self.blackboard.claim(aspecto, agente.nome)

    # -------------------------------------------- um passo do laço de decisão
    def _decidir(self, agente: AgenteAuditor, instituicao: str) -> dict:
        """Pede ao modelo a próxima ação, com o blackboard atual no prompt."""
        prompt = PROMPT_MULTI.format(
            creditos=agente.creditos,
            aspecto=agente.aspecto or "nenhum — escolha um livre",
            ferramentas=", ".join(FERRAMENTAS_AGENTE),
            instituicao=instituicao,
            blackboard=self.blackboard.estado_para_prompt(),
        )
        resposta = self.llm.estruturado(
            prompt,
            f"Passo de decisão do agente {agente.nome} investigando "
            f"'{instituicao}'. Responda só o JSON da ação.",
            ESQUEMA_DECISAO,
        )
        return resposta if isinstance(resposta, dict) else {}

    def _passo(self, agente: AgenteAuditor, decisao: dict, instituicao: str) -> str | None:
        """Executa a decisão; devolve None quando o agente publicou parecer."""
        acao = str(decisao.get("acao", "")).strip().lower()

        if acao == "ferramenta":
            nome = str(decisao.get("nome", "")).strip()
            resultado = self._agir(
                agente, nome, {"instituicao": instituicao}
            )
            # o resultado da ferramenta vira nota pública (estigmergia)
            self._notar(agente, f"[{nome}] {resultado}")
            return resultado

        if acao == "nota":
            conteudo = str(decisao.get("conteudo", "")).strip()
            if conteudo:
                self._notar(agente, conteudo)
            return conteudo or "Nota vazia ignorada."

        if acao == "parecer" or ("flags" in decisao and not acao):
            # respostas no formato antigo ({"flags": ..., "resumo": ...}) são
            # tratadas como parecer direto — compatibilidade dos evals stub
            flags, _avisos = parse_flags_llm(decisao)
            resumo = str(decisao.get("resumo", ""))
            agente.parecer = Parecer(autor=agente.nome, resumo=resumo, flags=flags)
            # publica as flags no blackboard (estigmergia)
            for flag in flags:
                self.blackboard.escrever(
                    EntradaBlackboard(
                        autor=agente.nome,
                        tipo="flag",
                        conteudo=f"{flag.codigo} [{flag.severidade.value}] {flag.titulo}: "
                        f"{flag.evidencia}",
                        severidade=flag.severidade,
                    )
                )
            return None  # encerra o laço deste agente

        # decisão ilegível: não gasta crédito, o laço pergunta de novo
        return (
            f"Ação inválida: {decisao.get('acao')!r}. Responda ferramenta, "
            "nota ou parecer."
        )

    # ------------------------------------------------------- ciclo do agente
    def _ciclo(self, nome: str, instituicao: str) -> AgenteAuditor:
        """Laço autônomo de um agente: claim, decidir→agir até o parecer."""
        agente = AgenteAuditor(nome=nome)

        # 1) quebra de simetria: reserva um aspecto disponível
        for aspecto in ASPECTOS:
            ok, _ = self._claim(agente, aspecto)
            if ok:
                agente.aspecto = aspecto
                break

        # 2) laço de decisão: o modelo escolhe cada passo até publicar parecer
        #    (ou esgotar créditos; sem créditos o parecer é obrigatório)
        passos = CREDITOS_INICIAL + 3  # ferramentas + margem p/ nota e parecer
        for _ in range(passos):
            if agente.creditos <= 0 and agente.parecer is None:
                # orçamento esgotado: força o parecer com o que já investigou
                decisao = {"acao": "parecer", "flags": [], "resumo": ""}
                self._passo(agente, decisao, instituicao)
                break
            decisao = self._decidir(agente, instituicao)
            if self._passo(agente, decisao, instituicao) is None:
                break  # parecer publicado

        # agente que terminou sem parecer: registrado como falha local
        if agente.parecer is None:
            agente.parecer = Parecer(
                autor=agente.nome,
                resumo="Agente encerrou sem publicar parecer (investigação inconclusiva).",
                flags=[],
            )
        return agente

    # ------------------------------------------------------- orquestração
    def auditar(self, instituicao: str) -> RelatorioAuditoria:
        self.blackboard.reset(instituicao)
        agentes: list[AgenteAuditor] = []

        with ThreadPoolExecutor(max_workers=self.n_agentes) as pool:
            futures = [
                pool.submit(self._ciclo, f"Agente-{i+1}", instituicao)
                for i in range(self.n_agentes)
            ]
            for futuro in futures:
                agentes.append(futuro.result())
        self.agentes = agentes  # exposto para rastro/testes (thread-safe: leitura após join)

        # 5) montagem: linha de base determinística + pareceres emergentes
        series = self.provedor.series_da_instituicao(instituicao)
        metricas = calcular_metricas(series)
        flags = list(detectar_red_flags_deterministicas(metricas, series))
        codigos = {f.codigo for f in flags}
        for agente in agentes:
            if agente.parecer is None:
                continue
            for flag in agente.parecer.flags:
                if flag.codigo not in codigos:
                    flags.append(flag)
                    codigos.add(flag.codigo)

        resumo = " ".join(
            agente.parecer.resumo
            for agente in agentes
            if agente.parecer and agente.parecer.resumo
        ).strip() or (
            "A auditoria emergente levantou "
            f"{len(flags)} sinal(is) de alerta. Nenhuma recomendação de investimento é feita."
        )
        # fail-safe: resumo reprovado vira texto padrão, o relatório não se perde
        resumo = resumo_seguro(resumo, len(flags))

        relatorio = RelatorioAuditoria(
            instituicao=instituicao,
            metricas=metricas,
            flags=flags,
            resumo=resumo,
            arquitetura="multiagente",
        )
        # HITL: as flags críticas saem pendentes; a aprovação é aplicada
        # explicitamente pela interface (POST /api/aprovar), nunca no automático.
        return relatorio
