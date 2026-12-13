"""Ferramentas compartilhadas pelas três arquiteturas (mesmas ferramentas = comparação justa).

Todas as ferramentas devolvem ``str`` (texto entra no contexto do modelo) e
assinam a auditoria no rastro de observabilidade. Os cálculos numéricos nunca
são feitos pelo modelo: as ferramentas chamam o motor determinístico.
"""

from __future__ import annotations

import json
from typing import Protocol

from radar.dados import DataProvider
from radar.indicadores import calcular_metricas, detectar_red_flags_deterministicas
from radar.modelos import (
    EntradaBlackboard,
    Institucionalidade,
    Metricas,
    RedFlag,
    RelatorioAuditoria,
    SerieAnual,
    Severidade,
)


class Rastro(Protocol):
    """Contrato de observabilidade: cada ferramenta assina o que fez."""

    def registrar(self, evento: dict) -> None: ...


class Ferramentas:
    """Fábrica de ferramentas de auditoria, ligadas a um provedor de dados e a um rastro.

    Para o agente único e o multiagente (LangChain), as mesmas operações são
    expostas como ``@tool`` via :func:`ferramentas_langchain`.
    """

    def __init__(self, provedor: DataProvider, rastro: Rastro | None = None) -> None:
        self.provedor = provedor
        self.rastro = rastro

    def _registrar(self, ferramenta: str, argumentos: dict, resultado: str) -> None:
        if self.rastro is not None:
            self.rastro.registrar(
                {"ferramenta": ferramenta, "argumentos": argumentos, "resultado": resultado[:2000]}
            )

    # ------------------------------------------------------------- catálogo
    def listar_instituicoes(self) -> str:
        lista = self.provedor.listar_instituicoes()
        texto = "\n".join(
            f"- {i['nome']} (segmento: {i.get('segmento') or 'n/d'})" for i in lista
        )
        self._registrar("listar_instituicoes", {}, texto)
        return texto or "Nenhuma instituição disponível."

    def carregar_series(self, instituicao: str) -> str:
        try:
            series = self.provedor.series_da_instituicao(instituicao)
        except Exception as exc:  # noqa: BLE001 - devolve erro legível ao agente
            msg = f"Não encontrei a instituição '{instituicao}': {exc}"
            self._registrar("carregar_series", {"instituicao": instituicao}, msg)
            return msg
        payload = [
            {
                "indicador": s.indicador,
                "unidade": s.unidade,
                "valores": dict(s.serie_ordenada()),
                "fonte": s.fonte.value,
            }
            for s in series
        ]
        texto = json.dumps(payload, ensure_ascii=False, indent=1)
        self._registrar("carregar_series", {"instituicao": instituicao}, texto)
        return texto

    def calcular_indicadores(self, instituicao: str) -> str:
        try:
            series = self.provedor.series_da_instituicao(instituicao)
        except Exception as exc:  # noqa: BLE001
            msg = f"Não encontrei a instituição '{instituicao}': {exc}"
            self._registrar("calcular_indicadores", {"instituicao": instituicao}, msg)
            return msg
        metricas = calcular_metricas(series)
        texto = metricas.model_dump_json(indent=1)
        self._registrar("calcular_indicadores", {"instituicao": instituicao}, texto)
        return texto

    def regras_red_flags(self, instituicao: str) -> str:
        try:
            series = self.provedor.series_da_instituicao(instituicao)
        except Exception as exc:  # noqa: BLE001
            msg = f"Não encontrei a instituição '{instituicao}': {exc}"
            self._registrar("regras_red_flags", {"instituicao": instituicao}, msg)
            return msg
        metricas = calcular_metricas(series)
        flags = detectar_red_flags_deterministicas(metricas, series)
        texto = (
            json.dumps([f.model_dump() for f in flags], ensure_ascii=False, indent=1)
            if flags
            else "[]"
        )
        self._registrar("regras_red_flags", {"instituicao": instituicao}, texto)
        return texto

    def eventos_recentes(self, instituicao: str) -> str:
        try:
            eventos = self.provedor.eventos_da_instituicao(instituicao)
        except Exception as exc:  # noqa: BLE001
            msg = f"Não encontrei a instituição '{instituicao}': {exc}"
            self._registrar("eventos_recentes", {"instituicao": instituicao}, msg)
            return msg
        if not eventos:
            texto = "Nenhum evento relevante registrado."
        else:
            texto = "\n".join(
                f"- {e.get('data', 'n/d')}: {e.get('titulo', '')} ({e.get('fonte', 'n/d')})"
                for e in eventos
            )
        self._registrar("eventos_recentes", {"instituicao": instituicao}, texto)
        return texto

    def qualidade_dados(self, instituicao: str) -> str:
        """Perfil de completude/consistência das séries (o KS 'qualidade_dados').

        A leitura que o laço autônomo precisa fazer antes de confiar em
        métricas: séries com buracos de anos e sobreposições de período são
        listadas indicador a indicador.
        """
        try:
            series = self.provedor.series_da_instituicao(instituicao)
        except Exception as exc:  # noqa: BLE001
            msg = f"Não encontrei a instituição '{instituicao}': {exc}"
            self._registrar("qualidade_dados", {"instituicao": instituicao}, msg)
            return msg
        problemas = []
        for serie in series:
            anos = sorted(int(a) for a in serie.valores)
            faltantes = (
                [a for a in range(anos[0], anos[-1] + 1) if a not in anos]
                if anos
                else []
            )
            if faltantes:
                problemas.append(
                    f"- {serie.indicador}: anos faltando {faltantes} "
                    f"(período {anos[0]}–{anos[-1]})"
                )
            elif not anos:
                problemas.append(f"- {serie.indicador}: série vazia")
        if problemas:
            texto = "Séries com problemas de completude:\n" + "\n".join(problemas)
        else:
            texto = "Todas as séries estão completas e sem lacunas no período."
        self._registrar("qualidade_dados", {"instituicao": instituicao}, texto)
        return texto

    # ------------------------------------------------- montagem do relatório
    def montar_relatorio(
        self,
        instituicao: str,
        flags: list[RedFlag],
        resumo: str,
        arquitetura: str,
    ) -> RelatorioAuditoria:
        try:
            series = self.provedor.series_da_instituicao(instituicao)
            metricas = calcular_metricas(series)
            cnpj = next(
                (i.get("cnpj") for i in self.provedor.listar_instituicoes() if i["nome"] == instituicao),
                None,
            )
        except Exception:  # noqa: BLE001 - relatório sem métricas não deve estourar
            metricas = Metricas()
            cnpj = None
        relatorio = RelatorioAuditoria(
            instituicao=instituicao,
            cnpj=cnpj,
            metricas=metricas,
            flags=flags,
            resumo=resumo,
            arquitetura=arquitetura,  # type: ignore[arg-type]
        )
        self._registrar("montar_relatorio", {"instituicao": instituicao}, relatorio.model_dump_json())
        return relatorio
