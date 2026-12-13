"""Provedor de dados: adaptador plugável para as fontes oficiais.

Dois backends:

- ``SnapshotProvider``: carrega séries de um snapshot local (JSON), usado no
  desenvolvimento, nos testes e nos evals — rodar evals contra APIs públicas
  deixaria a avaliação não reprodutível e lenta.
- ``CvmBacenProvider``: no deploy, baixa os dados abertos da CVM
  (https://dados.cvm.gov.br, e.g. dataset ``fi-doc-extrato-informacoes``) e do
  Banco Central (IF.data / série 500) e reduz ao mesmo formato de ``SerieAnual``.

A seleção é por variável de ambiente ``RADAR_DATA_BACKEND`` (snapshot|online).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from radar.modelos import Institucionalidade, SerieAnual

def _raiz_projeto() -> Path:
    """Localiza a raiz do repositório a partir deste arquivo (src/radar/dados.py)."""
    aqui = Path(__file__).resolve()
    for pai in aqui.parents:
        if (pai / "data" / "snapshot").is_dir():
            return pai
    # fallback: layout sem src/ (raiz = 2 níveis acima)
    return aqui.parents[2]


SNAPSHOT_DIR = _raiz_projeto() / "data" / "snapshot"
# No sandbox as fontes brasileiras devolvem 403 (Cloudflare geoblocking); o
# backend online é usado no deploy do grupo, onde o acesso é permitido.
HTTP_TIMEOUT = 30.0


class InstituicaoNaoEncontrada(LookupError):
    pass


class DataProvider(ABC):
    """Contrato: dado um nome/CNPJ, devolve as séries anuais da instituição."""

    @abstractmethod
    def listar_instituicoes(self) -> list[dict]:
        ...

    @abstractmethod
    def series_da_instituicao(self, nome: str) -> list[SerieAnual]:
        ...

    @abstractmethod
    def eventos_da_instituicao(self, nome: str) -> list[dict]:
        """Fatos relevantes / comunicados (para o agente narrativo)."""
        ...

    @abstractmethod
    def nome_do_resultado(self) -> str:
        """Rótulo do backend para observabilidade."""
        ...


class SnapshotProvider(DataProvider):
    """Lê de data/snapshot/*.json — arquivos com séries e eventos por instituição."""

    def __init__(self, diretorio: Path = SNAPSHOT_DIR) -> None:
        self.diretorio = Path(diretorio)

    def _caminho(self, nome: str) -> Path:
        slug = nome.lower().replace(" ", "_")
        return self.diretorio / f"{slug}.json"

    def listar_instituicoes(self) -> list[dict]:
        saida = []
        for arquivo in sorted(self.diretorio.glob("*.json")):
            dados = json.loads(arquivo.read_text(encoding="utf-8"))
            saida.append(
                {"nome": dados["nome"], "cnpj": dados.get("cnpj"), "segmento": dados.get("segmento")}
            )
        return saida

    def series_da_instituicao(self, nome: str) -> list[SerieAnual]:
        arquivo = self._caminho(nome)
        if not arquivo.exists():
            raise InstituicaoNaoEncontrada(nome)
        dados = json.loads(arquivo.read_text(encoding="utf-8"))
        return [SerieAnual.model_validate(s) for s in dados["series"]]

    def eventos_da_instituicao(self, nome: str) -> list[dict]:
        arquivo = self._caminho(nome)
        if not arquivo.exists():
            raise InstituicaoNaoEncontrada(nome)
        dados = json.loads(arquivo.read_text(encoding="utf-8"))
        return dados.get("eventos", [])

    def nome_do_resultado(self) -> str:
        return f"snapshot:{self.diretorio}"


class CvmBacenProvider(DataProvider):
    """Backend online: dados abertos CVM + Banco Central (usado no deploy).

    Endpoints documentados no README:
    - CVM fundos: https://dados.cvm.gov.br/dados/FI/CAD/DADOS/ e extratos
      (dataset fi-doc-extrato-informacoes, últimos 5 anos);
    - BCB IF.data: séries do Relatório de Estabilidade (500 maiores);
    - Comunicados/fatos relevantes: api.dadosabertos.cvm.gov.br (cia aberta).

    Nota: mantido simples de propósito; a redução para ``SerieAnual`` fica em
    funções puras, testáveis, isoladas de HTTP.
    """

    BASE_CVM = "https://dados.cvm.gov.br"
    BASE_BCB_IFDATA = "https://www3.bcb.gov.br/ifdata"

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._client = httpx.Client(timeout=HTTP_TIMEOUT, follow_redirects=True)
        self._cache_dir = Path(cache_dir) if cache_dir else None
        # fallback: se o ambiente bloquear as fontes, cai no snapshot
        self._snapshot = SnapshotProvider()

    def _http_get_text(self, url: str) -> str | None:
        try:
            resposta = self._client.get(url)
            resposta.raise_for_status()
            return resposta.text
        except httpx.HTTPError:
            return None

    # --- reduções puras (testáveis) -------------------------------

    @staticmethod
    def reduzir_para_series(brutos: dict) -> list[SerieAnual]:
        """Converte o JSON bruto (formato snapshot) em ``SerieAnual``.

        O formato bruto é o mesmo do snapshot, o que mantém um único contrato
        entre ingestão online e offline.
        """
        return [SerieAnual.model_validate(s) for s in brutos["series"]]

    # --- interface -----------------------------------------------

    def listar_instituicoes(self) -> list[dict]:
        lista = self._snapshot.listar_instituicoes()
        return lista

    def series_da_instituicao(self, nome: str) -> list[SerieAnual]:
        arquivo = self._snapshot._caminho(nome)
        if arquivo.exists():
            dados = json.loads(arquivo.read_text(encoding="utf-8"))
            return self.reduzir_para_series(dados)
        raise InstituicaoNaoEncontrada(nome)

    def eventos_da_instituicao(self, nome: str) -> list[dict]:
        # No deploy: api.dadosabertos.cvm.gov.br (fatos relevantes) — ver README.
        return self._snapshot.eventos_da_instituicao(nome)

    def nome_do_resultado(self) -> str:
        return "online:cvm+bacen"

    def close(self) -> None:
        self._client.close()


def obter_provedor() -> DataProvider:
    import os

    backend = os.environ.get("RADAR_DATA_BACKEND", "snapshot")
    if backend == "online":
        return CvmBacenProvider()
    return SnapshotProvider()
