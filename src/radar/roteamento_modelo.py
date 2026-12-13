"""Camada de roteamento de modelo (LLM) com fallback determinístico.

Três backends selecionáveis por variável de ambiente (``RADAR_LLM_BACKEND``):

- ``ollama`` (padrão do grupo): Qwen local e gratuito via API do Ollama
  (``RADAR_OLLAMA_URL``, padrão http://127.0.0.1:11434). Modelos locais vão
  melhor com saída estruturada por JSON Schema (``format``) do que com tool
  calling — mesma decisão do anvil_modeler. Testado com qwen2.5:0.5b/1.5b.
- ``openai``: modelo de API quando houver ``OPENAI_API_KEY`` (deploy).
- ``stub``: respostas gravadas, para testes automatizados e evals
  reprodutíveis sem custo e sem rede.

A interface mínima (``texto`` e ``estruturado``) existe porque as três
arquiteturas devem trocar de modelo sem tocar no resto do código.
"""

from __future__ import annotations

import json
from typing import Protocol


class LLM(Protocol):
    def texto(self, prompt_sistema: str, prompt_usuario: str) -> str: ...

    def estruturado(self, prompt_sistema: str, prompt_usuario: str, esquema: str) -> dict: ...

    @property
    def nome(self) -> str: ...


class LLMOllama:
    """Qwen local via Ollama (``ollama serve``): sem custo, sem chave, offline.

    ``estruturado`` usa o parâmetro ``format`` do Ollama com um JSON Schema
    mínimo derivado do esquema textual pedido pela arquitetura — os modelos
    pequenos seguem o schema muito melhor do que tool calling.
    """

    def __init__(self, modelo: str | None = None, url: str | None = None) -> None:
        import os

        self._modelo = modelo or os.environ.get("RADAR_OLLAMA_MODEL", "qwen2.5:1.5b")
        self._url = (url or os.environ.get("RADAR_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self._client = None
        self.chamadas = 0       # observabilidade: chamadas e tokens acumulados
        self.tokens = 0

    @property
    def nome(self) -> str:
        return f"ollama:{self._modelo}"

    def _get_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=600.0)  # CPU lenta + laço autônomo: passos podem ser longos
        return self._client

    def _gerar(self, prompt: str, formato: dict | None = None) -> dict:
        payload = {"model": self._modelo, "prompt": prompt, "stream": False}
        if formato is not None:
            payload["format"] = formato
        resposta = self._get_client().post(f"{self._url}/api/generate", json=payload)
        resposta.raise_for_status()
        dados = resposta.json()
        self.chamadas += 1
        self.tokens += int(dados.get("eval_count", 0))
        return dados

    def texto(self, prompt_sistema: str, prompt_usuario: str) -> str:
        prompt = f"{prompt_sistema}\n\n{prompt_usuario}"
        dados = self._gerar(prompt)
        return (dados.get("response") or "").strip()

    def estruturado(self, prompt_sistema: str, prompt_usuario: str, esquema: str) -> dict:
        # O texto de esquema chega como exemplo de JSON; convertemos para um
        # JSON Schema permissivo (propriedades string/array) que o Ollama
        # consegue impor na decodificação.
        try:
            exemplo = json.loads(esquema)
        except json.JSONDecodeError:
            exemplo = {}
        propriedades = {}
        for chave, valor in exemplo.items():
            if isinstance(valor, list):
                propriedades[chave] = {"type": "array", "items": {"type": "object"}}
            elif isinstance(valor, str):
                propriedades[chave] = {"type": "string"}
            else:
                propriedades[chave] = {"type": "string"}
        formato = {
            "type": "object",
            "properties": propriedades or {"flags": {"type": "array", "items": {"type": "object"}}},
            "required": list(propriedades.keys()) or ["flags"],
        }
        prompt = (
            f"{prompt_sistema}\n\n{prompt_usuario}\n\n"
            "Responda APENAS com JSON válido, sem texto fora do JSON."
        )
        dados = self._gerar(prompt, formato=formato)
        try:
            return json.loads(dados.get("response") or "{}")
        except json.JSONDecodeError:
            return {}

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


class LLMStub:
    """LLM falso para desenvolvimento e evals: respostas roteadas por palavra-chave.

    Garante que a lógica das arquiteturas seja exercitável sem rede nem chave
    de API — mesmo padrão dos notebooks da disciplina (mundos simulados).

    Um valor pode ser uma ``str`` (sempre a mesma resposta) ou uma ``list``
    de respostas consumidas em ordem e em ciclo (thread-safe), para exercitar
    laços de decisão: a i-ésima chamada que casa com a chave devolve a i-ésima
    resposta da lista. As chaves são consultadas na ordem em que foram
    inseridas no dicionário — ponha marcadores de laço (ex.: "Audite a")
    antes dos nomes de instituição, porque o prompt do laço contém ambos.
    """

    def __init__(self, respostas: dict[str, str | list[str]] | None = None) -> None:
        import threading

        self.respostas = respostas or {}
        self._filas: dict[str, list[str]] = {
            k: list(v) for k, v in self.respostas.items() if isinstance(v, list)
        }
        self._lock = threading.Lock()

    @property
    def nome(self) -> str:
        return "stub:gravado"

    def _resposta_da_chave(self, chave: str) -> str:
        with self._lock:
            fila = self._filas.get(chave)
            if fila:
                resposta = fila.pop(0)
                fila.append(resposta)  # ciclo: o laço de decisão nunca esgota
                return resposta
        return self.respostas[chave]  # type: ignore[index]

    def texto(self, prompt_sistema: str, prompt_usuario: str) -> str:
        for chave in self.respostas:
            if chave in prompt_usuario or chave in prompt_sistema:
                return self._resposta_da_chave(chave)
        return (
            "A auditoria aponta sinais de alerta que merecem acompanhamento, "
            "sem qualquer recomendação de investimento."
        )

    def estruturado(self, prompt_sistema: str, prompt_usuario: str, esquema: str) -> dict:
        for chave in self.respostas:
            if chave in prompt_usuario or chave in prompt_sistema:
                try:
                    return json.loads(self._resposta_da_chave(chave))
                except json.JSONDecodeError:
                    continue
        return {"flags": []}


def obter_llm(stub: LLMStub | None = None) -> LLM:
    """Escolhe o LLM pela variável RADAR_LLM_BACKEND (ollama|openai|stub).

    Padrão de decisão: explícito ganha de implícito. Sem variável, usa ollama
    se o servidor responder, openai se houver chave de API, senão o stub —
    assim `pytest` roda offline e o `make demo` usa o Qwen local.
    """
    import os

    if stub is not None:
        return stub
    backend = os.environ.get("RADAR_LLM_BACKEND", "").lower()
    if backend == "stub":
        return LLMStub()
    if backend == "ollama":
        return LLMOllama()
    if backend == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("RADAR_LLM_BACKEND=openai exige OPENAI_API_KEY")
        return LLMOpenAI()
    # automático
    try:
        ollama = LLMOllama()
        resposta = ollama._get_client().get(f"{ollama._url}/api/tags")
        if resposta.status_code == 200:
            return ollama
        ollama.close()
    except Exception:  # noqa: BLE001 - sem servidor local, segue o fallback
        pass
    if os.environ.get("OPENAI_API_KEY"):
        return LLMOpenAI()
    return LLMStub()
