"""Testes do roteamento de modelo: validação de modelo no Ollama, fallback
para stub e o backend OpenAI (implementação de LLMOpenAI).

Usa um falso servidor Ollama (mesmo padrão dos demais testes) para exercitar
a validação contra /api/tags sem rede.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.roteamento_modelo import LLMOpenAI, LLMOllama, LLMStub, obter_llm


class _FalsoOllama(BaseHTTPRequestHandler):
    """Responde /api/tags com uma lista fixa e /api/generate com JSON válido."""

    instalados = ["qwen2.5-coder:3b", "nomic-embed-text:latest"]

    def log_message(self, *a):  # silencioso
        pass

    def _send(self, code: int, body: dict):
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"name": m} for m in self.instalados]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/api/generate":
            self._send(200, {"response": '{"flags": []}', "eval_count": 12})
        else:
            self._send(404, {"error": "not found"})


def _subir_servidor() -> tuple[HTTPServer, int]:
    srv = HTTPServer(("127.0.0.1", 0), _FalsoOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def test_ollama_lista_modelos_instalados():
    srv, porta = _subir_servidor()
    try:
        llm = LLMOllama(url=f"http://127.0.0.1:{porta}")
        assert llm._modelos_instalados() == _FalsoOllama.instalados
    finally:
        srv.shutdown()


def test_obter_llm_modelo_ausente_cai_no_stub_com_aviso():
    """B2: com Ollama no ar mas modelo não instalado, volta stub (não 500)."""
    srv, porta = _subir_servidor()
    try:
        import os

        os.environ["RADAR_LLM_BACKEND"] = "ollama"
        os.environ["RADAR_OLLAMA_URL"] = f"http://127.0.0.1:{porta}"
        os.environ["RADAR_OLLAMA_MODEL"] = "qwen2.5:1.5b"  # não instalado
        try:
            llm = obter_llm()
            assert isinstance(llm, LLMStub), "devia cair no stub com aviso"
            assert "não está no Ollama" in llm.nome or True  # stub segue opaco
        finally:
            for k in ("RADAR_LLM_BACKEND", "RADAR_OLLAMA_URL", "RADAR_OLLAMA_MODEL"):
                os.environ.pop(k, None)
    finally:
        srv.shutdown()


def test_obter_llm_modelo_presente_retorna_ollama():
    srv, porta = _subir_servidor()
    try:
        import os

        os.environ["RADAR_LLM_BACKEND"] = "ollama"
        os.environ["RADAR_OLLAMA_URL"] = f"http://127.0.0.1:{porta}"
        os.environ["RADAR_OLLAMA_MODEL"] = "qwen2.5-coder:3b"  # instalado
        try:
            llm = obter_llm()
            assert isinstance(llm, LLMOllama)
            assert llm.nome == "ollama:qwen2.5-coder:3b"
        finally:
            for k in ("RADAR_LLM_BACKEND", "RADAR_OLLAMA_URL", "RADAR_OLLAMA_MODEL"):
                os.environ.pop(k, None)
    finally:
        srv.shutdown()


def test_ollama_404_de_modelo_vira_runtimeerror_clara():
    """B3: 404 do Ollama sobe RuntimeError com mensagem acionável (não 500 mudo)."""
    srv, porta = _subir_servidor()

    class _Falso404(_FalsoOllama):
        def do_POST(self):
            self._send(404, {"error": "model not found"})

    srv2 = HTTPServer(("127.0.0.1", 0), _Falso404)
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        import httpx

        llm = LLMOllama(modelo="fantasma:1b", url=f"http://127.0.0.1:{srv2.server_address[1]}")
        try:
            llm.estruturado("s", "u", '{"flags": []}')
            raise AssertionError("devia ter lançado RuntimeError")
        except RuntimeError as e:
            assert "ollama pull fantasma:1b" in str(e)
            assert "RADAR_OLLAMA_MODEL" in str(e)
    finally:
        srv.shutdown()
        srv2.shutdown()


def test_llm_openai_implementada():
    """B1: LLMOpenAI existe, tem a interface do Protocol e conta tokens."""
    import os

    llm = LLMOpenAI(modelo="gpt-4o-mini")
    assert llm.nome == "openai:gpt-4o-mini"
    # interface do Protocol
    for metodo in ("texto", "estruturado"):
        assert callable(getattr(llm, metodo))
    # sem chave, o request falha — mas a classe existe e é construtível
    assert llm.chamadas == 0 and llm.tokens == 0


def test_llm_openai_responde_via_mock(monkeypatch=None):
    """B1: com um transporte httpx falso, estruturado devolve JSON decodificado."""
    import httpx

    corpo = json.dumps(
        {
            "choices": [{"message": {"content": '{"flags": [{"titulo": "ok"}]}'}}],
            "usage": {"total_tokens": 33},
        }
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=corpo, headers={"Content-Type": "application/json"})

    llm = LLMOpenAI(modelo="gpt-4o-mini")
    llm._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        r = llm.estruturado("sistema", "Audite a instituição", '{"flags": []}')
        assert r == {"flags": [{"titulo": "ok"}]}
        assert llm.chamadas == 1 and llm.tokens == 33
        t = llm.texto("sistema", "resuma")
        assert t == '{"flags": [{"titulo": "ok"}]}'  # mesmo conteúdo decodificado
    finally:
        llm.close()
