"""API da aplicação Radar de Balanços (deploy).

Rotas:
- GET  /                -> interface web
- GET  /api/instituicoes -> lista de instituições
- POST /api/auditar      -> roda a auditoria (arquitetura escolhida)
- GET  /api/health       -> liveness para o deploy

A arquitetura usada em cada chamada é parâmetro (?arquitetura=workflow|agente|
multiagente); a default é a vencedora da comparação (multiagente, ver README).
HITL: flags graves/críticas são devolvidas com requer_aprovacao_humana=true;
a aprovação é aplicada via POST /api/aprovar.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from radar.arquiteturas.agente_unico import AgenteUnico
from radar.arquiteturas.multiagente import SistemaMultiagente
from radar.arquiteturas.workflow import WorkflowAuditoria
from radar.dados import obter_provedor
from radar.guardrails import ViolacaoGuardrail, aplicar_aprovacao_humana
from radar.roteamento_modelo import obter_llm

app = FastAPI(title="Radar de Balanços", version="0.1.0")

ARQUITETURAS = {"workflow", "agente", "multiagente"}


class PedidoAuditoria(BaseModel):
    instituicao: str
    arquitetura: str = "multiagente"


class PedidoAprovacao(BaseModel):
    relatorio: dict
    aprovacoes: dict[str, bool]


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/instituicoes")
def instituicoes() -> list[dict]:
    return obter_provedor().listar_instituicoes()


@app.post("/api/auditar")
def auditar(pedido: PedidoAuditoria) -> dict:
    if pedido.arquitetura not in ARQUITETURAS:
        raise HTTPException(400, f"arquitetura inválida; use uma de {sorted(ARQUITETURAS)}")
    provedor = obter_provedor()
    llm = obter_llm()
    try:
        if pedido.arquitetura == "workflow":
            rel = WorkflowAuditoria(provedor, llm).auditar(pedido.instituicao)
        elif pedido.arquitetura == "agente":
            rel = AgenteUnico(provedor, llm).auditar(pedido.instituicao)
        else:
            rel = SistemaMultiagente(provedor, llm).auditar(pedido.instituicao)
    except ViolacaoGuardrail as violacao:
        raise HTTPException(422, f"guardrail:{violacao.tipo}: {violacao.mensagem}")
    except LookupError as erro:
        raise HTTPException(404, str(erro))
    return rel.model_dump()


@app.post("/api/aprovar")
def aprovar(pedido: PedidoAprovacao) -> dict:
    """HITL: aplica as aprovações humanas às flags graves/críticas."""
    from radar.modelos import RelatorioAuditoria

    try:
        rel = RelatorioAuditoria.model_validate(pedido.relatorio)
    except Exception as erro:
        raise HTTPException(400, f"relatório inválido: {erro}")
    return aplicar_aprovacao_humana(rel, pedido.aprovacoes).model_dump()


@app.get("/", response_class=HTMLResponse)
def interface() -> HTMLResponse:
    pagina = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(pagina)
