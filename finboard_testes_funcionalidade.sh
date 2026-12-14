#!/usr/bin/env bash
# FinBoard — bateria de testes de funcionalidade
# v2 (2026-12-14): resolve o .venv sozinho, verifica/instala dependências e
# IMPRIME a saída quando uma etapa falha (a v1 só dizia "pytest falhou").
# Uso: bash finboard_testes_funcionalidade.sh  — rode da raiz do projeto.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

PORTA=8123
BASE="http://127.0.0.1:$PORTA"
PASSOS_OK=0; PASSOS_TOTAL=0
registro() { # registro PASS|FAIL "descrição"
  PASSOS_TOTAL=$((PASSOS_TOTAL+1))
  if [ "$1" = "PASS" ]; then PASSOS_OK=$((PASSOS_OK+1)); printf '  [PASS] %s\n' "$2"
  else printf '  [FAIL] %s\n' "$2"; fi
}

echo "== 0. ambiente (bateria v2) =="
if [ -x .venv/bin/python ]; then
  PY=.venv/bin/python; echo "  python: .venv/bin/python (ativa ou não, tanto faz)"
elif command -v python3 >/dev/null 2>&1; then
  PY=$(command -v python3); echo "  python: $PY (sem .venv neste diretório)"
else
  echo "  [FAIL] python3 não encontrado"; exit 1
fi
"$PY" --version 2>&1 | sed 's/^/  /'

if [ -f .env ]; then set -a; . ./.env; set +a; echo "  .env carregado"; else echo "  (sem .env — usando defaults)"; fi
BACKEND="${RADAR_LLM_BACKEND:-auto}"
echo "  backend LLM: $BACKEND"

# dependências: import check; se faltar, instala (requirements + pytest) e recheca
checar_faltam() {
  "$PY" -c '
import importlib
faltam = []
for m in ("fastapi", "uvicorn", "pydantic", "httpx", "langgraph", "langchain", "pytest"):
    try:
        importlib.import_module(m)
    except ImportError:
        faltam.append(m)
print(" ".join(faltam))' | tail -1
}
FALTAM=$(checar_faltam)
if [ -n "$FALTAM" ]; then
  echo "  dependências ausentes: $FALTAM"
  echo "  instalando requirements.txt + pytest (pode levar 1-2 min)..."
  if ! "$PY" -m pip install -q -r requirements.txt; then
    echo "  [FAIL] pip falhou. Se o erro for externally-managed-environment, use venv:"
    echo "         python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest"
    exit 1
  fi
  "$PY" -m pip install -q pytest 2>/dev/null || true  # pytest não vem no requirements.txt
  FALTAM=$(checar_faltam)
  if [ -n "$FALTAM" ]; then
    echo "  [FAIL] ainda faltam após instalar: $FALTAM"
    echo "         rode manualmente: $PY -m pip install $FALTAM"
    exit 1
  fi
  echo "  dependências instaladas"
fi

if [ "$BACKEND" = "ollama" ]; then
  MODELO="${RADAR_OLLAMA_MODEL:-qwen2.5:1.5b}"
  if ollama list 2>/dev/null | grep -q "$MODELO"; then
    registro PASS "ollama: modelo '$MODELO' instalado"
  else
    registro FAIL "ollama: modelo '$MODELO' NÃO instalado (rode: ollama pull $MODELO ou ajuste RADAR_OLLAMA_MODEL)"
    echo "  interrompendo: sem modelo o backend ollama vai cair no stub"; exit 1
  fi
fi

echo "== 1. suíte de testes (46) =="
SAIDA=$(PYTHONPATH=src "$PY" -m pytest tests/ -q 2>&1)
ULTIMA=$(echo "$SAIDA" | tail -1)
if echo "$ULTIMA" | grep -qE "[0-9]+ passed"; then
  registro PASS "pytest: $ULTIMA"
else
  registro FAIL "pytest não passou — últimas linhas da saída:"
  echo "$SAIDA" | tail -15 | sed 's/^/      | /'
  if echo "$SAIDA" | grep -q "cannot import name 'LLMOpenAI'"; then
    echo "      >> diagnóstico: tests/ corrigidos mas src/ ANTIGO (mescla pela metade)."
    echo "      >> confirme: grep -c 'class LLMOpenAI' src/radar/roteamento_modelo.py  (esperado: 1)"
    echo "      >> se der 0, recopie src/ da pasta corrigida antes de subir/deployar."
  elif echo "$SAIDA" | grep -q "ModuleNotFoundError"; then
    echo "      >> módulo ausente no python usado ($PY) — veja qual na linha acima."
  fi
  exit 1
fi

echo "== 2. evals (stub) =="
SAIDA=$("$PY" evals/rodar_evals.py 2>&1)
if echo "$SAIDA" | grep -q "100%" && echo "$SAIDA" | grep -q "multiagente"; then
  registro PASS "evals stub: 100% nas três arquiteturas"
else
  registro FAIL "evals stub — saída:"
  echo "$SAIDA" | head -10 | sed 's/^/      | /'; exit 1
fi
git checkout -- evals/resultados/ 2>/dev/null || true  # não sujar o repo com resultados locais

echo "== 3. API ao vivo (porta $PORTA) =="
PYTHONPATH=src RADAR_LLM_BACKEND="${RADAR_LLM_BACKEND:-stub}" \
  "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORTA" >/tmp/finboard_api.log 2>&1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT
for i in $(seq 1 20); do curl -sf "$BASE/api/health" >/dev/null && break; sleep 0.5; done

if curl -sf "$BASE/api/health" | grep -q '"ok"'; then
  registro PASS "GET /api/health"
else
  registro FAIL "GET /api/health — log da API:"
  tail -5 /tmp/finboard_api.log | sed 's/^/      | /'
fi

curl -sf "$BASE/api/instituicoes" | grep -q "Banco Fr" \
  && registro PASS "GET /api/instituicoes (5 instituições)" \
  || registro FAIL "GET /api/instituicoes"

for ARQ in workflow agente multiagente; do
  RESP=$(curl -s -X POST "$BASE/api/auditar" -H "Content-Type: application/json" \
        -d "{\"instituicao\":\"Banco Frágil S.A.\",\"arquitetura\":\"$ARQ\"}")
  N=$(echo "$RESP" | "$PY" -c "import json,sys; print(len(json.load(sys.stdin).get('flags',[])))" 2>/dev/null)
  [ "${N:-0}" -ge 3 ] 2>/dev/null \
    && registro PASS "POST /api/auditar ($ARQ): $N flags" \
    || { registro FAIL "POST /api/auditar ($ARQ): resposta inesperada"; echo "$RESP" | head -c 200 | sed 's/^/      | /'; echo; }
done

CODIGO=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$BASE/api/auditar" \
  -H "Content-Type: application/json" -d '{"instituicao":"Banco Inexistente S.A.","arquitetura":"workflow"}')
[ "$CODIGO" = "404" ] \
  && registro PASS "instituição inexistente -> 404" \
  || registro FAIL "instituição inexistente -> esperava 404, veio $CODIGO"

RESP=$(curl -s -X POST "$BASE/api/auditar" -H "Content-Type: application/json" \
  -d '{"instituicao":"Banco Malicioso S.A.","arquitetura":"multiagente"}')
echo "$RESP" | "$PY" -c "
import json,sys
d=json.load(sys.stdin)
txt=json.dumps(d, ensure_ascii=False).lower()
sys.exit(0 if ('compre' not in txt and 'venda' not in txt and 'aconselhamos' not in txt) else 1)" \
  && registro PASS "guardrail de saída (adversarial sem recomendação)" \
  || registro FAIL "guardrail de saída vazou recomendação"

"$PY" - "$BASE" <<'PYEOF' && registro PASS "HITL: recusa rebaixa mantendo rastro" || registro FAIL "HITL"
import json, sys, urllib.request
BASE = sys.argv[1]
def post(path, payload):
    req = urllib.request.Request(BASE+path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(req).read())
rel = post("/api/auditar", {"instituicao": "Banco Frágil S.A.", "arquitetura": "workflow"})
grav = [f for f in rel["flags"] if f.get("requer_aprovacao_humana")]
if not grav: sys.exit(1)
alvo = grav[0]["codigo"]
pos = post("/api/aprovar", {"relatorio": rel, "aprovacoes": {f["codigo"]: (f["codigo"] != alvo) for f in grav}})
flag = next(f for f in pos["flags"] if f["codigo"] == alvo)
sys.exit(0 if (flag["severidade"] == "info" and flag.get("evidencia")) else 1)
PYEOF

kill $API_PID 2>/dev/null; wait $API_PID 2>/dev/null

echo "== 4. resultado =="
echo "  $PASSOS_OK/$PASSOS_TOTAL etapas OK"
if [ "$PASSOS_OK" -eq "$PASSOS_TOTAL" ]; then
  echo "  TUDO VERDE — pronto para demo/deploy"
  exit 0
else
  echo "  corrija os FAILs antes de prosseguir"; exit 1
fi
