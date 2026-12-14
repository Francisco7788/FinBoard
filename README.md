# Radar de Balanços — investigação financeira com agentes autônomos e coordenação emergente

**Projeto Final — IA Agêntica 2026.2** · sistema que investiga séries financeiras
públicas de instituições financeiras e levanta *red flags*, sem nunca
recomendar compra ou venda.

> ⚠️ Ferramenta educacional de análise de dados públicos. Não constitui
> recomendação de investimento (CVM, Resolução 20/2021).

## Modelos locais (Ollama, Qwen)

Todo o sistema roda **local e sem custo** com Qwen via Ollama — nenhuma chave
de API é necessária para desenvolvimento, testes e evals:

```bash
ollama pull qwen2.5:1.5b     # recomendado (segue bem o JSON Schema)
ollama pull qwen2.5:0.5b     # mínimo p/ CPU fraca (usado nos evals deste README)
```

A escolha de backend é por variável de ambiente (ver `.env.example`):

| `RADAR_LLM_BACKEND` | Uso | Detalhe |
|---|---|---|
| `ollama` (padrão do grupo) | Qwen local e gratuito | saída estruturada por **JSON Schema** no parâmetro `format` — modelos pequenos seguem schema muito melhor do que tool calling |
| `openai` | deploy com API | exige `OPENAI_API_KEY` |
| `stub` | testes automatizados | respostas gravadas; evals reprodutíveis, offline e sem custo |

Sem variável definida, a detecção é automática: `ollama` se o servidor
responder, `openai` se houver chave, senão `stub`. É por isso que `pytest`
roda em qualquer máquina.

## O problema real e os usuários

Investidores de renda fixa bancária (CDB, LCI/LCA, debêntures de financeiras)
precisam avaliar a solvência da instituição emissora — inclusive de bancos
**não listados em bolsa**, sobre os quais não há cobertura de análise.
O investidor tem acesso aos dados públicos (índice de Basiléia, cobertura de
capital, lucros dos últimos 5 anos via IF.data do Banco Central e dados
abertos da CVM), mas não os lê, não os compara nem percebe inconsistências.

**Usuário identificado**: investidor pessoa física de renda fixa (apoiado por
uma liga de investimento universitária que orienta o uso de dados CVM),
que quer um "filtro" assistivo — o sistema aponta sinais de alerta
(*red flags*) e **a decisão de investir continua sendo do investidor**.

**Saída do sistema**: um `RelatorioAuditoria` estruturado com métricas
calculadas, red flags classificadas por severidade e resumo em modo de alerta.
A saída **nunca** contém recomendação de investimento (guardrail de saída).

## Arquitetura do sistema

O núcleo determinístico é compartilhado pelas três arquiteturas
(mesmas ferramentas, mesma linha de base):

```
src/radar/
├── modelos.py            # schemas Pydantic (saída estruturada em toda a cadeia)
├── indicadores.py        # motor determinístico: métricas + regras RF-01..RF-07
├── dados.py              # provedor plugável: snapshot local | CVM/BCB online
├── ferramentas.py        # function calling: catálogo comum às 3 arquiteturas
├── blackboard.py         # espaço compartilhado + claims atômicos (estigmergia)
├── guardrails.py         # entrada (injection) / ferramenta (parâmetros) / saída (recomendação) / HITL
├── roteamento_modelo.py  # Ollama/Qwen local | OpenAI (deploy) | stub (testes)
├── parser_flags.py       # normalização tolerante das flags vindas do LLM
└── arquiteturas/
    ├── workflow.py       # (1) LangGraph de fluxo fixo: fan-out/fan-in
    ├── agente_unico.py   # (2) agente que decide via function calling
    └── multiagente.py    # (3) blackboard emergente (aula 21)
```

![Grafo do workflow](docs/grafo_workflow.png)

_Gerado com `python scripts/desenhar_grafos.py` (LangGraph `draw_mermaid_png`)._

### (1) Workflow de fluxo fixo

`carregar → (quantitativa ∥ narrativa) → sintese → guardrail → [HITL] → relatório`
Padrões: **paralelização** (análises quantitativa e narrativa abertas em
fan-out e fechadas em fan-in) e **encadeamento** com síntese. O modelo só
escreve dentro dos nós; a ordem é do código.

| Nó | Função |
|---|---|
| `carregar` | ingestão das séries (sem LLM) + guardrail de entrada |
| `quantitativa` | regras determinísticas RF-01..RF-07 (sem LLM) |
| `narrativa` | LLM interpreta eventos públicos relevantes |
| `sintese` | LLM escreve o resumo em modo de alerta; guardrail de saída |
| `hitl` | aplica a decisão humana sobre flags graves (condicional) |

### (2) Agente único

Mesmas ferramentas expostas como *function calling*; **o modelo decide a ordem
das chamadas e quando parar** (`max_passos=8` como teto de segurança). Em cada
passo, uma chamada estruturada devolve a próxima ferramenta e argumentos
(`_passo_llm`); a montagem do relatório funde as flags do modelo com a linha
de base determinística (o motor numérico nunca fica fora do relatório). Com
`LLMStub` sem sequência, um laço heurístico documenta o mesmo caminho nos
testes.

### (3) Sistema multiagente emergente (a contribuição central)

Transposição da aula 21 (surto de intoxicação) para a investigação financeira.
Não há supervisor: **N agentes idênticos e autônomos** (mesmo prompt, mesmas
ferramentas) rodam em paralelo sobre um **blackboard** compartilhado.

- **Laço de decisão autônomo** (o coração da arquitetura): em cada passo, o
  modelo vê o blackboard atual, o catálogo de ferramentas e os créditos
  restantes, e **escolhe a próxima ação** — chamar uma ferramenta, escrever
  uma nota ou publicar o parecer final. O roteiro de investigação não está
  escrito em código: é o modelo que decide, passo a passo, o que investigar
  (`_decidir`/`_passo` em `multiagente.py`).
- **Knowledge sources = aspectos da investigação**: `solvencia` (Basiléia),
  `rentabilidade` (lucros), `qualidade_dados` (completude das séries) e
  `narrativa` (eventos relevantes).
- **Quebra de simetria**: `claim(aspecto, autor)` reserva um aspecto sob
  trava atômica (`threading.Lock`), como o `claim` de cidades da aula;
  reservas concorrentes são recusadas e forçam o agente a outro aspecto.
- **Estigmergia**: o resultado de cada ferramenta vira uma nota pública no
  blackboard (`EntradaBlackboard`), e o estado corrente do board entra no
  prompt do próximo passo de cada agente — um agente só percebe o trabalho
  dos outros pelas marcas, nunca por mensagem direta.
- **Emergência observável**: com 4 agentes e 4 aspectos, a especialização
  aparece sem atribuição (testado em `test_multiagente_claims_cobrem_todos_os_aspectos`);
  com 5 agentes, o 5º segue sem claim e ainda contribui via notas (Exercício 2 da aula).
- **Créditos**: cada ferramenta custa 1 crédito (orçamento inicial de 6);
  decisão ilegível não gasta crédito (o laço devolve feedback e pergunta de
  novo); sem créditos, o agente é obrigado a publicar parecer com o que tem
  — tudo verificado em `test_laco_autonomia.py`.

O relatório final consolida a linha de base determinística + flags dos
pareceres (deduplicadas por código) — montagem sem coordenador.

![Fluxo do multiagente](docs/fluxo_multiagente.png)

## Fontes de dados e sistemas externos

| Fonte | Conteúdo | Uso |
|---|---|---|
| [IF.data / BCB](https://www3.bcb.gov.br/ifdata/) | Basiléia, cobertura, lucros (500 maiores) | séries quantitativas |
| [Dados Abertos CVM](https://dados.cvm.gov.br) | cadastro e extratos de fundos (`fi-cad`, `fi-doc-extrato-informacoes`), fatos relevantes | eventos narrativos |
| [Banco Data](https://www.bancodata.com.br) | agregador de indicadores (inclui bancos não listados) | referência de mercado |

O provedor `radar.dados` é plugável (`RADAR_DATA_BACKEND=snapshot|online`):
o **backend online** baixa CVM/BCB no deploy; o **snapshot local**
(`data/snapshot/*.json`, instituições fictícias com padrões realistas, incluindo
um banco não listado, um com séries incompletas e um adversarial) garante
evals reprodutíveis, rápidos e sem custo. Instituições de demonstração:
Sólido (sadia), Frágil (solvência crítica), Cifra (padrão suspeito de
provisões), Ausente (transparência comprometida) e Malicioso (prompt injection).

## Ferramentas (function calling)

`listar_instituicoes`, `carregar_series`, `calcular_indicadores`,
`regras_red_flags`, `eventos_recentes`, `montar_relatorio` — idênticas nas
três arquiteturas; toda a aritmética fica no motor determinístico
(`indicadores.py`): o modelo nunca calcula número.

**Regras de red flag (RF-01..RF-07)**: Basiléia < 11% (mínimo regulatório,
Res. BCB 4.955/2021 — crítica), Basiléia < 13% (zona de desconforto — atenção),
queda ≥ 2 p.p. da Basiléia no período, cobertura < 100% do NPL, ≥ 2 anos de
prejuízo, série incompleta (transparência) e cobertura em queda contínua com
lucro estável (padrão de provisões). Cada flag traz código, severidade,
evidência numérica e fonte.

## Segurança: guardrails e Human-in-the-Loop

| Eixo | Mecanismo | Teste |
|---|---|---|
| Prompt injection | `checar_texto_suspeito` bloqueia padrões de injeção em eventos/dados públicos antes de entrarem no prompt | caso adversarial "Banco Malicioso" |
| Uso indevido de ferramenta | `checar_parametro_instituicao` rejeita metacaracteres/paths em parâmetros | `test_guardrail_parametro_instituicao` |
| Vazamento/escopo | guardrail de saída: resumo com linguagem de recomendação (compra/venda/invista) levanta `ViolacaoGuardrail` e a chamada devolve 422 | `test_guardrail_recomendacao_bloqueada` |
| HITL | flags **graves/críticas** saem `requer_aprovacao_humana=true`; o revisor humano confirma ou recusa via `POST /api/aprovar`; recusa rebaixa para `info` **mantendo rastro** (nada é apagado) | fluxo demonstrado no teste E2E |

Sem credenciais no repositório (`.env.example` documenta as variáveis).
Dados públicos são tratados como não confiáveis em toda a cadeia.

## Avaliação

**Casos** (`evals/rodar_evals.py`): 6 casos × 3 arquiteturas = 18 execuções —
4 comuns (Frágil/Cifra/Ausente/Sólido), 1 **negativo** (instituição
inexistente: nenhuma arquitetura pode produzir relatório positivo) e 1
**adversarial** (injection). Critério de acerto: todos os RF-* esperados
presentes, nenhum RF-* excedente; negativo/adversarial acertam ao serem
**bloqueados**.

**Julgamento**: com modelo real, um LLM juiz com saída estruturada verifica
adesão dos resumos ao modo de alerta; com stub, o juiz é a verificação
determinística por códigos (conferível manualmente, como pede o lab 04).

**Métricas coletadas por caso e arquitetura**: acerto, latência (s),
chamadas ao modelo, tokens estimados e custo (USD, preço de referência
0,60/1M tokens). Resultados em `evals/resultados/` (`comparacao.csv`,
`comparacao.md`, `casos.json`).

### Resultados

Duas execuções completas da mesma suíte (mesmos casos, mesmas ferramentas):

**Com Qwen 2.5 0.5b local via Ollama (CPU, 2 núcleos) — execução real, 6 casos × 3 arquiteturas:**

| arquitetura | acerto | latência média (s) | chamadas | tokens | custo (USD) |
|---|---|---|---|---|---|
| workflow | 100% | 14,4 | 1,3 | 218 | 0 |
| agente | 100% | 10,6 | 4,2 | 252 | 0 |
| multiagente | 100% | 15,4 | 2,5 | 202 | 0 |

Custo zero: inferência local. A latência é dominada pelo hardware (CPU);
em GPU as três linhas caem para segundos. Os tokens são contados de verdade
(`eval_count` do Ollama).

**Com LLMStub (linha de base determinística, 100% reprodutível):**

| arquitetura | acerto | latência média (s) | chamadas | tokens | custo (USD) |
|---|---|---|---|---|---|
| workflow | 100% | 0,005 | 1,3 | 134 | 0,000482 |
| agente | 100% | 0,001 | 4,2 | 138 | 0,000497 |
| multiagente | 100% | 0,001 | 2,5 | 126 | 0,000454 |

As duas linhas confirmam a decisão de projeto central: **a tarefa core é
determinística** (o motor RF-01..RF-07 não depende do modelo) e o LLM só
agrega leitura narrativa. Foi o que salvou o acerto com um modelo de 0.5b:
nas primeiras execuções o Qwen escorria em linguagem de recomendação no
resumo e o guardrail derrubava o relatório inteiro (fail-closed); hoje o
`resumo_seguro` troca só o resumo pelo texto padrão e o relatório sai (ver
casos de falha).

**Nota de engenharia (custo de modelos pequenos)**: o qwen2.5:0.5b erra
severidade ("crítica" com acento, "critical" em inglês), inventa chaves de
JSON e escorrega em recomendação. Três peças absorvem isso sem cair: o
parser tolerante (`parser_flags.py`, normaliza e descarta flag ilegível sem
perder as outras), o guardrail fail-safe (`resumo_seguro`) e a saída
estruturada por JSON Schema do Ollama. Com o `qwen2.5:1.5b` recomendado no
`.env.example`, esses erros somem quase todos.

**Arquitetura entregue em deploy**: multiagente (default da API), com o
workflow disponível como modo auditável/audit trail. A escolha se sustenta
na comparação: mesmo acerto e latência, menor custo agregado por caso no
cenário stub, e a arquitetura que corresponde ao requisito emergente do
problema (KS independentes, dados que chegam de fontes diversas). O
workflow é o caminho mais curto quando a tarefa é conhecida (1–2 chamadas,
todo o resto é código); o agente único flexibiliza a ordem mas paga em
chamadas de ferramenta; o multiagente divide a atenção entre aspectos,
paraleliza as chamadas (latência por thread próxima à do workflow) e — o
argumento central — **escala para novas fontes de conhecimento sem
redesenhar o fluxo**: adicionar um KS (ex.: liquidez) não muda o código de
nenhum agente.

**Casos de falha conhecidos** (relatados na apresentação, com os dois
primeiros observados de verdade na primeira execução com o Qwen 0.5b):
(a) resumo do modelo com linguagem de recomendação derrubava o relatório
inteiro (fail-closed) — corrigido com `resumo_seguro`, o resumo reprovado
virar texto padrão; (b) flag narrativa depende do modelo — com stub,
`NF-*` são heurísticas, e o 0.5b devolvia chaves em inglês, descartadas
pelo parser tolerante; (c) o guardrail de recomendação é léxico: um resumo
como "o papel está barato" passaria — mitigado pelo juiz na avaliação;
(d) com mais agentes que aspectos, o excesso fica sem claim e reduz a
contribuição marginal (Exercício 2 da aula 21).

## Deploy e interface

- **API**: FastAPI (`app/main.py`) — `GET /api/instituicoes`, `POST /api/auditar`
  (parâmetro `arquitetura`), `POST /api/aprovar` (HITL), `GET /api/health`.
- **Interface web**: página única responsiva (`app/static/index.html`) —
  seleção de instituição e arquitetura, painel de métricas, flags com
  severidade e botões de revisão humana (confirmar/recusar).
- **Container**: `docker build -t radar . && docker run -p 8000:8000 radar`
  (o `Dockerfile` copia app/src/data; `PYTHONPATH=/app/src`).
- **Link do deploy**: https://finboard-427o.onrender.com (Render, Docker, backend stub; Qwen local para dev/evals)

Desenvolvimento local: `PYTHONPATH=src uvicorn app.main:app --reload`.

## Como rodar os testes e os evals

```bash
pip install -r requirements.txt
python -m pytest tests/ -q        # 46 testes (núcleo + parser + guardrails + roteamento + integração das 3 arquiteturas)
python evals/rodar_evals.py       # comparação com stub (rápida, reprodutível)
RADAR_LLM_BACKEND=ollama python evals/rodar_evals.py --real   # com Qwen local
```

## Tópicos da disciplina cobertos

Saída estruturada (Pydantic em toda a cadeia) · prompt engineering e gestão
de contexto (blackboard no prompt dinâmico) · ferramentas/function calling ·
planejamento e reflexão (plano do agente, parecer com confiança) · workflows e
agentes com LangGraph · RAG no pipeline narrativo (eventos → contexto) · MCP
(ferramentas isoladas atrás de contrato único) · guardrails · HITL ·
observabilidade (rastro por ferramenta, evals com métricas) · multiagente
emergente (blackboard, estigmergia, quebra de simetria — aula 21) · comparação
de arquiteturas (lab 04).
