"""Motor determinístico de indicadores e red flags.

Toda a aritmética do projeto passa por aqui — nenhum agente calcula número
na mão (o LLM pode errar contas; a disciplina exige precisão numérica).
As mesmas métricas alimentam as três arquiteturas, garantindo comparação
justa (mesmas ferramentas, mesmos casos de teste).
"""

from __future__ import annotations

import math

from radar.modelos import (
    Institucionalidade,
    Metricas,
    RedFlag,
    SerieAnual,
    Severidade,
)

# Parâmetros regulatórios / de mercado (documentados no README):
BASILEIA_MIN_REGULATORIO = 11.0   # mínimo do BCB para bancos (Res. 4.955/2021); Basel III piso 8%
BASILEIA_MARGEM_SEGURANCA = 13.0  # referência de conforto de mercado
COBERTURA_ADEQUADA = 100.0        # cobertura de capital >= 100% do NPL


def calcular_metricas(series: list[SerieAnual]) -> Metricas:
    """Calcula as métricas agregadas a partir das séries anuais de uma instituição."""

    def achar(nome: str) -> SerieAnual | None:
        for serie in series:
            if serie.indicador == nome:
                return serie
        return None

    basiléia = achar("indice_basileia")
    cobertura = achar("cobertura")
    lucro = achar("lucro_liquido")

    m = Metricas()

    if basiléia is not None and basiléia.valores:
        ultimo = basiléia.serie_ordenada()[-1]
        m.basileia_ultimo = ultimo[1]
        m.basileia_min5 = min(basiléia.valores.values())
        serie = basiléia.serie_ordenada()
        m.variacao_basileia_5a = round(serie[-1][1] - serie[0][1], 2)

    if cobertura is not None and cobertura.valores:
        m.cobertura_ultimo = cobertura.serie_ordenada()[-1][1]

    if lucro is not None and lucro.valores:
        serie = lucro.serie_ordenada()
        m.lucro_tmedio = round(sum(v for _, v in serie) / len(serie), 2)
        m.anos_prejuizo = sum(1 for _, v in serie if v < 0)
        # CAGR: do primeiro ao último ano; primeiro > 0 para a fórmula ser válida
        anos = serie[-1][0], serie[0][0]
        n = int(anos[0]) - int(anos[1])
        if n > 0 and serie[0][1] > 0 and serie[-1][1] > 0:
            m.lucro_cagr = round(((serie[-1][1] / serie[0][1]) ** (1 / n) - 1) * 100, 2)
        else:
            # CAGR indefinido (prejuízo em algum extremo da série)
            m.lucro_cagr = None

    return m


def _flag(
    codigo: str,
    titulo: str,
    descricao: str,
    evidencia: str,
    severidade: Severidade,
    fonte: Institucionalidade,
) -> RedFlag:
    return RedFlag(
        codigo=codigo,
        titulo=titulo,
        descricao=descricao,
        evidencia=evidencia,
        severidade=severidade,
        fonte=fonte,
        requer_aprovacao_humana=severidade in (Severidade.GRAVE, Severidade.CRITICA),
    )


def detectar_red_flags_deterministicas(
    metricas: Metricas, series: list[SerieAnual]
) -> list[RedFlag]:
    """Aplica as regras RF-01..RF-07 sobre as métricas calculadas.

    Essas regras são código puro (sem LLM): constituem a linha de base
    determinística que qualquer arquitetura deve reproduzir.
    """
    flags: list[RedFlag] = []

    def achar(nome: str) -> SerieAnual | None:
        for serie in series:
            if serie.indicador == nome:
                return serie
        return None

    basiléia = achar("indice_basileia")
    cobertura = achar("cobertura")
    lucro = achar("lucro_liquido")

    # RF-01: Basiléia abaixo do mínimo regulatório
    if metricas.basileia_ultimo is not None and metricas.basileia_ultimo < BASILEIA_MIN_REGULATORIO:
        flags.append(
            _flag(
                "RF-01",
                "Índice de Basiléia abaixo do mínimo regulatório",
                "O índice de capital da instituição está abaixo do mínimo de 11% exigido "
                "pelo Banco Central (Resolução 4.955/2021), indicando insuficiência de "
                "capital de nível 1 frente aos ativos ponderados pelo risco.",
                f"Basiléia mais recente: {metricas.basileia_ultimo}% (mínimo regulatório: 11%).",
                Severidade.CRITICA,
                Institucionalidade.BACEN_IFDATA,
            )
        )
    # RF-02: Basiléia em zona de desconforto
    elif (
        metricas.basileia_ultimo is not None
        and metricas.basileia_ultimo < BASILEIA_MARGEM_SEGURANCA
    ):
        flags.append(
            _flag(
                "RF-02",
                "Índice de Basiléia em zona de desconforto",
                "A instituição cumpre o mínimo regulatório, mas opera com folga pequena "
                "de capital frente à referência de conforto de mercado (13%).",
                f"Basiléia mais recente: {metricas.basileia_ultimo}% (referência de conforto: 13%).",
                Severidade.ATENCAO,
                Institucionalidade.BACEN_IFDATA,
            )
        )

    # RF-03: queda relevante da Basiléia no período
    if (
        metricas.variacao_basileia_5a is not None
        and metricas.variacao_basileia_5a <= -2.0
    ):
        flags.append(
            _flag(
                "RF-03",
                "Queda expressiva da Basiléia no quinquênio",
                "O índice caiu pelo menos 2 pontos percentuais entre o primeiro e o último "
                "ano da série, sinal de consumo de capital ou crescimento do RWA acima do patrimônio.",
                f"Variação da Basiléia no período: {metricas.variacao_basileia_5a} p.p.",
                Severidade.ATENCAO,
                Institucionalidade.BACEN_IFDATA,
            )
        )

    # RF-04: cobertura de capital insuficiente
    if metricas.cobertura_ultimo is not None and metricas.cobertura_ultimo < COBERTURA_ADEQUADA:
        flags.append(
            _flag(
                "RF-04",
                "Cobertura de capital inferior ao rombo contábil",
                "A cobertura de capital é menor que 100% do prejuízo acumulado (NPL), "
                "ou seja, as provisões existentes não cobrem integralmente os ativos problemáticos.",
                f"Cobertura mais recente: {metricas.cobertura_ultimo}%.",
                Severidade.GRAVE,
                Institucionalidade.BACEN_IFDATA,
            )
        )

    # RF-05: prejuízos recorrentes
    if metricas.anos_prejuizo >= 2:
        flags.append(
            _flag(
                "RF-05",
                "Prejuízos recorrentes na série",
                "A instituição registrou prejuízo líquido em dois anos ou mais da série "
                "analisada, o que pressiona capital e pode antecipar aumentos de capital "
                "diluitivos ou restruturação societária.",
                f"Anos com prejuízo: {metricas.anos_prejuizo} (lucro médio do período: "
                f"R$ {metricas.lucro_tmedio} mi).",
                Severidade.GRAVE,
                Institucionalidade.BACEN_IFDATA,
            )
        )

    # RF-06: inconsistência de série (buracos ou saltos) — sinal de dado suspeito
    if basiléia is not None:
        anos = sorted(int(a) for a in basiléia.valores)
        if anos and (anos[-1] - anos[0] + 1) != len(anos):
            flags.append(
                _flag(
                    "RF-06",
                    "Série histórica incompleta",
                    "A série de Basiléia tem anos faltando entre o primeiro e o último, "
                    "o que pode indicar não disponibilização de demonstrações em algum "
                    "período — por si só um sinal de alerta de transparência.",
                    f"Anos presentes: {sorted(basiléia.valores)}.",
                    Severidade.ATENCAO,
                    Institucionalidade.BACEN_IFDATA,
                )
            )

    # RF-07: lucro estável, mas cobertura caindo (possível manipulação de provisões)
    if (
        lucro is not None
        and cobertura is not None
        and metricas.lucro_tmedio is not None
        and metricas.lucro_tmedio > 0
        and len(cobertura.valores) >= 2
    ):
        serie = cobertura.serie_ordenada()
        queda_continua = all(serie[i + 1][1] < serie[i][1] for i in range(len(serie) - 1))
        if queda_continua and (serie[0][1] - serie[-1][1]) >= 10:
            flags.append(
                _flag(
                    "RF-07",
                    "Cobertura em queda contínua com lucro estável",
                    "O lucro permanece positivo enquanto a cobertura de capital cai de "
                    "forma contínua e expressiva — padrão que merece atenção, pois pode "
                    "indicar subdimensionamento de provisões para sustentar o resultado.",
                    f"Cobertura caiu de {serie[0][1]}% para {serie[-1][1]}% enquanto o "
                    f"lucro médio foi de R$ {metricas.lucro_tmedio} mi/ano.",
                    Severidade.GRAVE,
                    Institucionalidade.BACEN_IFDATA,
                )
            )

    return flags


def serie_resumo_textual(series: list[SerieAnual]) -> str:
    """Renderiza as séries como texto para entrar no contexto dos agentes."""
    linhas = []
    for serie in series:
        pares = ", ".join(f"{ano}: {valor}" for ano, valor in serie.serie_ordenada())
        linhas.append(
            f"- {serie.indicador} ({serie.unidade}, fonte {serie.fonte.value}): {pares}"
        )
    return "\n".join(linhas)
