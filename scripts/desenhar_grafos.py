"""Gera os diagramas do projeto (padrão anvil_modeler: grafo desenhado no README).

Saídas em docs/:
- grafo_workflow.png  : grafo LangGraph real do workflow (draw_mermaid_png quando
                        possível; senão render manual com matplotlib)
- fluxo_multiagente.png : diagrama do blackboard emergente (não é um grafo
                        LangGraph: é coordenação emergente, então desenhamos
                        as threads + blackboard + claims)

    python scripts/desenhar_grafos.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def grafo_workflow() -> None:
    """Tenta o draw_mermaid_png do LangGraph; fallback para matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm

    fm.fontManager.addfont(
        "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"
    )
    fm.fontManager.addfont("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # tentativa 1: desenho nativo do LangGraph
    try:
        from langchain_core.runnables.graph import MermaidDrawMethod

        from radar.arquiteturas.workflow import WorkflowAuditoria
        from radar.dados import SnapshotProvider

        app = WorkflowAuditoria(SnapshotProvider(ROOT / "data" / "snapshot")).montar()
        png = app.get_graph().draw_mermaid_png(
            draw_method=MermaidDrawMethod.API,
        )
        if png and len(png) > 1000:
            (DOCS / "grafo_workflow.png").write_bytes(png)
            print("grafo_workflow.png via Mermaid API")
            return
    except Exception as exc:  # noqa: BLE001 - sem rede, cai no desenho local
        print(f"Mermaid API indisponível ({type(exc).__name__}), usando matplotlib")

    # tentativa 2: desenho local (offline)
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    ax.axis("off")

    nos = {
        "carregar": (0.08, 0.55),
        "quantitativa": (0.40, 0.82),
        "narrativa\n(LLM)": (0.40, 0.28),
        "síntese\n(LLM)": (0.68, 0.55),
        "hitl": (0.88, 0.55),
    }
    for nome, (x, y) in nos.items():
        cor = "#ffe9a8" if "LLM" in nome else "#a8d5ff"
        if nome == "hitl":
            cor = "#c8f7c5"
        caixa = plt.Rectangle((x - 0.07, y - 0.13), 0.14, 0.26, facecolor=cor,
                              edgecolor="#2a3550", zorder=2)
        ax.add_patch(caixa)
        ax.text(x, y, nome, ha="center", va="center", fontsize=10, zorder=3)

    arestas = [
        ("carregar", "quantitativa", "fan-out"),
        ("carregar", "narrativa\n(LLM)", ""),
        ("quantitativa", "síntese\n(LLM)", "fan-in"),
        ("narrativa\n(LLM)", "síntese\n(LLM)", ""),
    ]
    for a, b, rotulo in arestas:
        xa, ya = nos[a]
        xb, yb = nos[b]
        ax.annotate("", xy=(xb - 0.075, yb), xytext=(xa + 0.075, ya),
                    arrowprops=dict(arrowstyle="->", color="#2a3550", lw=1.4))
        if rotulo:
            ax.text((xa + xb) / 2, (ya + yb) / 2 + 0.07, rotulo, fontsize=8,
                    color="#666", ha="center")
    # arestas condicionais
    ax.annotate("", xy=(0.88 - 0.075, 0.55), xytext=(0.68 + 0.075, 0.55),
                arrowprops=dict(arrowstyle="->", color="#2a3550", lw=1.4,
                                linestyle="--"))
    ax.text(0.775, 0.62, "flags graves\n+ decisão?", fontsize=8, color="#666",
            ha="center")
    ax.annotate("", xy=(0.98, 0.55), xytext=(0.955, 0.55),
                arrowprops=dict(arrowstyle="->", color="#2a3550", lw=1.4))
    ax.text(0.5, 0.02,
            "Workflow de fluxo fixo (LangGraph): paralelização quantitativa ∥ narrativa, "
            "síntese e HITL condicional. Linha tracejada = aresta condicional.",
            ha="center", fontsize=9, color="#444")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    fig.savefig(DOCS / "grafo_workflow.png", dpi=150)
    plt.close(fig)
    print("grafo_workflow.png via matplotlib")


def fluxo_multiagente() -> None:
    """Diagrama do sistema emergente: agentes idênticos, blackboard no centro."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm

    fm.fontManager.addfont("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.axis("off")

    # blackboard no centro
    bb = plt.Rectangle((0.36, 0.36), 0.28, 0.28, facecolor="#a8d5ff",
                       edgecolor="#2a3550", lw=1.5, zorder=3)
    ax.add_patch(bb)
    ax.text(0.5, 0.54, "BLACKBOARD", ha="center", fontsize=11, weight="bold", zorder=4)
    ax.text(0.5, 0.46, "notas · flags · claims\n(estado compartilhado)", ha="center",
            fontsize=8, zorder=4)

    # agentes em volta (idênticos)
    agentes = {
        "Agente-1\nsolvencia": (0.15, 0.85),
        "Agente-2\nrentabilidade": (0.5, 0.9),
        "Agente-3\nqualidade_dados": (0.85, 0.85),
    }
    for nome, (x, y) in agentes.items():
        caixa = plt.Rectangle((x - 0.10, y - 0.09), 0.20, 0.18,
                               facecolor="#ffe9a8", edgecolor="#2a3550", zorder=3)
        ax.add_patch(caixa)
        ax.text(x, y, nome, ha="center", va="center", fontsize=9, zorder=4)
        # setas bidirecionais com o board (estigmergia)
        ax.annotate("", xy=(0.5, 0.64), xytext=(x, y - 0.10),
                     arrowprops=dict(arrowstyle="<->", color="#4f8cff", lw=1.3))
        ax.annotate("", xy=(0.5, 0.36), xytext=(x, y - 0.10),
                     arrowprops=dict(arrowstyle="<-", color="#4f8cff", lw=0.8,
                                     linestyle=":", alpha=0.5))

    # laço de decisão dentro de cada agente (autonomia)
    for nome, (x, y) in agentes.items():
        # caixinha do laço abaixo do agente
        ax.add_patch(plt.Rectangle((x - 0.13, y - 0.24), 0.26, 0.12,
                                   facecolor="#ffffff", edgecolor="#c98a4f",
                                   linestyle="--", zorder=3))
        ax.text(x, y - 0.18,
                "laço: ver board → decidir\n→ ferramenta (−1 crédito) / nota",
                ha="center", va="center", fontsize=6.5, color="#7a5230", zorder=4)
        ax.annotate("", xy=(x, y - 0.12), xytext=(x, y - 0.10),
                    arrowprops=dict(arrowstyle="->", color="#c98a4f", lw=1.0,
                                    linestyle="--"))

    # aspecto 4 sem agente (n=3 < 4 aspectos) e seta de especialização
    ax.add_patch(plt.Rectangle((0.80, 0.15), 0.20, 0.14, facecolor="#f0f0f0",
                              edgecolor="#999", linestyle="--", zorder=3))
    ax.text(0.90, 0.22, "narrativa\n(sem claim)", ha="center", fontsize=8,
            va="center", color="#666", zorder=4)

    ax.text(0.5, 0.02,
            "Coordenação emergente: agentes idênticos e autônomos em paralelo, sem supervisor.\n"
            "claim() reserva o aspecto (quebra de simetria); cada agente roda um laço de decisão "
            "(o modelo escolhe a próxima ação);\nas notas de um entram no prompt dos outros (estigmergia). "
            "Termina quando o agente publica o parecer (ou esgota os créditos).",
            ha="center", fontsize=8.5, color="#444")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    fig.savefig(DOCS / "fluxo_multiagente.png", dpi=150)
    plt.close(fig)
    print("fluxo_multiagente.png")


if __name__ == "__main__":
    grafo_workflow()
    fluxo_multiagente()
