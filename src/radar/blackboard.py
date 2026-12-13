"""Blackboard: o espaço compartilhado que faz a coordenação emergente.

Implementa a aula 21 (Emergent Coordination) em um domínio novo:

- **Estigmergia**: cada agente escreve notas no blackboard; as notas dos outros
  entram no prompt da próxima chamada (via ``estado_para_prompt``), sem que
  haja mensagem direta entre agentes.
- **Quebra de simetria**: ``claim`` reserva um *knowledge source* (um dos
  aspectos da auditoria: solvência, rentabilidade, qualidade de dados,
  narrativa) para um agente, sob trava atômica; reservas conflitantes são
  recusadas e forçam o agente a escolher outro aspecto.
- **Créditos**: cada agente tem orçamento limitado de chamadas de ferramenta,
  como no notebook da disciplina.

O blackboard é a fonte da verdade do estado compartilhado e é serializável,
para caber no trace de observabilidade.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from radar.modelos import EntradaBlackboard


@dataclass
class Blackboard:
    """Espaço compartilhado de leitura/escrita por todos os agentes."""

    instituicao: str = ""
    entradas: list[EntradaBlackboard] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _claims: dict[str, str] = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------- escrever
    def escrever(self, entrada: EntradaBlackboard) -> None:
        """Acrescenta uma anotação atômica (threads não misturam linhas)."""
        with self._lock:
            self.entradas.append(entrada)

    def claim(self, aspecto: str, autor: str) -> tuple[bool, str]:
        """Reserva um aspecto da auditoria para um agente (quebra de simetria).

        Conferência e reserva acontecem dentro da mesma trava, então duas
        reservas concorrentes nunca se cruzam — igual ao ``claim`` da aula.
        """
        with self._lock:
            dono = self._claims.setdefault(aspecto, autor)
            if dono == autor:
                self.entradas.append(
                    EntradaBlackboard(
                        autor=autor,
                        tipo="claim",
                        conteudo=f"aspecto '{aspecto}' reservado por {autor}",
                    )
                )
                return True, f"'{aspecto}' reservado para você."
            return False, f"'{aspecto}' já reservado por {dono}."

    # ------------------------------------------------------------------ ler
    def claims(self) -> dict[str, str]:
        return dict(self._claims)

    def notas(self) -> list[EntradaBlackboard]:
        return [e for e in self.entradas if e.tipo in ("nota", "flag", "sintese")]

    def flags_registradas(self) -> list[EntradaBlackboard]:
        return [e for e in self.entradas if e.tipo == "flag"]

    def estado_para_prompt(self, autor: str | None = None, max_entradas: int = 12, max_caracteres: int = 220) -> str:
        """Renderiza o blackboard para caber no prompt da próxima chamada.

        A visão inclui as anotações (inclusive do próprio autor, que
        também precisa relembrar o que escreveu) e as reservas vigentes.
        O objetivo é o mesmo do ``dynamic_prompt`` do notebook: o agente
        percebe as marcas deixadas pelos outros entre suas próprias chamadas.

        Orçamento de prompt: mantém as ``max_entradas`` mais recentes (as
        antigas são conhecimento assimilado) e trunca cada nota em
        ``max_caracteres`` — resultados de ferramenta inteiros incham o
        prompt a cada passo do laço autônomo e estouram o tempo de
        inferência em CPU com modelos pequenos.
        """
        with self._lock:
            linhas = [f"=== Blackboard: {self.instituicao or '(sem tema)'} ==="]
            recentes = self.entradas[-max_entradas:]
            omitidas = len(self.entradas) - len(recentes)
            if omitidas:
                linhas.append(f"(... {omitidas} entrada(s) mais antiga(s) omitidas)")
            for entrada in recentes:
                texto = entrada.render()
                if len(texto) > max_caracteres:
                    texto = texto[:max_caracteres] + "…"
                linhas.append(texto)
            if self._claims:
                reservas = ", ".join(f"{k} -> {v}" for k, v in sorted(self._claims.items()))
                linhas.append(f"Reservas vigentes: {reservas}")
            if not self.entradas and not self._claims:
                linhas.append("(vazio)")
            return "\n".join(linhas)

    def reset(self, instituicao: str = "") -> None:
        with self._lock:
            self.instituicao = instituicao
            self.entradas.clear()
            self._claims.clear()
