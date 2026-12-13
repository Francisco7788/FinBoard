# Radar de Balanços — comandos de conveniência

.PHONY: install test evals evals-real demo serve diagrams clean

install:          ## instala dependências
	pip install -r requirements.txt

test:             ## roda os testes (offline, qualquer máquina)
	python -m pytest tests/ -q

evals:            ## evals comparativos com stub (rápido, reprodutível)
	python evals/rodar_evals.py

evals-real:       ## evals com Qwen local (precisa de `ollama serve`)
	RADAR_LLM_BACKEND=ollama python evals/rodar_evals.py --real

serve:            ## sobe a API + interface em :8000
	PYTHONPATH=src uvicorn app.main:app --host 0.0.0.0 --port 8000

diagrams:         ## regera os diagramas em docs/
	python scripts/desenhar_grafos.py

clean:            ## limpa caches
	rm -rf .pytest_cache **/__pycache__ src/radar/__pycache__ src/radar/arquiteturas/__pycache__
