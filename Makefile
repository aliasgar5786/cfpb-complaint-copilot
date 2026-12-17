.PHONY: install data kb test eval eval-claude gate demo mcp shadow

install:
	pip install -e ".[dev]"

data:            ## download the CFPB archive export and rebuild the 1,200-complaint sample + split
	python scripts/fetch_cfpb.py && python scripts/split_data.py

kb:              ## render policy PDFs from data/kb_src
	python scripts/build_kb.py

test:
	pytest -q

eval:            ## offline backend: triage + Q&A dev set with ablations + blind set + CI gate
	python -m evals.run_eval all
	python -m evals.run_eval qa --golden evals/blind_qa.jsonl
	python -m evals.verifier_eval
	python -m evals.score_preview
	python -m evals.adjudicate_report
	python -m evals.check_thresholds

eval-claude:     ## Claude backend (needs `ant auth login` or ANTHROPIC_API_KEY)
	python -m evals.run_eval triage --backend claude --k 3
	python -m evals.run_eval qa --backend claude --judge --no-ablations
	python -m evals.run_eval qa --backend claude --judge --no-ablations --golden evals/blind_qa.jsonl

gate:
	python -m evals.check_thresholds

demo:
	python -m copilot.cli --trace "Triage complaint 17494224: which teams should own it and what priority?"

mcp:             ## run the MCP server over stdio (add it to Claude Desktop / Claude Code)
	python -m copilot.mcp_server.server

shadow:          ## deployment kit: replay held-out complaints week by week and apply the pilot gates
	python -m deployment.shadow_mode

regs:            ## download CFPB regulations E, F, V, X, Z and cut them into paragraph chunks
	python scripts/fetch_regs.py

eval-regs:       ## hybrid search ablation + citation fault injection over the regulations (needs .[hybrid])
	python -m evals.regs.run_retrieval
	python -m evals.regs.citation_eval
	python -m evals.regs.report
