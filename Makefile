# FLB-Chain reproduction targets. See REPRODUCE.md.
# Usage: make <target>   (run from the repository root)

PY            := .venv/bin/python
PIP           := .venv/bin/pip
CUBLAS        := CUBLAS_WORKSPACE_CONFIG=:4096:8
DEVICE        ?= cuda
OUT_RESULTS   ?= results/fresh
SMOKE_RESULTS ?= results/smoke

.PHONY: help env test smoke figures figures-fresh \
        e1 e1b e2 e2-all e3 e3f e4 e5 e8 cluster-analysis clean

help:
	@echo "FLB-Chain reproduction targets (see REPRODUCE.md):"
	@echo "  make env               create venv and install (CPU PyTorch)"
	@echo "  make test              run the 70-test suite (~108 s, CPU)"
	@echo "  make smoke             quick E1..E8 + quick figures in pofl/$(SMOKE_RESULTS) (~5 min)"
	@echo "  make figures           regenerate all 13 figures from the 17 locked JSONs"
	@echo "  make figures-fresh     plot freshly run pofl/$(OUT_RESULTS)/*.json -> $(OUT_RESULTS)/figs/"
	@echo "  make e1..e8, e2-all    full experiments into pofl/$(OUT_RESULTS) (DEVICE=$(DEVICE))"
	@echo "  make cluster-analysis  re-derive E6/E7 when offline cluster_logs/ dumps are mounted"

env:
	python3 -m venv .venv
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -r pofl/requirements.txt
	$(PIP) install -e pofl/

test:
	cd pofl && PYTHONPATH=src ../$(PY) -m pytest tests -q

smoke:
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) $(CUBLAS) ../$(PY) experiments/e1_consensus.py --quick --dataset synthetic
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) ../$(PY) experiments/e1b_lottery.py --quick --dataset synthetic
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) ../$(PY) experiments/e5_scalability.py --quick
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --quick --dataset synthetic
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) $(CUBLAS) ../$(PY) experiments/e3_ablations.py --quick
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) $(CUBLAS) ../$(PY) experiments/e4_attacks.py --quick
	cd pofl && POFL_RESULTS_DIR=$(SMOKE_RESULTS) $(CUBLAS) ../$(PY) experiments/e8_resnet.py --quick --synthetic
	cd pofl && ../$(PY) experiments/plots.py --quick --results-dir $(SMOKE_RESULTS) --out-dir $(SMOKE_RESULTS)/figs

figures:
	cd pofl && ../$(PY) experiments/plots.py

figures-fresh:
	cd pofl && ../$(PY) experiments/plots.py --results-dir $(OUT_RESULTS) --out-dir $(OUT_RESULTS)/figs

e1:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e1_consensus.py --device $(DEVICE) --dataset pathmnist
e1b:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) ../$(PY) experiments/e1b_lottery.py --device $(DEVICE) --dataset pathmnist
e2:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 5 --local-steps 50
e2-all:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 5 --local-steps 50
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset organamnist --rounds 20 --seeds 5 --local-steps 50
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset pathmnist --hospitals 8 --rounds 20 --seeds 5 --local-steps 50
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset pathmnist --model resnet18 --size 64 --rounds 20 --seeds 5 --local-steps 50
e3:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e3_ablations.py --dataset pathmnist --only a,c,d,e
e3f:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e3_ablations.py --dataset pathmnist --only f
e4:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e4_attacks.py --dataset pathmnist
e5:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) ../$(PY) experiments/e5_scalability.py
e8:
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) $(CUBLAS) ../$(PY) experiments/e8_resnet.py

cluster-analysis:
	@test -d pofl/results/l40_sprint/cluster_logs/e6 && test -d pofl/results/l40_sprint/cluster_logs/e7 || \
	  { echo "Offline cluster_logs/ not mounted; see REPRODUCE.md Section 5."; exit 1; }
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) ../$(PY) experiments/e6_cluster.py --role analyze --chains-dir results/l40_sprint/cluster_logs/e6/chains --events-dir results/l40_sprint/cluster_logs/e6/events --pubkeys-file results/l40_sprint/cluster_logs/e6/pubkeys.json --submits-file cluster_v2/runs/e6/submits.jsonl --expected-nodes workstation,spark-1,spark-2,spark-3 --output-name e6_cluster_real_fl
	cd pofl && POFL_RESULTS_DIR=$(OUT_RESULTS) ../$(PY) experiments/e7_faults_analyze.py --chains-dir results/l40_sprint/cluster_logs/e7/chains --events-dir results/l40_sprint/cluster_logs/e7/events --meta-json results/l40_sprint/cluster_logs/e7/e7_meta.json --pubkeys-file results/l40_sprint/cluster_logs/e7/pubkeys.json --expected-nodes workstation,spark-1,spark-2,spark-3 --output-name e7_faults_real_fl

clean:
	rm -rf pofl/results/figs pofl/**/__pycache__
