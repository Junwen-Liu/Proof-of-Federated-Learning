# FLB-Chain reproduction targets. See REPRODUCE.md.
# Usage: make <target>   (run from the repository root)

PY  := .venv/bin/python
PIP := .venv/bin/pip
CUBLAS := CUBLAS_WORKSPACE_CONFIG=:4096:8

.PHONY: help env test smoke figures \
        e1 e1b e2 e3 e3f e4 e5 e8 cluster-analysis clean

help:
	@echo "FLB-Chain reproduction targets (see REPRODUCE.md):"
	@echo "  make env               create venv and install (CPU PyTorch)"
	@echo "  make test              run the 48-test suite (~30s, CPU)"
	@echo "  make smoke             quick E1..E8 + figures (~5 min)"
	@echo "  make figures           regenerate all figures from committed JSON"
	@echo "  make e1 e1b e2 e3 e3f e4 e5 e8   full experiments"
	@echo "  make cluster-analysis  re-derive E6/E7 from committed dumps (no cluster)"

env:
	python3 -m venv .venv
	$(PIP) install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -r pofl/requirements.txt
	$(PIP) install -e pofl/

test:
	cd pofl && ../$(PY) -m pytest tests -q

smoke:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e1_consensus.py --quick
	cd pofl && ../$(PY) experiments/e1b_lottery.py --quick
	cd pofl && ../$(PY) experiments/e5_scalability.py --quick
	cd pofl && $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --quick --dataset synthetic
	cd pofl && $(CUBLAS) ../$(PY) experiments/e3_ablations.py --quick
	cd pofl && $(CUBLAS) ../$(PY) experiments/e4_attacks.py --quick
	cd pofl && $(CUBLAS) ../$(PY) experiments/e8_resnet.py --quick
	$(MAKE) figures

figures:
	cd pofl && ../$(PY) experiments/plots.py

e1:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e1_consensus.py
e1b:
	cd pofl && ../$(PY) experiments/e1b_lottery.py
e2:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e2_fl_quality.py --dataset pathmnist --rounds 20 --seeds 3
e3:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e3_ablations.py --dataset pathmnist
e3f:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e3_ablations.py --dataset pathmnist --only f
e4:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e4_attacks.py
e5:
	cd pofl && ../$(PY) experiments/e5_scalability.py
e8:
	cd pofl && $(CUBLAS) ../$(PY) experiments/e8_resnet.py

cluster-analysis:
	cd pofl && ../$(PY) experiments/e7_faults_analyze.py
	cd pofl && ../$(PY) experiments/e6_cluster.py --role analyze --chains-dir chains_fault

clean:
	rm -rf pofl/results/figs pofl/**/__pycache__
