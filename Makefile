# make experiment [CONFIG=...] | make videos BASE=<dir>/held_out HARNESS=<dir>/held_out OUT=<dir> | make test
CONFIG ?= experiments/libero10_clean50_to_pro_swap.json
PY ?= python

experiment:
	$(PY) -m roboarchitect experiment $(CONFIG)
videos:
	$(PY) -m roboarchitect videos --baseline $(BASE) --harness $(HARNESS) --out $(OUT)
test:
	$(PY) -m unittest discover -s tests

.PHONY: experiment videos test
