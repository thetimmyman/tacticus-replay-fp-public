PY := .venv/bin/python
# Prefer a native Godot; otherwise the Flathub app. Inside a Flatpak-packaged
# editor the `flatpak` binary itself is only reachable via flatpak-spawn --host.
GODOT ?= $(shell \
	if command -v godot >/dev/null 2>&1; then echo godot; \
	elif command -v godot4 >/dev/null 2>&1; then echo godot4; \
	elif command -v flatpak-spawn >/dev/null 2>&1; then \
		echo "flatpak-spawn --host flatpak run --filesystem=home org.godotengine.Godot"; \
	else echo "flatpak run --filesystem=home org.godotengine.Godot"; fi)
PIP := .venv/bin/pip

.PHONY: help setup test test-all timeline corpus models bundle play godot-check clean

help:
	@echo "setup     create .venv and install the package + engine deps"
	@echo "test      pure tests only (no engine, no replay corpus)"
	@echo "test-all  everything; integration skips if inputs are missing"
	@echo "timeline  REPLAY=<path>  reduce one replay to out/*.timeline.json"
	@echo "corpus    summarise every replay in the corpus"
	@echo "models    extract unit models from the game build (slow, once)"
	@echo "bundle    TIMELINE=<path>  bake one replay to godot/data/bundle.json"
	@echo "bundles   bake EVERY replay + the catalog (Tab switches them in-game)"
	@echo "play      bake and walk the battlefield; TIMELINE=<path> for just one"
	@echo "godot-check  headless import + parse check"

setup:
	python3 -m venv .venv
	$(PIP) install -q -e '.[dev,extract]' pyyaml jsonschema

test:
	$(PY) -m pytest tests/test_hexmap.py tests/test_timeline.py

test-all:
	$(PY) -m pytest

timeline:
	@test -n "$(REPLAY)" || (echo "usage: make timeline REPLAY=/path/to/REPLAY.txt" && exit 2)
	$(PY) -m replay_fp.cli build "$(REPLAY)"

corpus:
	$(PY) -m replay_fp.cli ingest \
		"$${TACTICUS_REPLAY_CORPUS:-$$HOME/replays}"

# Reads the game build once and caches every mesh, so `bundle` stays instant.
# Incremental: re-run after ingesting new replays; add FORCE=1 to re-extract.
models:
	$(PY) -m replay_fp.cli models $(if $(FORCE),--force,)

bundle:
	@test -n "$(TIMELINE)" || (echo "usage: make bundle TIMELINE=out/REPLAY11.timeline.json" && exit 2)
	$(PY) -m replay_fp.cli export "$(TIMELINE)" -o godot/data/bundle.json

# Every replay, plus the catalog the in-game selector reads.
bundles:
	$(PY) -m replay_fp.cli export-all $(if $(DEFAULT),--default $(DEFAULT),)

# `make play` opens the whole corpus; Tab switches fights in-game. Pass
# TIMELINE=... to bake and open one specific replay instead.
play:
ifdef TIMELINE
	$(MAKE) bundle TIMELINE="$(TIMELINE)"
else
	$(MAKE) bundles
endif
	$(GODOT) --path godot

# `--quit` alone proves almost nothing: it never instantiates the main scene,
# so it exits 0 with a main script that cannot even parse. Compile every script.
godot-check:
	$(GODOT) --headless --path godot --script res://tools/parse_check.gd
	$(GODOT) --headless --path godot --script res://tools/effects_check.gd
	$(GODOT) --headless --path godot --quit

clean:
	rm -rf out .pytest_cache **/__pycache__
