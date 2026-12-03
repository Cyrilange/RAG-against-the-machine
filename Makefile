.DEFAULT_GOAL := setup

.PHONY: setup help install run debug clean lint lint-strict correction

DATASETS ?= data/datasets
CORPUS ?= data/raw
MOULINETTE ?= ./moulinette-ubuntu
CORRECTION_OUT ?= data/output/correction
CORRECTION_INDEX ?= data/processed/correction.sqlite3
SEMANTIC_INDEX ?= data/processed/semantic.sqlite3
QUESTION ?= What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?
PORT ?= 8000
SEARCH_DIR = $(CORRECTION_OUT)/search_results/UnansweredQuestions
ANSWER_DIR = $(CORRECTION_OUT)/search_results_and_answer/UnansweredQuestions
DEMO_DIR = $(CORRECTION_OUT)/bonus
MODEL ?= Qwen/Qwen3-0.6B
GENERATION ?= 1
LINT = uv run flake8 . && uv run mypy . --warn-return-any \
	--warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs \
	--check-untyped-defs

ifneq ($(wildcard data/processed/huggingface/hub/models--*),)
ifeq ($(wildcard $(HF_HOME)/hub),)
export HF_HOME := $(abspath data/processed/huggingface)
endif
endif

setup: install

setup help:
	@printf '\nAvailable commands\n\n'
	@printf '  %-20s %s\n' \
		'make' 'Install dependencies and show this list.' \
		'make help' 'Show this list.' \
		'make install' 'Install dependencies with uv.' \
		'make run' 'Run the CLI. Pass arguments via ARGS.' \
		'make debug' 'Run the CLI in pdb. Pass arguments via ARGS.' \
		'make clean' 'Remove generated Python caches.' \
		'make lint' 'Run Flake8 and mypy.' \
		'make lint-strict' 'Run Flake8 and mypy in strict mode.' \
		'make correction' 'Run the public evaluation and Qwen answer batch.' \
		'make test-doctest' 'Run the regression doctests. See README.md for all test targets.'
	@printf "\nExample: make run ARGS='index --max_chunk_size 1200'\n"

install:
	uv sync

run:
	@PAGER=cat uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src -depth -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf -- .mypy_cache .pytest_cache

lint:
	$(LINT)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

.PHONY: test-doctest test-index test-search test-search-docs test-search-code \
	test-evaluate-docs test-evaluate-code test-moulinette-docs test-moulinette-code \
	test-answer test-answer-docs test-performance test-semantic-index test-semantic \
	test-hybrid test-incremental test-cache serve-local test-api-search \
	test-api-answer test-api-invalid test-edge-cases

correction:
	@case "$(GENERATION)" in 0|1) ;; *) echo 'GENERATION must be 0 or 1.' >&2; exit 1 ;; esac
	@$(MAKE) --no-print-directory -j1 lint test-doctest test-index \
		test-search-docs test-moulinette-docs test-search-code test-moulinette-code \
		$(if $(filter 1,$(GENERATION)),test-answer-docs)
	@echo "Results and logs: $(CORRECTION_OUT)"

test-doctest:
	uv run python -m doctest README.md

test-index:
	@mkdir -p "$(CORRECTION_OUT)"
	@/usr/bin/time -f '%e' -o "$(CORRECTION_OUT)/index.seconds" \
		uv run python -m src index --max_chunk_size 2000 --corpus_path "$(CORPUS)" \
		--index_path "$(CORRECTION_INDEX)" >"$(CORRECTION_OUT)/index.log" 2>&1 \
		|| { cat "$(CORRECTION_OUT)/index.log"; exit 1; }
	@tail -n 1 "$(CORRECTION_OUT)/index.log"
	@awk '{ printf "Index build: %s s\n", $$1; if ($$1 > 300) exit 1 }' "$(CORRECTION_OUT)/index.seconds"

test-search:
	uv run python -m src search "$(QUESTION)" --k 5 \
		--index_path "$(CORRECTION_INDEX)" --save_path "$(CORRECTION_OUT)/search.json"

test-search-docs test-search-code:
	@mkdir -p "$(CORRECTION_OUT)"
	@set -eu; scope="$(@:test-search-%=%)"; log="$(CORRECTION_OUT)/$$scope.search.log"; \
		uv run python -m src search_dataset \
			--dataset_path "$(DATASETS)/UnansweredQuestions/dataset_$${scope}_public.json" \
			--index_path "$(CORRECTION_INDEX)" --k 10 --save_directory "$(SEARCH_DIR)" \
			>"$$log" 2>&1 || { cat "$$log"; exit 1; }; tail -n 1 "$$log"

test-evaluate-docs test-evaluate-code:
	uv run python -m src evaluate --k 5 \
		--student_search_results_path "$(SEARCH_DIR)/dataset_$(@:test-evaluate-%=%)_public.json" \
		--dataset_path "$(DATASETS)/AnsweredQuestions/dataset_$(@:test-evaluate-%=%)_public.json"

test-moulinette-docs test-moulinette-code:
	@set -eu; scope="$(@:test-moulinette-%=%)"; file="dataset_$${scope}_public.json"; \
		log="$(CORRECTION_OUT)/$$scope.moulinette.log"; \
		"$(MOULINETTE)" evaluate_student_search_results \
			"$(SEARCH_DIR)/$$file" "$(DATASETS)/AnsweredQuestions/$$file" \
			--k 10 --max_context_length 2000 >"$$log" 2>&1 \
			|| { cat "$$log"; exit 1; }; \
		minimum=0.80; [ "$$scope" != code ] || minimum=0.50; \
		awk -v minimum="$$minimum" -v scope="$$scope" '\
			/Student data is valid: True/ { valid = 1 } \
			/Recall@5:/ { \
				for (i = 1; i < NF; i++) \
					if ($$i == "Recall@5:") { recall = $$(i + 1); found = 1 } \
			} \
			END { \
				if (!valid || !found || (recall + 0) < minimum) exit 1; \
				printf "%s Recall@5: %.1f%%\n", scope, 100 * recall; \
			}' "$$log" || { cat "$$log"; exit 1; }

test-answer:
	uv run python -m src answer "$(QUESTION)" --k 5 --model_name "$(MODEL)" \
		--index_path "$(CORRECTION_INDEX)" --save_path "$(CORRECTION_OUT)/answer.json"

test-answer-docs:
	@mkdir -p "$(CORRECTION_OUT)"
	@echo 'Qwen: generating documentation answers'
	@uv run python -m src answer_dataset --model_name "$(MODEL)" \
		--student_search_results_path "$(SEARCH_DIR)/dataset_docs_public.json" \
		--save_directory "$(ANSWER_DIR)" >"$(CORRECTION_OUT)/generation.log" 2>&1 \
		|| { cat "$(CORRECTION_OUT)/generation.log"; exit 1; }
	@echo "Answers: $(ANSWER_DIR)/dataset_docs_public.json"

test-performance:
	@mkdir -p "$(CORRECTION_OUT)"
	@printf '%s\n' 'import json, sys' 'from pathlib import Path' \
		'root, output = map(Path, sys.argv[1:])' \
		'rows = []' 'for scope in ("docs", "code"):' \
		'    data = root / f"dataset_{scope}_public.json"' \
		'    rows.extend(json.loads(data.read_bytes())["rag_questions"])' \
		'assert len(rows) == 199, "Expected the full public datasets"' \
		'output.write_text(json.dumps({"rag_questions": rows + [rows[0]]}))' \
		| uv run python - "$(DATASETS)/UnansweredQuestions" "$(CORRECTION_OUT)/timing.json"
	@/usr/bin/time -f '%e %M' -o "$(CORRECTION_OUT)/timing.seconds" \
		uv run python -m src search_dataset --dataset_path "$(CORRECTION_OUT)/timing.json" \
			--index_path "$(CORRECTION_INDEX)" --k 10 --save_directory "$(CORRECTION_OUT)/timing" \
			>"$(CORRECTION_OUT)/timing.log" 2>&1 \
			|| { cat "$(CORRECTION_OUT)/timing.log"; exit 1; }
	@awk '{ printf "Search on 200 questions: %s s, peak RSS: %s KiB\n", $$1, $$2; \
	        if ($$1 > 90) exit 1 }' "$(CORRECTION_OUT)/timing.seconds"

test-edge-cases:
	@uv run python -m src search '!!!' --k 5 --index_path "$(CORRECTION_INDEX)" \
		--save_path "$(CORRECTION_OUT)/empty-search.json" >/dev/null
	@uv run python -m src answer '' --k 0 --index_path "$(CORRECTION_INDEX)" \
		--save_path "$(CORRECTION_OUT)/empty-answer.json" >/dev/null 2>&1
	@grep -Fq '"retrieved_sources": []' "$(CORRECTION_OUT)/empty-search.json"
	@grep -Fq 'I could not find the answer in the retrieved excerpts.' "$(CORRECTION_OUT)/empty-answer.json"
	@echo 'Empty search and no-evidence answer passed'

test-semantic-index:
	uv run python -m src index --semantic --corpus_path "$(CORPUS)" --index_path "$(SEMANTIC_INDEX)"

test-semantic test-hybrid:
	uv run python -m src search "$(QUESTION)" --k 5 --mode "$(@:test-%=%)" \
		--index_path "$(SEMANTIC_INDEX)" --save_path "$(DEMO_DIR)/$(@:test-%=%).json"

test-incremental:
	@set -eu; mkdir -p "$(DEMO_DIR)"; folder=$$(mktemp -d "$(DEMO_DIR)/incremental.XXXXXX"); \
		mkdir "$$folder/corpus"; \
		printf 'Original text\n' >"$$folder/corpus/changed.txt"; \
		printf 'Unchanged text\n' >"$$folder/corpus/stable.txt"; \
		uv run python -m src index --incremental --corpus_path "$$folder/corpus" \
			--index_path "$$folder/index.sqlite3"; \
		printf 'Edited text\n' >"$$folder/corpus/changed.txt"; \
		uv run python -m src index --incremental --corpus_path "$$folder/corpus" \
			--index_path "$$folder/index.sqlite3" >"$$folder/update.log" 2>&1 \
			|| { cat "$$folder/update.log"; exit 1; }; \
		grep -F 'Files added: 0, updated: 1, removed: 0' "$$folder/update.log"

test-cache:
	@set -eu; mkdir -p "$(DEMO_DIR)"; folder=$$(mktemp -d "$(DEMO_DIR)/cache.XXXXXX"); \
		for run in cold warm; do \
			/usr/bin/time -f "$$run cache: %e s" uv run python -m src search_dataset \
				--dataset_path "$(DATASETS)/UnansweredQuestions/dataset_docs_public.json" \
				--index_path "$(CORRECTION_INDEX)" --k 10 --cache_path "$$folder/cache.sqlite3" \
				--save_directory "$$folder/$$run" 2>"$$folder/$$run.log" \
				|| { cat "$$folder/$$run.log"; exit 1; }; tail -n 1 "$$folder/$$run.log"; \
		done; cmp "$$folder/cold/dataset_docs_public.json" "$$folder/warm/dataset_docs_public.json"

serve-local:
	uv run python -m src serve --port "$(PORT)" --model_name "$(MODEL)" \
		--index_path "$(CORRECTION_INDEX)"

test-api-search test-api-answer:
	curl -fsS -H 'Content-Type: application/json' \
		-d '{"question":"What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?","k":5}' \
		"http://127.0.0.1:$(PORT)/$(@:test-api-%=%)"

test-api-invalid:
	@test "$$(curl -sS -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
		-d '{"question":"LoRA","k":-1}' "http://127.0.0.1:$(PORT)/search")" = 400
	@echo 'Invalid request rejected with HTTP 400'
