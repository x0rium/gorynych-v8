CC      := clang
CXX     := clang++
CFLAGS  := -O3 -mcpu=native -Wall -Wextra -Iinclude
LDFLAGS := -lm
BUILD   := build
DATA    := data

.PHONY: all data verify bench reasoning metal clean

all: data verify bench reasoning

$(BUILD):
	mkdir -p $(BUILD)

data:
	python3 scripts/gen_data.py

$(BUILD)/bench_hydra: harness/verify_and_train.c blocks/hydra_uma_v2.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/verify_and_train.c blocks/hydra_uma_v2.c $(LDFLAGS) -o $@

$(BUILD)/bench_transformer: harness/verify_and_train.c blocks/baseline_transformer.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/verify_and_train.c blocks/baseline_transformer.c $(LDFLAGS) -o $@

$(BUILD)/reason_hydra: harness/looped_reasoning.c blocks/hydra_uma_v2.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/looped_reasoning.c blocks/hydra_uma_v2.c $(LDFLAGS) -o $@

$(BUILD)/reason_transformer: harness/looped_reasoning.c blocks/baseline_transformer.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/looped_reasoning.c blocks/baseline_transformer.c $(LDFLAGS) -o $@

$(BUILD)/metal_uma_bench: harness/metal_uma_bench.mm | $(BUILD)
	$(CXX) -O3 -mcpu=native -fobjc-arc -framework Metal -framework Foundation $< -o $@

verify: $(BUILD)/bench_hydra $(BUILD)/bench_transformer data
	./$(BUILD)/bench_transformer $(DATA)/code_corpus.txt 20
	./$(BUILD)/bench_hydra $(DATA)/code_corpus.txt 20

bench: $(BUILD)/bench_hydra $(BUILD)/bench_transformer data
	@echo "=== 600-Step Code Modeling Showdown (Transformer vs HYDRA-UMA v2) ==="
	./$(BUILD)/bench_transformer $(DATA)/code_corpus.txt 600
	./$(BUILD)/bench_hydra $(DATA)/code_corpus.txt 600

reasoning: $(BUILD)/reason_hydra $(BUILD)/reason_transformer data
	@echo "=== Multi-Hop Latent Reasoning Benchmark (Huginn/Ouro Sandwich, K=1,2) ==="
	./$(BUILD)/reason_transformer $(DATA)/reasoning_corpus.txt 1 500
	./$(BUILD)/reason_transformer $(DATA)/reasoning_corpus.txt 2 500
	./$(BUILD)/reason_hydra $(DATA)/reasoning_corpus.txt 1 500
	./$(BUILD)/reason_hydra $(DATA)/reasoning_corpus.txt 2 500

metal: $(BUILD)/metal_uma_bench
	./$(BUILD)/metal_uma_bench

clean:
	rm -rf $(BUILD)
