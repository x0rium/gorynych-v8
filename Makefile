CC      := clang
CXX     := clang++
CFLAGS  := -O3 -mcpu=native -Wall -Wextra -Iinclude
LDFLAGS := -lm
BUILD   := build
DATA    := data

.PHONY: all data verify bench reasoning overwrite metal clean

all: data verify bench reasoning overwrite

$(BUILD):
	mkdir -p $(BUILD)

data:
	python3 scripts/gen_data.py

$(BUILD)/bench_transformer: harness/verify_and_train.c blocks/baseline_transformer.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/verify_and_train.c blocks/baseline_transformer.c $(LDFLAGS) -o $@

$(BUILD)/bench_v2: harness/verify_and_train.c blocks/hydra_uma_v2.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/verify_and_train.c blocks/hydra_uma_v2.c $(LDFLAGS) -o $@

$(BUILD)/bench_v3: harness/verify_and_train.c blocks/hydra_uma_v3.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/verify_and_train.c blocks/hydra_uma_v3.c $(LDFLAGS) -o $@

$(BUILD)/reason_transformer: harness/looped_reasoning.c blocks/baseline_transformer.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/looped_reasoning.c blocks/baseline_transformer.c $(LDFLAGS) -o $@

$(BUILD)/reason_v2: harness/looped_reasoning.c blocks/hydra_uma_v2.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/looped_reasoning.c blocks/hydra_uma_v2.c $(LDFLAGS) -o $@

$(BUILD)/reason_v3: harness/looped_reasoning.c blocks/hydra_uma_v3.c include/hydra_block.h | $(BUILD)
	$(CC) $(CFLAGS) harness/looped_reasoning.c blocks/hydra_uma_v3.c $(LDFLAGS) -o $@

$(BUILD)/metal_uma_bench: harness/metal_uma_bench.mm | $(BUILD)
	$(CXX) -O3 -mcpu=native -fobjc-arc -framework Metal -framework Foundation $< -o $@

verify: $(BUILD)/bench_transformer $(BUILD)/bench_v2 $(BUILD)/bench_v3 data
	./$(BUILD)/bench_transformer $(DATA)/code_corpus.txt 20
	./$(BUILD)/bench_v2 $(DATA)/code_corpus.txt 20
	./$(BUILD)/bench_v3 $(DATA)/code_corpus.txt 20

bench: $(BUILD)/bench_transformer $(BUILD)/bench_v2 $(BUILD)/bench_v3 data
	@echo "=== 600-Step Code Modeling Showdown (Transformer vs v2 vs v3) ==="
	./$(BUILD)/bench_transformer $(DATA)/code_corpus.txt 600
	./$(BUILD)/bench_v2 $(DATA)/code_corpus.txt 600
	./$(BUILD)/bench_v3 $(DATA)/code_corpus.txt 600

reasoning: $(BUILD)/reason_transformer $(BUILD)/reason_v2 $(BUILD)/reason_v3 data
	@echo "=== Multi-Hop Latent Reasoning (Ouro Deep Supervision, K=1,2,4) ==="
	./$(BUILD)/reason_transformer $(DATA)/reasoning_corpus.txt 2 500 1
	./$(BUILD)/reason_v2 $(DATA)/reasoning_corpus.txt 2 500 1
	./$(BUILD)/reason_v3 $(DATA)/reasoning_corpus.txt 1 500 1
	./$(BUILD)/reason_v3 $(DATA)/reasoning_corpus.txt 2 500 1
	./$(BUILD)/reason_v3 $(DATA)/reasoning_corpus.txt 4 500 1

overwrite: $(BUILD)/reason_transformer $(BUILD)/reason_v2 $(BUILD)/reason_v3 data
	@echo "=== Variable-Overwrite State Tracking (Tests Gated Delta-Rule Erasure!) ==="
	./$(BUILD)/reason_transformer $(DATA)/overwrite_corpus.txt 2 500 1
	./$(BUILD)/reason_v2 $(DATA)/overwrite_corpus.txt 2 500 1
	./$(BUILD)/reason_v3 $(DATA)/overwrite_corpus.txt 2 500 1

metal: $(BUILD)/metal_uma_bench
	./$(BUILD)/metal_uma_bench

clean:
	rm -rf $(BUILD)
