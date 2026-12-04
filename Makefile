CC      := clang
CXX     := clang++
CFLAGS  := -O3 -mcpu=native -Wall -Wextra -Iinclude
LDFLAGS := -lm
BUILD   := build
DATA    := data

.PHONY: all data verify bench reasoning overwrite metal engine self-test clean

all: data verify bench reasoning overwrite engine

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

$(BUILD)/hydra-train: engine/hydra_train.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/hydra_train.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/hydra-gen: engine/hydra_gen.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/hydra_gen.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/showdown-4m: engine/showdown_4m.c engine/hydra_model.c engine/hydra_model.h engine/llama_model.c engine/llama_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/showdown_4m.c engine/hydra_model.c engine/llama_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/research-345: engine/research_345.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/research_345.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/research-abc: engine/research_abc.c engine/hydra_model.c engine/hydra_model.h engine/llama_model.c engine/llama_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/research_abc.c engine/hydra_model.c engine/llama_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/hydra-omega: engine/hydra_omega_bench.c engine/hydra_model.c engine/hydra_model.h engine/llama_model.c engine/llama_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/hydra_omega_bench.c engine/hydra_model.c engine/llama_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/test3-delta: engine/test3_delta.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/test3_delta.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/bench-solr: engine/bench_solr.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/bench_solr.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

$(BUILD)/bench-breakthrough: engine/bench_breakthrough.c engine/hydra_model.c engine/hydra_model.h | $(BUILD)
	$(CC) $(CFLAGS) -Iengine -DACCELERATE_NEW_LAPACK engine/bench_breakthrough.c engine/hydra_model.c -framework Accelerate $(LDFLAGS) -o $@

engine: $(BUILD)/hydra-train $(BUILD)/hydra-gen $(BUILD)/showdown-4m $(BUILD)/research-345 $(BUILD)/research-abc $(BUILD)/hydra-omega $(BUILD)/test3-delta $(BUILD)/bench-solr $(BUILD)/bench-breakthrough

self-test: $(BUILD)/showdown-4m
	./$(BUILD)/showdown-4m --self-test-only

clean:
	rm -rf $(BUILD)
