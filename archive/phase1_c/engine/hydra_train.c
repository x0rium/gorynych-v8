/*
 * hydra_train.c — Multi-Threaded AMX/Accelerate Trainer for Scaled HYDRA-UMA v2
 *
 * Parallelizes batch forward+backward across Apple Silicon cores via GCD
 * (dispatch_apply) while each sequence runs AMX cblas_sgemm + exact BPTT.
 *
 * Usage:
 *   hydra-train --self-test-only [--layers 4 --dim 256 --seq 256]
 *   hydra-train <corpus.txt> [--steps 300 --batch 4 --lr 2.5e-3 --out models/hydra_v2_4m.hydra]
 */
#include "hydra_model.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static uint8_t *load_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out_len = n;
    return buf;
}

static void ensure_parent_dir(const char *path) {
    const char *slash = strrchr(path, '/');
    if (!slash) return;
    size_t len = (size_t)(slash - path);
    if (len == 0 || len >= 512) return;
    char dir[512];
    memcpy(dir, path, len);
    dir[len] = '\0';
    mkdir(dir, 0755);
}

static float eval_validation(
    const HydraModel *m,
    HydraActs **acts_pool,
    int n_threads,
    const uint8_t *val_data,
    size_t val_len,
    int n_windows
) {
    const int T = m->cfg.seq_len;
    if (val_len < (size_t)(T + 2)) return 0.0f;
    size_t max_off = val_len - (size_t)(T + 1);
    if (n_windows > 32) n_windows = 32;

    float losses[32];
    memset(losses, 0, sizeof(losses));
    float *losses_ptr = losses;

    int active = n_windows < n_threads ? n_windows : n_threads;
    dispatch_apply((size_t)active, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        HydraActs *a = acts_pool[tid];
        for (int w = (int)tid; w < n_windows; w += active) {
            size_t off = (n_windows > 1) ? ((size_t)w * max_off / (size_t)(n_windows - 1)) : 0;
            losses_ptr[w] = hydra_forward_backward(m, a, val_data + off, NULL, 0.0f);
        }
    });

    float sum = 0.0f;
    for (int w = 0; w < n_windows; w++) sum += losses[w];
    return sum / (float)n_windows;
}

static void print_usage(const char *prog) {
    printf("Usage:\n"
           "  %s --self-test-only [--layers L --dim D --heads H --experts E --exp-h EH --gpu-h GH --seq T]\n"
           "  %s <corpus.txt> [options]\n\n"
           "Options:\n"
           "  --steps N          Training steps (default: 300)\n"
           "  --batch B          Parallel batch size via GCD (default: 4, max: 16)\n"
           "  --layers L         Number of HYDRA-UMA v2 layers (default: 4)\n"
           "  --dim D            Model dimension (default: 256, max: 512)\n"
           "  --heads H          GLA attention heads (default: 8)\n"
           "  --experts E        CPU L2 micro-experts per layer (default: 16)\n"
           "  --exp-h EH         Hidden dim per CPU micro-expert (default: 64, max: 128)\n"
           "  --gpu-h GH         GPU shared dense FFN hidden dim (default: 512, max: 1024)\n"
           "  --seq T            Sequence length (default: 256)\n"
           "  --lr F             Peak learning rate (default: 2.5e-3)\n"
           "  --wd F             Weight decay (default: 0.01)\n"
           "  --out PATH         Output .hydra checkpoint (default: models/hydra_v2_4m.hydra)\n"
           "  --resume PATH      Resume from existing .hydra checkpoint\n"
           "  --seed S           RNG seed (default: 42)\n"
           "  --skip-self-test   Skip verification gates before training\n"
           "  --self-test-only   Run verification suite and exit\n",
           prog, prog);
}

int main(int argc, char **argv) {
    HydraConfig cfg = hydra_default_config();
    const char *corpus_path = NULL;
    const char *out_path = "models/hydra_v2_4m.hydra";
    const char *resume_path = NULL;
    int steps = 300;
    int batch_size = 4;
    float peak_lr = 2.5e-3f;
    float weight_decay = 0.01f;
    uint32_t seed = 42u;
    int self_test_only = 0;
    int skip_self_test = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--self-test-only") == 0) {
            self_test_only = 1;
        } else if (strcmp(argv[i], "--skip-self-test") == 0) {
            skip_self_test = 1;
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            cfg.n_layers = atoi(argv[++i]);
            cfg.n_core = cfg.n_layers;
        } else if (strcmp(argv[i], "--attn-every") == 0 && i + 1 < argc) {
            cfg.attn_every = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            cfg.d_model = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) {
            cfg.n_heads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            cfg.n_experts = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--exp-h") == 0 && i + 1 < argc) {
            cfg.exp_h = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gpu-h") == 0 && i + 1 < argc) {
            cfg.gpu_h = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seq") == 0 && i + 1 < argc) {
            cfg.seq_len = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            peak_lr = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) {
            weight_decay = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) {
            resume_path = argv[++i];
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint32_t)atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            corpus_path = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    if (batch_size < 1) batch_size = 1;
    if (batch_size > 16) batch_size = 16;
    if (cfg.d_model > 512 || cfg.exp_h > 128 || cfg.gpu_h > 1024 || (cfg.d_model % cfg.n_heads) != 0 || (cfg.d_model / cfg.n_heads) > 64) {
        fprintf(stderr, "Invalid config: need D<=512, EH<=128, GPU_H<=1024, D%%H==0, HD<=64\n");
        return 1;
    }

    HydraModel *m = NULL;
    if (resume_path) {
        m = hydra_model_load(resume_path);
        if (!m) {
            fprintf(stderr, "Failed to load checkpoint: %s\n", resume_path);
            return 1;
        }
        cfg = m->cfg;
        printf("[HYDRA] Resumed checkpoint from %s\n", resume_path);
    } else {
        m = hydra_model_create(cfg, seed);
    }

    HydraDecodeState *st_tmp = hydra_decode_state_create(m);
    size_t state_bytes = st_tmp->total_bytes;
    hydra_decode_state_free(st_tmp);

    size_t expert_fp32_bytes = (size_t)cfg.n_layers * cfg.n_experts * 2 * cfg.d_model * cfg.exp_h * sizeof(float);
    size_t expert_int8_bytes = (size_t)cfg.n_layers * cfg.n_experts * 2 * cfg.d_model * cfg.exp_h
                             + (size_t)cfg.n_layers * cfg.n_experts * (cfg.exp_h + cfg.d_model) * sizeof(float);

    printf("===========================================================================\n");
    printf("  HYDRA-UMA v2 Scaled Engine (Apple AMX Accelerate + NEON INT8 Experts)\n");
    printf("===========================================================================\n");
    printf("  Config: L=%d, D=%d, H=%d (HD=%d), E=%d (Top-2, EH=%d), GPU_H=%d, T=%d, V=%d\n",
           cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_model / cfg.n_heads,
           cfg.n_experts, cfg.exp_h, cfg.gpu_h, cfg.seq_len, cfg.vocab_size);
    printf("  Params: %zu (%.2f M) | FP32: %.2f MB | O(1) State: %.1f KB\n",
           m->total_params, (double)m->total_params / 1e6,
           (double)m->total_params * 4.0 / (1024.0 * 1024.0),
           (double)state_bytes / 1024.0);
    printf("  CPU L2 Micro-Expert Bank: %.2f MB (FP32) -> %.2f MB (INT8 quantized)\n",
           (double)expert_fp32_bytes / (1024.0 * 1024.0),
           (double)expert_int8_bytes / (1024.0 * 1024.0));
    printf("===========================================================================\n");

    if (!skip_self_test) {
        int ok = hydra_run_self_tests(m);
        if (!ok) {
            fprintf(stderr, "[FATAL] HYDRA-UMA v2 self-tests FAILED! Aborting.\n");
            hydra_model_free(m);
            return 1;
        }
        printf("[SELF-TEST] ALL GATES PASSED.\n");
    }

    if (self_test_only) {
        hydra_model_free(m);
        return 0;
    }

    if (!corpus_path) {
        fprintf(stderr, "Error: corpus_path required (or pass --self-test-only)\n");
        print_usage(argv[0]);
        hydra_model_free(m);
        return 1;
    }

    size_t data_len = 0;
    uint8_t *data = load_file(corpus_path, &data_len);
    if (!data || data_len < (size_t)(cfg.seq_len * 4)) {
        fprintf(stderr, "Failed to load corpus '%s' (need >= %d bytes, got %zu)\n",
                corpus_path, cfg.seq_len * 4, data_len);
        free(data);
        hydra_model_free(m);
        return 1;
    }

    size_t train_len = (size_t)((double)data_len * 0.85);
    size_t val_len = data_len - train_len;
    const uint8_t *train_data = data;
    const uint8_t *val_data = data + train_len;
    size_t max_train_off = train_len - (size_t)(cfg.seq_len + 1);

    printf("[DATA] %s: %zu bytes (train=%zu, val=%zu) | steps=%d batch=%d (%d tok/step) lr=%.4g\n",
           corpus_path, data_len, train_len, val_len, steps, batch_size,
           batch_size * cfg.seq_len, peak_lr);

    /* Allocate per-batch-slot activations & gradient buffers */
    HydraActs **acts_pool = (HydraActs **)malloc((size_t)batch_size * sizeof(HydraActs *));
    float **grad_pool = (float **)malloc((size_t)batch_size * sizeof(float *));
    for (int b = 0; b < batch_size; b++) {
        acts_pool[b] = hydra_acts_create(cfg);
        grad_pool[b] = (float *)calloc(m->total_params, sizeof(float));
    }

    /* AdamW state */
    const size_t P = m->total_params;
    float *grad_sum = (float *)calloc(P, sizeof(float));
    float *m1 = (float *)calloc(P, sizeof(float));
    float *m2 = (float *)calloc(P, sizeof(float));
    float *best_w = (float *)malloc(P * sizeof(float));
    memcpy(best_w, m->w, P * sizeof(float));

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    const int warmup = steps > 40 ? 25 : (steps / 4 + 1);

    float init_val = eval_validation(m, acts_pool, batch_size, val_data, val_len, 16);
    float best_val = init_val;
    printf("step   0/%d | val_loss=%.4f (ppl=%6.2f) | init\n", steps, init_val, expf(init_val));
    fflush(stdout);

    uint32_t rng = seed ^ 0x9e3779b9u;
    double t_start = now_sec();
    double t_last = t_start;
    int last_step = 0;
    float ema_loss = init_val;

    for (int step = 1; step <= steps; step++) {
        size_t offs[16];
        for (int b = 0; b < batch_size; b++) {
            offs[b] = (size_t)xorshift32(&rng) % max_train_off;
        }
        float batch_losses[16];
        float *batch_losses_ptr = batch_losses;
        const float inv_b = 1.0f / (float)batch_size;
        const size_t *offs_ptr = offs;

        dispatch_apply((size_t)batch_size, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            memset(grad_pool[b], 0, P * sizeof(float));
            batch_losses_ptr[b] = hydra_forward_backward(m, acts_pool[b], train_data + offs_ptr[b], grad_pool[b], inv_b);
        });

        float step_loss = 0.0f;
        for (int b = 0; b < batch_size; b++) step_loss += batch_losses[b];
        step_loss *= inv_b;
        ema_loss = (step == 1) ? step_loss : (0.9f * ema_loss + 0.1f * step_loss);

        /* Reduce gradients across batch slots & compute global L2 norm */
        memset(grad_sum, 0, P * sizeof(float));
        for (int b = 0; b < batch_size; b++) {
            const float *gb = grad_pool[b];
            for (size_t i = 0; i < P; i++) grad_sum[i] += gb[i];
        }

        double norm2 = 0.0;
        for (size_t i = 0; i < P; i++) norm2 += (double)grad_sum[i] * (double)grad_sum[i];
        float gnorm = (float)sqrt(norm2);
        float clip = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

        /* Warmup + Cosine LR schedule */
        float lr;
        if (step <= warmup) {
            lr = peak_lr * ((float)step / (float)warmup);
        } else {
            float prog = (float)(step - warmup) / (float)(steps - warmup > 0 ? (steps - warmup) : 1);
            lr = peak_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.1415926535f * prog)));
        }

        float bc1 = 1.0f - powf(beta1, (float)step);
        float bc2 = 1.0f - powf(beta2, (float)step);
        float inv_bc1 = 1.0f / bc1;
        float inv_bc2 = 1.0f / bc2;

        float *w = m->w;
        for (size_t i = 0; i < P; i++) {
            float g = grad_sum[i] * clip;
            m1[i] = beta1 * m1[i] + (1.0f - beta1) * g;
            m2[i] = beta2 * m2[i] + (1.0f - beta2) * g * g;
            float mh = m1[i] * inv_bc1;
            float vh = m2[i] * inv_bc2;
            w[i] -= lr * (mh / (sqrtf(vh) + eps) + weight_decay * w[i]);
        }

        int log_every = steps <= 100 ? 10 : 25;
        if (step % log_every == 0 || step == steps) {
            double now = now_sec();
            double dt = now - t_last;
            double tok_s = (double)((step - last_step) * batch_size * cfg.seq_len) / (dt > 1e-6 ? dt : 1e-6);
            float vloss = eval_validation(m, acts_pool, batch_size, val_data, val_len, 16);
            int is_best = 0;
            if (vloss < best_val) {
                best_val = vloss;
                memcpy(best_w, m->w, P * sizeof(float));
                is_best = 1;
            }
            printf("step %3d/%d | train=%.4f (ema=%.4f) | val=%.4f (ppl=%5.2f)%s | lr=%.2e | gnorm=%.2f | %.0f tok/s | %.1fs\n",
                   step, steps, step_loss, ema_loss, vloss, expf(vloss),
                   is_best ? " *" : "  ", lr, gnorm, tok_s, now - t_start);
            fflush(stdout);
            t_last = now;
            last_step = step;
        }
    }

    double total_sec = now_sec() - t_start;
    double avg_tok_s = (double)(steps * batch_size * cfg.seq_len) / (total_sec > 1e-6 ? total_sec : 1e-6);

    /* Save best weights */
    memcpy(m->w, best_w, P * sizeof(float));
    ensure_parent_dir(out_path);
    if (!hydra_model_save(m, out_path)) {
        fprintf(stderr, "[ERROR] Failed to save checkpoint to %s\n", out_path);
    } else {
        printf("\n[SAVED] Best checkpoint -> %s (%.2f MB)\n",
               out_path, (double)(sizeof(uint32_t) + sizeof(HydraConfig) + P * sizeof(float)) / (1024.0 * 1024.0));
    }

    printf("[DONE] Total: %.2fs (avg %.0f tok/s) | Best val_loss=%.4f (ppl=%.2f)\n",
           total_sec, avg_tok_s, best_val, expf(best_val));

    free(best_w); free(m2); free(m1); free(grad_sum);
    for (int b = 0; b < batch_size; b++) {
        hydra_acts_free(acts_pool[b]);
        free(grad_pool[b]);
    }
    free(acts_pool); free(grad_pool);
    free(data);
    hydra_model_free(m);
    return 0;
}
