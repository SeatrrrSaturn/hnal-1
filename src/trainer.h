// zhiyu - 训练：读语料、切 token、批采样、AdamW、定期存盘
#pragma once

#include <string>
#include <vector>

#include "model.h"
#include "vocab.h"

namespace zy {

struct TrainOptions {
    std::string vocab_path = "vocab/vocab.txt";
    std::vector<std::string> data_files;
    std::string out = "models/base.bin";
    std::string resume;
    std::string log_csv = "models/train_log.csv";
    int steps = 1500;
    int batch = 8;
    int seq = 128;
    int warmup = 100;
    int log_every = 10;
    int save_every = 200;
    int threads = 0;
    int max_tokens = 8000000;
    float lr = 3e-3f;
    float weight_decay = 0.01f;
    float grad_clip = 1.0f;
    ModelConfig cfg;
};

struct TrainReport {
    float train_loss = 0.f;
    float val_loss = 0.f;
    double seconds = 0.0;
    int steps = 0;
};

bool run_training(const TrainOptions& opt, TrainReport* report, std::string* err);

// 数值梯度检查
int run_gradcheck();

}  // namespace zy