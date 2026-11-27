# Project SENTINEL - Fraud Detection Model Fine-Tuning with LoRA and QLoRA

## 1. Project Overview

This project focuses on fine-tuning a small language model for UPI fraud detection using **LoRA (Low-Rank Adaptation)** and **QLoRA (Quantized Low-Rank Adaptation)**.

The objective was to train and evaluate both approaches on the SENTINEL fraud detection dataset, compare their performance on an unseen holdout dataset, and identify which approach provides better results.

### Model and Infrastructure

| Component | Details |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Fine-tuning methods | LoRA and QLoRA |
| GPU | NVIDIA L40 |
| Framework | PyTorch |
| Fine-tuning library | Hugging Face PEFT |
| Quantization library | BitsAndBytes |
| Training epochs | 2 |
| Training environment | Hyperstack GPU VM |

## 2. Project Workflow

The implementation followed these steps:

1. Set up the GPU environment on Hyperstack.
2. Configured the project environment and Supabase connection.
3. Verified GPU availability, dependencies, dataset files, and model availability.
4. Fine-tuned the Qwen2.5-0.5B-Instruct model using LoRA.
5. Fine-tuned the same base model using QLoRA.
6. Evaluated both fine-tuned models on validation and holdout datasets.
7. Generated sample fraud predictions using inference.
8. Compared the results to understand the differences between LoRA and QLoRA.

## 3. Environment Setup and Verification

The GPU environment was configured and verified before training.

### GPU Details

- GPU: NVIDIA L40
- Total GPU memory: 49,140 MiB
- CUDA-enabled PyTorch: 2.8.0+cu126

### Key Libraries

| Library | Version |
|---|---|
| PyTorch | 2.8.0+cu126 |
| Transformers | 4.57.6 |
| PEFT | 0.17.1 |
| BitsAndBytes | 0.50.2 |
| XGBoost | 3.4.1 |

### Environment Verification

```bash
nvidia-smi
bash hyperstack/setup_vm.sh
bash hyperstack/check.sh --full
```

The verification script confirmed GPU availability, dependencies, dataset files, and the locally cached Qwen model.

**Screenshot placeholder — Hyperstack GPU VM**

![Hyperstack GPU VM](screenshots/hyperstack.png)

**Screenshot placeholder — NVIDIA, GPU and environment verification**

![NVIDIA](screenshots/nvidia.png)

![GPU and environment verification](screenshots/GPU_and_environment_verification.png)

## 4. Dataset Information

The training and evaluation process used the SENTINEL dataset.

| Dataset | Records | Fraud Records |
|---|---:|---:|
| Training data loaded | 72,050 | 438 |
| Actual training rows | 4,818 | 438 |
| Validation | 14,061 | 89 |
| Holdout | 13,889 | 73 |

The actual training set contained 4,818 rows, including 438 fraud records.

The holdout dataset was used to assess model performance on unseen transactions.

## 5. Model Training

Both approaches used the same base model:

`Qwen/Qwen2.5-0.5B-Instruct`

### A. LoRA Fine-Tuning

LoRA introduces trainable low-rank adapter matrices while keeping the original model weights frozen. This reduces the number of parameters that need to be updated during fine-tuning.

**Command:**

```bash
bash hyperstack/train.sh
```

**Training results:**

| Metric | Result |
|---|---:|
| Training time | 290.4 seconds |
| Training steps | 604 |
| Epochs | 2 |
| Trainable parameters | 8,806,272 |
| Trainable parameter percentage | 1.7513% |
| Training loss | 0.3207 |
| Peak GPU memory | 2.4 GiB |

**Run directory:**

```text
output/20261127-105309-lora-hyperstack
```

**Screenshot placeholder — LoRA training logs**

![LoRA training logs](screenshots/lora-training.png)

### B. QLoRA Fine-Tuning

QLoRA combines low-rank adapters with quantization to reduce the memory footprint of the base model during fine-tuning.

**Command:**

```bash
bash hyperstack/train.sh --method qlora
```

**Training results:**

| Metric | Result |
|---|---:|
| Training time | 424.6 seconds |
| Training steps | 604 |
| Epochs | 2 |
| Trainable parameters | 8,806,272 |
| Trainable parameter percentage | 1.7513% |
| Training loss | 0.3179 |
| Peak GPU memory | 2.6 GiB |

**Run directory:**

```text
output/20261127-110443-qlora-hyperstack
```

**Screenshot placeholder — QLoRA training logs**

![QLoRA training logs](screenshots/qlora-training.png)

## 6. Holdout Evaluation

Both models were evaluated on the same holdout dataset containing 13,889 records, including 73 fraud records.

The following metrics were used:

- **PR-AUC:** Measures precision-recall performance, particularly useful for imbalanced datasets.
- **ROC-AUC:** Measures the model's ability to distinguish between fraud and legitimate transactions.
- **Precision:** Percentage of flagged transactions that were actually fraudulent.
- **Recall:** Percentage of actual fraud transactions successfully identified.
- **FPR:** Percentage of legitimate transactions incorrectly flagged.
- **ECE:** Expected Calibration Error, which measures how closely predicted probabilities align with observed outcomes.

### A. Overall Holdout Metrics

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Holdout records | 13,889 | 13,889 |
| Fraud records | 73 | 73 |
| Fraud prevalence | 0.53% | 0.53% |
| PR-AUC | 0.2215 | 0.1978 |
| ROC-AUC | 0.9865 | 0.9865 |
| ECE | 0.00159 | 0.00112 |

### B. REVIEW Threshold Performance

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Review threshold | 0.0631 | 0.0742 |
| Flagged transactions | 343 | 320 |
| Precision | 17.78% | 18.44% |
| Recall | 83.56% | 80.82% |
| False Positive Rate | 2.04% | 1.89% |

### C. BLOCK Threshold Performance

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Block threshold | 0.3451 | 0.5266 |
| Flagged transactions | 42 | 2 |
| Precision | 23.81% | 0.00% |
| Recall | 13.70% | 0.00% |
| False Positive Rate | 0.23% | 0.01% |

## 7. Inference Results

Inference was performed on five fraud transactions first and then on all data from the holdout dataset to inspect individual model predictions.

The following commands were used.

```bash
source .venv/bin/activate

RUN=$(ls -1dt output/*/ | head -1)

python -m sentinel.infer --run $RUN sample --split holdout --n 5 --fraud-only

python -m sentinel.evaluate --run $RUN --split holdout
```

The inference output was used to inspect the model's transaction-level predictions.

**Screenshot placeholder —  Transaction-level record inference output**

![Transaction-level record inference output](screenshots/inference-five-records.png)

**Screenshot placeholder — Accessing model through API output**

![Accessing model through API](screenshots/model_API_access.png)

## 8. Model Comparison and Observations

Based on the observed results:

- LoRA achieved a higher holdout PR-AUC of 0.2215 compared with 0.1978 for QLoRA.
- LoRA achieved higher recall at the REVIEW threshold: 83.56% compared with 80.82%.
- QLoRA achieved slightly higher REVIEW precision and a lower false positive rate.
- Both models achieved almost identical ROC-AUC values.
- QLoRA had a slightly lower training loss, but took longer to train.
- In this particular run, QLoRA did not show lower peak GPU memory usage than LoRA.

### Which approach performed better?

For a recall-oriented fraud REVIEW workflow, **LoRA is the stronger candidate** based on the current holdout results. It detected a larger proportion of fraud transactions and achieved better PR-AUC. QLoRA offered slightly better REVIEW precision and lower false positive rate. However, these results do not establish that either model is ready for production. The observed PR-AUC values are below the project's target of 0.80, and a comparison against the XGBoost baseline is still necessary before making a final deployment decision.

Still the LoRA can be preffered for further production evaluation due to its lower training cost, subject to validation performance, inference latency and memory benchmarks.

### GPU cost and next experiment:

GPU cost: $1.01/hour (NVIDIA L40 on Hyperstack); LoRA training cost approximately $0.081 and QLoRA approximately $0.119 for the measured training durations.

Next experiment can be to increase LoRA training from 2 to 3 epochs and set the learning rate to 1e-4 to explore improved fraud detection performance. Optimize REVIEW and BLOCK thresholds using validation data to balance fraud recall and false positives.

## 9. Commands Used

The following commands summarize the workflow executed on the Hyperstack VM.

### Connect and inspect the environment

```bash
ubuntu
nvidia-smi
pwd
```

### Clone and enter the project

```bash
git clone <REPOSITORY_URL>
cd <PROJECT_DIRECTORY>
```

### Configure environment variables

```bash
nano .env
cat .env
```

### Install and verify the environment

```bash
bash hyperstack/setup_vm.sh
bash hyperstack/check.sh --full
```

### Run LoRA training

```bash
bash hyperstack/train.sh
```

### Run QLoRA training

```bash
bash hyperstack/train.sh --method qlora
```

### Activate the environment

```bash
source .venv/bin/activate
```

### Run inference

```bash
RUN=$(ls -1dt output/*/ | head -1)

python -m sentinel.infer --run $RUN sample --split holdout --n 5 --fraud-only
```

### Evaluate the model

```bash
python -m sentinel.evaluate --run $RUN --split holdout
```

### Serve the model

```bash
PUBLIC_IP=<VM_IP> bash hyperstack/serve.sh
```

## 11. Important Security Note

**Never commit keys, tokens, Supabase credentials or the data files: use a `.env` file, a `.env.example` and a `.gitignore`.**

## 12. Conclusion

This project provided hands-on experience with fine-tuning a language model using LoRA and QLoRA on GPU infrastructure.

By training both approaches with the same base model and evaluating them on an unseen holdout dataset, the experiment demonstrated how different fine-tuning strategies can affect fraud detection performance, training time, and GPU memory usage.

The results suggest that LoRA is currently the better candidate for a recall-focused REVIEW workflow, while further experimentation and comparison with the XGBoost baseline are required before production deployment.