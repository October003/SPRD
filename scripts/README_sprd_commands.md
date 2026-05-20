# SPRD command scripts

Put these files under `scripts/`:

```text
scripts/
  00_setup_env.sh
  01_augment_sprd.sh
  02_train_sprd_multigpu.sh
  03_evaluate_sprd.sh
  04_evaluate_sprd_oracle_re.sh
  05_run_full_sprd.sh
```

Make executable:

```bash
chmod +x scripts/*.sh
```

## 1. Data augmentation

Multi-teacher mode:

```bash
MODE=multi_teacher \
TEACHERS_CONFIG=configs/teachers.yaml \
DATASET_PATH=dataset/train.json \
OUTPUT_PATH=dataset/train_sprd_augmented.json \
SCHEMA_CONFIG=configs/schema.yaml \
bash scripts/01_augment_sprd.sh
```

Single-teacher fallback:

```bash
MODE=single_teacher \
DEEPSEEK_API_KEY=YOUR_KEY \
DATASET_PATH=dataset/train.json \
OUTPUT_PATH=dataset/train_sprd_augmented.json \
SCHEMA_CONFIG=configs/schema.yaml \
bash scripts/01_augment_sprd.sh
```

## 2. Multi-GPU training

4 GPUs:

```bash
NUM_GPUS=4 CONFIG_PATH=configs/qwen7b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
```

2 GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 CONFIG_PATH=configs/qwen7b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
```

Single GPU debug:

```bash
NUM_GPUS=1 USE_TORCHRUN=false CONFIG_PATH=configs/qwen7b_sprd.yaml bash scripts/02_train_sprd_multigpu.sh
```

## 3. Evaluation

Pipeline RE uses predicted NER entities by default:

```bash
MODEL_PATH=outputs/qwen7b_sprd/final \
DATASET_PATH=dataset/test.json \
bash scripts/03_evaluate_sprd.sh
```

Oracle RE debugging, using gold entities:

```bash
MODEL_PATH=outputs/qwen7b_sprd/final bash scripts/04_evaluate_sprd_oracle_re.sh
```

## 4. Full run

```bash
NUM_GPUS=4 bash scripts/05_run_full_sprd.sh
```

Skip augmentation if the augmented file already exists:

```bash
RUN_AUGMENT=false NUM_GPUS=4 bash scripts/05_run_full_sprd.sh
```
