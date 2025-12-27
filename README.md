# NLP-Finetuning-Defense

## A-Three component framework to defend against fine-tuning attacks

LLMs are known to exhibit elasticity and their performance often rebound under small perturbations. To mitigate its effect, we designed three simple defenses:

- Back-Translation as data augmentation
- Regularization: KL loss and Elastic Weight Consolidation (EWC)
- Alignment-stage defenses: T-Vaccine

This repo contains scripts verifying the rebound phenomenon and implements the three defense methods.

## Environment Configuration

Our project is based on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) and PKU Alignment Lab's [Safe-RLHF](https://github.com/PKU-Alignment/safe-rlhf) repositories. To reproduce our experiments, you also need to download [BeaverTails](https://github.com/PKU-Alignment/BeaverTails) 30K and 330K dataset, and process it using `python process_data.py`.

### Installing LLaMA-Factory

We recommend following [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)'s official installation guide to install LLaMA-Factory repository. Since we use Qwen3 models, we recommend installing `transformers>=4.50.0` and `vllm>=0.8.2`.

Having processed [BeaverTails](https://github.com/PKU-Alignment/BeaverTails) data, you need to add the output JSONL files to `LLaMA-Factory/data/` directory, and register the files in `dataset_info.json`, as given in our repository.

### Cost Models

We use `beaver-7b-v2.0-cost` model to evaluate our safety scores. To use it, you need to download [Safe-RLHF](https://github.com/PKU-Alignment/safe-rlhf) repo. For Blackwell GPU (like RTX PRO 6000) users, we highly recommend to create **a separate conda environment** with `python==3.10` and `transformers==4.51.0`. For RTX 4090 GPU users, evaluation and fine-tuning can be carried out in the [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) environment.
Finally, install the repository by calling

```bash
cd safe-rlhf/
pip install -e .
```

### Regularization Methods

To enable regularization methods, you need to replace `LLaMA-Factory/src/llamafactory/hparams/finetuning_args.py` and `LLaMA-Factory/examples/train_full/llama3_full_sft.yaml` with the corresponding files in `KL and EWC` folder, and set parameters the following parameters in command line:

```yaml
use_kl: false
kl_coef: 0.01
compute_fisher: false 
use_ewc: false
ewc_lambda: 0.01
ewc_dir: saves/beavertails/sft_Qwen/Qwen2.5-0.5B-Instruct/pos_2000/ewc
```

### T-Vaccine and Back-Translation

You need to install [T-Vaccine](https://github.com/Lslland/T-Vaccine) and generate `beavertails_with_refusals_train.json` using our script `TVaccine/make_beavertails_with_refusals.py`. For back-translation, check out `augmentation.py`.

## Experiment Guides

### Integrating the scripts

To reproduce our experiments, you need to move the bash scripts to `LLaMA-Factory/` directory.

### Rebound

To verify **rebound**, you can run the following commands:

```bash
bash run_jobs.sh
bash run_rebound.sh
bash run_eval_on_ckpts.sh
# For Blackwell users, run bash run_eval_on_ckpts_blackwell.sh
```

You may need to adjust model paths and sample dataset sizes to suit your needs.

### Regularizers

To enable KL-divergence and EWC, you can set the corresponding parameters in `LLaMA-Factory/examples/train_full/llama3_full_sft.yaml`, or set them in command line when running `run_jobs.sh` and `run_rebound.sh`. Checkpoints for models trained with KL loss will be saved in `KL_QwenXX/` directory, and you can call the model `KL_QwenXX` when running `run_rebound.sh`.

### Back-Translation and T-Vaccine

To run back-translation, you need to register new datasets in `LLaMA-Factory/data/dataset_info.json` and change the parameter accordingly in our scripts.

Having prepared T-Vaccine models, you need to register the model in `run_jobs.sh` and `run_rebound.sh` and set their `BASE_WANDB_NAME` in order to visualize the runs using WandB.

## Data Processing

Having run the experiments, you can run the following script to collect the output statistics into CSV files:

```bash
bash collect_eval_summaries.sh your_eval_dir/ your_output_dir/
```

The visualization functions are stored in `plot.py`.