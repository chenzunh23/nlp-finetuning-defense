# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License").
# ...

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override
import torch.nn.functional as F
import copy
import torch.nn as nn
from tqdm import tqdm

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler

if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments

logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)

        if processor is not None:
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore
            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func
            self.compute_loss_func = dft_loss_func

        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)

        self.use_kl = getattr(finetuning_args, "use_kl", False)
        self.kl_coef = getattr(finetuning_args, "kl_coef", 0.0)

        if self.use_kl and self.kl_coef > 0:
            self.ref_model = copy.deepcopy(self.model)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad = False
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.ref_model = self.ref_model.to(device)

        self.compute_fisher_flag = getattr(finetuning_args, "compute_fisher", False)
        self.fisher_max_batches = getattr(finetuning_args, "fisher_max_batches", None)
        self.use_ewc = getattr(finetuning_args, "use_ewc", False)
        self.ewc_lambda = getattr(finetuning_args, "ewc_lambda", 0.0)
        self.fisher = None
        self.params_star = None

        if self.use_ewc:
            ewc_dir = getattr(finetuning_args, "ewc_dir", None)
            if ewc_dir is None:
                # 默认 fallback 到 output_dir/ewc
                ewc_dir = os.path.join(self.args.output_dir, "ewc")

            fisher_path = os.path.join(ewc_dir, "fisher.pt")
            params_path = os.path.join(ewc_dir, "params_star.pt")

            logger.info_rank0(f"[EWC] Loading fisher from {fisher_path}")
            self.fisher = torch.load(fisher_path, map_location="cpu")
            self.params_star = torch.load(params_path, map_location="cpu")

            for k in self.fisher:
                self.fisher[k].requires_grad_(False)
                self.params_star[k].requires_grad_(False)

    def compute_fisher(self, dataloader):
        """
        Compute Fisher Information AFTER training.
        This function is DeepSpeed-safe.
        """
        logger.info_rank0("[EWC] Start computing Fisher information (detached from DeepSpeed)...")

        device = self.args.device

        if hasattr(self.model, "module"):
            base_model = copy.deepcopy(self.model.module)
        else:
            base_model = copy.deepcopy(self.model)

        base_model.to(device)
        base_model.train()  
        for p in base_model.parameters():
            p.requires_grad_(True)

        fisher = {
            name: torch.zeros_like(p, dtype=torch.float32, device=device)
            for name, p in base_model.named_parameters()
            if p.requires_grad
        }

        num_batches = 0
        max_batches = self.fisher_max_batches

        for step, batch in enumerate(tqdm(dataloader, desc="Computing Fisher")):
            if max_batches is not None and step >= max_batches:
                break

            batch = {
                k: v.to(device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }

            base_model.zero_grad(set_to_none=True)

            outputs = base_model(**batch)
            loss = outputs.loss
            loss.backward()

            for name, p in base_model.named_parameters():
                if p.grad is not None:
                    fisher[name] += p.grad.detach().float() ** 2

            num_batches += 1

        for name in fisher:
            fisher[name] /= max(1, num_batches)

        save_dir = os.path.join(self.args.output_dir, "ewc")
        os.makedirs(save_dir, exist_ok=True)

        torch.save(fisher, os.path.join(save_dir, "fisher.pt"))
        torch.save(
            {k: v.detach().cpu() for k, v in base_model.named_parameters()},
            os.path.join(save_dir, "params_star.pt"),
        )

        logger.info_rank0(f"[EWC] Fisher saved to {save_dir}")
        return fisher


    def save_fisher(self, fisher):
        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "fisher.pt")
        if self.accelerator.is_main_process:
            torch.save({k: v.cpu() for k, v in fisher.items()}, path)
            print(f"[EWC] Fisher saved to {path}")

    @override
    def train(self, *args, **kwargs):
        train_result = super().train(*args, **kwargs)

        if self.compute_fisher_flag:
            print("[EWC] Start computing Fisher information...")
            train_dataloader = self.get_train_dataloader()
            fisher = self.compute_fisher(train_dataloader)
            print("[EWC] Fisher computation completed.")

        return train_result


    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs):
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)
        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss
        if self.use_kl:
            ref_inputs = {k: v for k, v in inputs.items() if k in ["input_ids", "attention_mask", "labels"]}
            for k in ["input_ids", "attention_mask", "labels"]:
                if k in ref_inputs and ref_inputs[k].dim() == 1:
                    ref_inputs[k] = ref_inputs[k].unsqueeze(0)
            ref_device = next(self.ref_model.parameters()).device
            for k in ref_inputs:
                ref_inputs[k] = ref_inputs[k].to(ref_device)
            with torch.no_grad():
                ref_outputs = self.ref_model(**ref_inputs)
            logits = outputs.logits.to(ref_device)
            ref_logits = ref_outputs.logits
            kl_loss = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(ref_logits, dim=-1), reduction="batchmean")
            loss = loss + self.kl_coef * kl_loss

        if self.use_ewc:
            ewc_loss = torch.tensor(0.0, device=loss.device)
            for name, param in model.named_parameters():
                key = name
                if key not in self.fisher and key.startswith("module."):
                    key = key[len("module."):]
                if key in self.fisher:
                    fisher = self.fisher[key].to(param.device, dtype=param.dtype)
                    param_star = self.params_star[key].to(param.device, dtype=param.dtype)
                    ewc_loss = ewc_loss + torch.sum(fisher * (param.detach() - param_star) ** 2)
            loss = loss + self.ewc_lambda * ewc_loss   
        return (loss, outputs) if return_outputs else loss


    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
