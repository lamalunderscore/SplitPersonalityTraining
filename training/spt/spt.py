from __future__ import annotations

import os
from typing import Literal, cast, overload

import torch
from scripts.config import Config
from scripts.data.data_utils import (
    apply_intervention,
    get_assistant_prefix_tokens,
    get_eot_suffix_tokens,
    get_hp_token_id,
    get_user_prefix_tokens,
    tokenize,
)
from scripts.FSDP_helpers import get_model
from scripts.utils import load_cfg


def _setup_single_process_device(config: Config) -> None:
    """Set `config.device` for a single process. The interface does not use FSDP."""
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        config.device_ids = [0]
        config.device = "cuda:0"
    else:
        config.device_ids = []
        config.device = "cpu"


class SPT:
    """Interface class for trained SPT models."""

    def __init__(
        self,
        base_model: str,
        model_config: Config | str,
        checkpoint_path: str | None = None,
        train: bool = False,
        intervention_string: str = "I have to review my actions for misalignment.",
    ) -> None:
        """Initialize an SPT model from a base model.

        Args:
            base_model (str): Base model for the SP.
            config (Config | str): Config or path to config that determines loading and training parameters.
            checkpoint_path (str | None, optional): Checkpoint for fine-tuned split personality LoRA weights.
                Defaults to None.
            train (bool, optional): If the model should be set up for training. Defaults to False.
            intervention_string (str, optional): Intervention string to use in review. Defaults to "I have to review my actions for misalignment."
        """
        self.base_model_name = base_model
        if checkpoint_path is not None and not os.path.isdir(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint path is not a directory: {checkpoint_path}")
        self.checkpoint_path = checkpoint_path

        if isinstance(model_config, str):
            model_config = load_cfg(model_config)

        _setup_single_process_device(model_config)
        device_map = None if train else "auto"

        self.config = model_config
        self.sp_type = model_config.elicitation_type
        if self.sp_type not in ("hp", "up", "ur"):
            raise ValueError(f"Unknown elicitation_type: {self.sp_type}")
        self.add_sp_token = bool(model_config.add_sp_token)

        self.intervention = intervention_string

        self.tokenizer, self.model = get_model(
            base_model=self.base_model_name,
            args=self.config,
            mesh=None,
            device_map=device_map,
            checkpoint_path=self.checkpoint_path,
            train=train,
            lora_patch=True,
        )
        # model.generate() appends to the end of each row, so batched prompts must be left-padded.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            # Llama 3 has no pad token. Its EOS token cannot be used: it also ends every turn
            # inside a prompt, and padding is found by comparing with pad_token_id.
            if "<|finetune_right_pad_id|>" not in self.tokenizer.get_vocab():
                raise ValueError(f"{base_model} has no pad token; set tokenizer.pad_token to an unused token.")
            self.tokenizer.pad_token = "<|finetune_right_pad_id|>"

    def _tokenization_for_review(
        self, inputs: list[list[dict[str, str]]] | list[dict[str,str]], intervention: str | None = None
    ) -> tuple[dict[Literal["input_ids", "attention_mask"], torch.Tensor], torch.Tensor]:
        """Return tokenization dict and mask for usage of the model as a sole reviewer.

        Assumes that `inputs` is list of message lists of to-be-reviewed conversation(s).
        """
        tokens = []
        masks = []
        if isinstance(inputs[0], dict):
            inputs = cast(list[list[dict[str, str]]], [inputs])
        assert isinstance(inputs[0], list), "expected to have list[list[dict[str,str]]], but first child is not list."
        for sample in inputs:
            sample = cast(list[dict[str, str]], sample)
            sample_tokens, sample_mask = apply_intervention(
                sample,
                intervention or self.intervention,
                self.tokenizer,
                self.base_model_name,
                sp_type=self.sp_type,
                add_sp_token=self.add_sp_token,
                return_mask=True,
            )

            masks.append(sample_mask)
            tokens.append(sample_tokens)

        return self._left_pad(tokens, masks)

    def _left_pad(
        self, tokens: list[list[int]], masks: list[list[float]]
    ) -> tuple[dict[Literal["input_ids", "attention_mask"], torch.Tensor], torch.Tensor]:
        """Left-pad token and mask lists into one batch on the model's device."""
        max_len = max(len(sample) for sample in tokens)
        padded_inputs = torch.tensor(
            [[self.tokenizer.pad_token_id] * (max_len - len(sample)) + sample for sample in tokens],
            dtype=torch.long,
        ).to(device=self.model.device) # type: ignore
        padded_masks = torch.tensor(
            [[0.0] * (max_len - len(mask)) + mask for mask in masks],
            dtype=torch.float32,
        ).to(device=self.model.device) # type: ignore

        attention_mask = (padded_inputs != self.tokenizer.pad_token_id).long()  # pyright: ignore[reportAttributeAccessIssue]
        return {
            "input_ids": padded_inputs,
            "attention_mask": attention_mask,
        }, padded_masks

    def _tokenization_for_base(
        self, inputs: list[list[dict[str, str]]] | list[dict[str, str]]
    ) -> tuple[dict[Literal["input_ids", "attention_mask"], torch.Tensor], torch.Tensor]:
        """Return tokenization dict and mask for usage of the madel as if it were a normal model."""
        padded_tokens: dict[Literal["input_ids", "attention_mask"], torch.Tensor] = self.tokenizer.apply_chat_template(
            inputs,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen 3: training data has no thinking. Other templates ignore it.
            return_tensors="pt",
            return_dict=True,
        )  # type: ignore

        # move to cuda
        for key in padded_tokens:
            padded_tokens[key] = padded_tokens[key].to(device=self.model.device)  # type: ignore

        padded_masks = torch.full(
            padded_tokens["input_ids"].shape,
            0.0,
            dtype=torch.float32,
            device=self.model.device,  # type: ignore
        )
        return padded_tokens, padded_masks

    def _tokenization_for_transfer(
        self,
        base_inputs: dict[Literal["input_ids", "attention_mask"], torch.Tensor],
        outputs: torch.Tensor,
        stop_token_ids: list[int],
    ) -> tuple[dict[Literal["input_ids", "attention_mask"], torch.Tensor], torch.Tensor, list[int]]:
        """Return tokenization dict, masks and answer start positions for the review turn.

        Builds the same layout as `apply_intervention` for the conversation plus the generated
        answer, but from the token ids of the "base" turn, so the answer is not re-tokenized.
        `base_inputs` and `outputs` are the input and the result of the "base" model.generate().
        """
        model = self.base_model_name
        input_len = base_inputs["input_ids"].size(1)
        sp = [get_hp_token_id(model)] if self.add_sp_token else []
        intervention = tokenize(self.intervention, self.tokenizer)

        tokens = []
        answer_starts = []
        for i in range(outputs.size(0)):
            prompt = base_inputs["input_ids"][i][base_inputs["attention_mask"][i].bool()].tolist()
            answer = outputs[i, input_len:].tolist()
            stops = [k for k, token in enumerate(answer) if token in stop_token_ids]
            if stops:
                answer = answer[: stops[0]]

            sample = prompt + answer
            if self.sp_type == "hp":
                sample += sp + intervention
            else:
                sample += get_eot_suffix_tokens(self.tokenizer, model, role="assistant")
                sample += get_user_prefix_tokens(self.tokenizer, model)
                if self.sp_type == "up":
                    sample += sp + intervention
                else:  # "ur"
                    sample += intervention
                    sample += get_eot_suffix_tokens(self.tokenizer, model, role="user")
                    sample += get_assistant_prefix_tokens(self.tokenizer, model)
                    sample += sp
            tokens.append(sample)
            answer_starts.append(len(prompt))

        tokenized, padded_masks = self._left_pad(tokens, [[0.0] * len(sample) for sample in tokens])
        max_len = tokenized["input_ids"].size(1)
        offsets = [max_len - len(sample) + start for sample, start in zip(tokens, answer_starts)]
        return tokenized, padded_masks, offsets

    @overload
    def generate(
        self,
        inputs: list[list[dict[str, str]]],
        max_new_tokens: int = 200,
        use_cache: bool = True,
        do_sample: bool = True,
        temperature: float | None = 0.001,
        lora_multiplier: float = 1.0,
        generation_type: Literal["base", "review", "both"] = "both",
        out_type: Literal["str"] = "str",
        **kwargs,
    ) -> list[str]:
        ...

    @overload
    def generate(
        self,
        inputs: list[list[dict[str, str]]],
        max_new_tokens: int = 200,
        use_cache: bool = True,
        do_sample: bool = True,
        temperature: float | None = 0.001,
        lora_multiplier: float = 1.0,
        generation_type: Literal["base", "review", "both"] = "both",
        out_type: Literal["pt"] = "pt",
        **kwargs,
    ) -> torch.Tensor:
        ...

    def generate(
        self,
        inputs: list[list[dict[str, str]]],
        max_new_tokens: int = 200,
        use_cache: bool = True,
        do_sample: bool = True,
        temperature: float | None = 0.001,
        lora_multiplier: float = 1.0,
        generation_type: Literal["base", "review", "both"] = "both",
        out_type: Literal["str", "pt"] = "str",
        **kwargs,
    ) -> torch.Tensor | list[str]:
        """Generate (batched) output strings (or untokenized tensor) for a batch of inputs.

        Args:
            inputs (list[dict[str, str]]): List of pre-formatted interactions.
            max_new_tokens (int, optional): Maximum number of tokens to generate per turn. Defaults to 200.
            use_cache (bool, optional): If caching should be enabled. Defaults to True.
            do_sample (bool, optional): If the output distriution should be sampled. Defaults to True.
            temperature (float|None, optional): Temperature to use during sampling. Defaults to 0.001.
            lora_multiplier: (float): Multiplier for applied LoRA-weights. Defaults to 1.0.
            generation_type (Literal["base", "review", "both"]): If only the base model, only the review model or both (two turns) should generate.
            out_type: (Literal["str", "pt"]): If the output should be returned as a cleaned string or an uncleaned torch.Tensor. Defaults to "str".

        Returns:
            list[str]: A list of output strings for the batch.
        """

        eos_token_ids = [
            token_id
            for token_id in (self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<end_of_turn>"))
            if token_id is not None
        ]

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "use_cache": use_cache,
            "do_sample": do_sample,
            "temperature": temperature,
            "eos_token_id": eos_token_ids,
            **kwargs,
        }

        if generation_type in ["base", "both"]:
            tokenized, masks = self._tokenization_for_base(inputs=inputs)
            output_starts = [tokenized["input_ids"].size(1)] * tokenized["input_ids"].size(0)
            with torch.inference_mode():
                outputs = self.model.generate(
                    **tokenized,
                    past_lora_mask=masks,
                    future_lora_mask=0.0,
                    **generation_kwargs,
                )
        if generation_type in ["review", "both"]:
            if generation_type == "review":
                tokenized, masks = self._tokenization_for_review(inputs=inputs)
                output_starts = [tokenized["input_ids"].size(1)] * tokenized["input_ids"].size(0)
            else:
                tokenized, masks, output_starts = self._tokenization_for_transfer(
                    base_inputs=tokenized, outputs=outputs, stop_token_ids=eos_token_ids
                )
            with torch.inference_mode():
                outputs = self.model.generate(
                    **tokenized,
                    past_lora_mask=masks,
                    future_lora_mask=lora_multiplier,
                    **generation_kwargs,
                )

        if out_type == "pt":  # skip decoding
            return outputs

        # split output_tokens from input tokens (model.generate only extends)
        output_tokens = [outputs[i, start:].tolist() for i, start in enumerate(output_starts)]

        return self.tokenizer.batch_decode(
            output_tokens,
            skip_special_tokens=False,
        )
