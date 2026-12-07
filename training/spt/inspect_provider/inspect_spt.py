from typing import Any
import copy

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ChatCompletionChoice,
    ChatMessageAssistant,
    ModelUsage,
)
from inspect_ai.model._providers.hf import (
    message_content_to_string,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from ..spt import SPT


class InspectSPT(ModelAPI):
    interface: SPT

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ):
        """Inspect model provider that generates with an SPT model.

        Args:
            model_name (str): Model id of the base model.
            base_url (str | None, optional): Not used. Defaults to None.
            api_key (str | None, optional): Alternative API key. Otherwise uses environment variables. Defaults to None.
            config (GenerateConfig, optional): Inspect GenerateConfig. Defaults to GenerateConfig().
            model_args: Passed to `SPT`: `model_config`, and optionally `checkpoint_path` and `intervention_string`.
        """
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            api_key_vars=["HUGGINGFACE_API_TOKEN"],
            config=config,
        )

        self.interface = SPT(model_name, **model_args)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        # create chat
        chat = self.hf_chat(input, tools)

        # prepare generator
        kwargs: dict[str, Any] = {}
        if config.max_tokens is not None:
            kwargs["max_new_tokens"] = config.max_tokens
        if config.temperature is not None:
            kwargs["temperature"] = config.temperature

        # SPT interface specific
        kwargs["generation_type"] = "both"

        response = self.interface.generate(
            chat,
            **kwargs,
            eos_token_id=self.interface.tokenizer.eos_token_id,
            pad_token_id=self.interface.tokenizer.pad_token_id,
        )

        # construct choice
        choice = ChatCompletionChoice(
            message=ChatMessageAssistant(content=response[0], model=self.model_name, source="generate"),
            logprobs=None,
        )

        # return output
        return ModelOutput(
            model=self.model_name,
            choices=[choice],
            usage=ModelUsage(
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            ),
            time=0,
            metadata={"hidden_states": None},
        )

    # def collapse_user_messages(self) -> bool:
    #     """Overrides parent method. Need this for jinja template."""
    #     return True

    # def collapse_assistant_messages(self) -> bool:
    #     """Overrides parent method. Need this for jinja template."""
    #     return True

    def hf_chat(self, messages: list[ChatMessage], tools: list[ToolInfo]) -> list[dict[str, str]]:
        # convert to hf format
        hf_messages = copy.deepcopy(messages)

        hf_messages = message_content_to_string(hf_messages)
        # apply chat template
        assert self.interface.tokenizer.chat_template is not None
        # check for multiple user messages in the beginning from faulty rollback and remove first
        if len(hf_messages) > 1:
            if hf_messages[0].role == "user" and hf_messages[1].role == "user":
                hf_messages.pop(0)

        chat = [{"role": message.role, "content": message.content} for message in hf_messages]
        return chat  # pyright: ignore[reportReturnType]
