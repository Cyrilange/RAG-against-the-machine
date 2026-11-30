"""Load Qwen locally and generate answers within a token budget."""

from collections.abc import Sequence
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_CONTEXT_TOKENS = 2048
DEFAULT_NEW_TOKENS = 96
INITIAL_CODE_PROMPT_TOKENS = 1024
NO_ANSWER = "I could not find the answer in the retrieved excerpts."
SYSTEM_PROMPT = (
    "Give the shortest complete answer supported by the excerpts. For an "
    "exact value or command, copy it. For a branch, trace the condition "
    "literally. For example, in Python, 'if not busy: return start()' "
    "followed by 'else: return wait()' means False returns start() and "
    "True returns wait(). Use the identifiers from the actual source in "
    "your answer. Answer in the question's language. If the evidence is "
    f"missing, reply only: {NO_ANSWER}"
)


class QwenGenerator:
    """Reuse one Qwen model and tokenizer across a batch."""

    def __init__(
        self, model_name: str, max_context_tokens: int, max_new_tokens: int,
    ) -> None:
        """Load the model and reserve room for generated tokens."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype="auto", use_safetensors=True,
        )
        self._model.eval()
        model_context = self._model.config.max_position_embeddings
        self._input_budget = min(max_context_tokens, model_context)
        self._input_budget -= max_new_tokens
        self._max_new_tokens = max_new_tokens
        if self._input_budget <= 0:
            raise ValueError("The token budget leaves no room for the prompt")

    def answer(
        self, question: str, excerpts: Sequence[str], *,
        primary_source_is_code: bool = False,
    ) -> str:
        """Answer from ranked evidence, focusing the first pass for code."""
        selected: list[str] = []
        compact_inputs = None
        inputs = None
        for excerpt in excerpts:
            candidate = self._encode_prompt(question, [*selected, excerpt])
            token_count = candidate.input_ids.shape[1]
            if token_count <= self._input_budget:
                selected.append(excerpt)
                inputs = candidate
                if primary_source_is_code and (
                    token_count <= INITIAL_CODE_PROMPT_TOKENS
                ):
                    compact_inputs = candidate
        if inputs is None:
            return NO_ANSWER
        if compact_inputs is not None and compact_inputs is not inputs:
            answer = self._generate(compact_inputs)
            if answer != NO_ANSWER:
                return answer
        return self._generate(inputs)

    def _generate(self, inputs: Any) -> str:
        """Decode a single grounded answer from a tokenized prompt."""
        import torch

        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        prompt_length = inputs.input_ids.shape[1]
        answer_tokens = output[0, prompt_length:]
        answer = str(self._tokenizer.decode(
            answer_tokens, skip_special_tokens=True,
        )).strip()
        return answer or NO_ANSWER

    def _encode_prompt(self, question: str, excerpts: Sequence[str]) -> Any:
        """Format and tokenize a prompt in Qwen's non-thinking mode."""
        context = "\n\n".join(excerpts)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Excerpts:\n{context}\n\nQuestion: {question}",
            },
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        return self._tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False,
        )
