"""Optional V6 generation mode over the team's original TicketTriage."""
import json

import torch

from pipeline import TicketTriage
from rag_policy import BINARY, document_blocks, validate_actions

MODEL = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RERANKER = "BAAI/bge-reranker-base"
CE_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"


class ControlledTicketTriage(TicketTriage):
    def __init__(self, models_dir, articles_path, generator_device="cuda:0",
                 use_generator=True, use_reranker=True):
        super().__init__(models_dir, articles_path, device="cpu",
                         generator_device=generator_device,
                         use_generator=False, use_reranker=False)
        if use_reranker:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANKER, revision=CE_REVISION, device="cpu")
        self.use_generator = use_generator
        if use_generator:
            self._load_controlled_generator()

    def _load_controlled_generator(self):
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        device = torch.device(self.generator_device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Controlled mode requires a CUDA GPU")
        self.generator_tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
        if self.generator_tokenizer.pad_token_id is None:
            self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token
        self.generator = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, revision=MODEL_REVISION, dtype=torch.float16,
            device_map={"": self.generator_device}, low_cpu_mem_usage=True,
            use_safetensors=True).eval()
        if not self.generator.get_input_embeddings().weight.is_cuda:
            raise RuntimeError("Controlled generator is not on GPU")

    def _generate_controlled(self, user):
        tokenizer = self.generator_tokenizer
        messages = [{"role": "system", "content": BINARY}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.generator_device)
        length = inputs["input_ids"].shape[1]
        if length + 220 > 4096:
            return None
        with torch.inference_mode():
            output = self.generator.generate(**inputs, max_new_tokens=220, do_sample=False,
                                             pad_token_id=tokenizer.pad_token_id,
                                             temperature=None, top_p=None, top_k=None)
        return tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()

    def _ask(self, text, candidates):
        articles = [self.by_id[c["article_id"]] for c in candidates]
        if not articles:
            return {"article_id": None, "answerable": False, "draft": "", "reason": "empty_pool"}
        user = f"Conversation:\n(none)\nCurrent customer message:\n{text}\nArticles:\n"
        user += json.dumps(document_blocks(articles), ensure_ascii=False)
        raw = self._generate_controlled(user)
        if raw is None:
            return {"article_id": None, "answerable": False, "draft": "", "reason": "context_limit"}
        result = validate_actions(raw, articles, four=False)
        answerable = result["reaction"] == "answer"
        return {"article_id": result["article_id"], "answerable": answerable,
                "draft": result["draft"] if answerable else "",
                "reason": ", ".join(result["step_ids"]) if answerable else
                          ("no_supported_steps" if result["status"] == "accepted" else result["status"])}
