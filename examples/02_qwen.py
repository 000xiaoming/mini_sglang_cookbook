"""Run a real Qwen3 request and optionally trace its Mini-SGLang batches."""
import argparse
from pathlib import Path

import torch
from minisgl.core import SamplingParams
from minisgl.llm import LLM

MODEL = Path("/work/models/Qwen3-0.6B")


class TracedLLM(LLM):
    def _forward(self, forward_input):
        batch = forward_input.batch
        before = [req.extend_len for req in batch.reqs]
        result = super()._forward(forward_input)
        for req, inputs in zip(batch.reqs, before):
            print(f"{batch.phase:7}  new_inputs={inputs}  cached_after={req.cached_len}"
                  f"  length_after={req.device_len}  remaining={req.remain_len}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="中国的首都是哪里？请只回答城市名。")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Skip the Qwen chat template")
    parser.add_argument("--ignore-eos", action="store_true", help="Always run the requested number of steps")
    args = parser.parse_args()
    if not (MODEL / "model.safetensors").is_file():
        parser.error("Run ./sg fetch first.")
    if not 1 <= args.max_tokens < 2048:
        parser.error("--max-tokens must be between 1 and 2047")

    cls = TracedLLM if args.trace else LLM
    llm = cls(str(MODEL), dtype=torch.bfloat16, attention_backend="fi",
              max_running_req=4, max_seq_len_override=2048, max_extend_tokens=2048,
              num_page_override=4096, page_size=1, cuda_graph_max_bs=0)
    try:
        print(f"GPU: {torch.cuda.get_device_name()} | PyTorch {torch.__version__} | Qwen3-0.6B BF16")
        prompt = args.prompt
        if not args.raw:
            prompt = llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        token_ids = llm.tokenizer.encode(prompt)
        if not token_ids or len(token_ids) + args.max_tokens > 2048:
            parser.error("Use a nonempty input and keep input + output within 2048 tokens")
        params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=args.ignore_eos)
        result = llm.generate([token_ids], params)[0]
        print("输入：", args.prompt)
        print("输出：", result["text"])
        print(f"输入 {len(token_ids)} tokens，返回 {len(result['token_ids'])} tokens")
        if not result["token_ids"]:
            raise RuntimeError("No output tokens returned")
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
