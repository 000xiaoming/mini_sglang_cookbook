"""观察未分块、无前缀复用的普通生成。只算长度，不加载模型。"""
import argparse


def trace(prompt_len: int, max_tokens: int):
    if prompt_len < 1 or max_tokens < 1:
        raise ValueError("输入长度和生成数量都必须大于 0")
    cached_len = 0
    device_len = prompt_len
    max_device_len = prompt_len + max_tokens

    while device_len < max_device_len:
        # 新输入的位置是 [cached_len, device_len)，右端不包含在内。
        phase = "prefill" if cached_len == 0 else "decode"
        extend_len = device_len - cached_len

        # 对照 Req.complete_one()。新采出的 token 要到下一轮才参与计算。
        cached_len = device_len
        device_len += 1
        yield phase, extend_len, cached_len, device_len, max_device_len - device_len


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-len", type=int, default=4, help="输入 token 数")
    parser.add_argument("--max-tokens", type=int, default=3, help="生成 token 数，忽略 EOS")
    args = parser.parse_args()
    if min(args.prompt_len, args.max_tokens) < 1:
        parser.error("两个参数都必须大于 0")

    print("step  phase    new_inputs  cached_after  length_after  remaining")
    for i, (phase, inputs, cached, length, left) in enumerate(
        trace(args.prompt_len, args.max_tokens), start=1
    ):
        print(f"{i:4}  {phase:7}  {inputs:10}  {cached:12}  {length:12}  {left:9}")
