"""用整数模拟一个请求每轮的长度变化。无需模型或 GPU，不生成文字。"""
import argparse


def trace(prompt_len: int, max_tokens: int):
    """每轮给出阶段、新输入数、已缓存长度、序列总长和剩余生成数。"""
    if prompt_len < 1 or max_tokens < 1:
        raise ValueError("输入和新增的 token 数都必须大于 0")

    # 以 4 个输入、再生成 3 个为例。起初已算完 0 个，已有 4 个，目标共 7 个。
    cached_len = 0
    device_len = prompt_len
    max_device_len = prompt_len + max_tokens

    while device_len < max_device_len:
        # 轮前：第一轮有 4 个要读。以后的每轮只新增 1 个要读。
        phase = "prefill" if cached_len == 0 else "decode"
        extend_len = device_len - cached_len

        # 对照 Mini-SGLang 的 Req.complete_one()。刚选出的 token 下一轮才会读。
        cached_len = device_len
        device_len += 1
        remaining = max_device_len - device_len
        yield phase, extend_len, cached_len, device_len, remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-len", type=int, default=4, help="开始时已有几个 token（默认 4）")
    parser.add_argument("--max-tokens", type=int, default=3, help="最多再生成几个 token（默认 3）。模拟中不会提前停止")
    parser.add_argument("--table", action="store_true", help="改用英文列名的紧凑表格，数字含义见第 1 课")
    args = parser.parse_args()
    if min(args.prompt_len, args.max_tokens) < 1:
        parser.error("输入和新增的 token 数都必须大于 0")

    if args.table:
        print("step  phase    new_inputs  cached_after  length_after  remaining")
    else:
        print("长度模拟。用数字表示 token 数量，不运行模型。")
        print(f"起点有 {args.prompt_len} 个，计划再生成 {args.max_tokens} 个，"
              f"目标共 {args.prompt_len + args.max_tokens} 个。")

    for step, row in enumerate(trace(args.prompt_len, args.max_tokens), start=1):
        phase, inputs, cached, length, left = row
        if args.table:
            print(f"{step:4}  {phase:7}  {inputs:10}  {cached:12}  {length:12}  {left:9}")
        else:
            action = "读入提示词" if phase == "prefill" else "读入上一轮的输出"
            print(f"第 {step} 轮（{phase}）{action}，本轮新读 {inputs} 个，累计算完 {cached} 个。")
            print(f"  又选出 1 个，序列现在共 {length} 个，还需生成 {left} 个。")

    if not args.table:
        print("最后选出的 1 个还没送回模型，所以总长度比已算完的数量多 1。")


if __name__ == "__main__":
    main()
