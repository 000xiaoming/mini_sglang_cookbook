# Mini-SGLang 单卡推理手册

假设模型读入 `A B C D`，再写出 `E F G`。看起来已经有 7 个 token，为什么缓存里只有 6 个位置？从这个例子出发，我们先认清各个文件的分工，再用纸笔推算，最后让真正的 Qwen3 验证。

## 从这里开始

| 顺序 | 读这一课能弄明白什么 | 可以打开的文件 |
| --- | --- | --- |
| [00 · 认识 Mini-SGLang 源码目录](docs/00-source-map.md) | 官方源码、教学脚本和模型权重各放在哪里？谁在记录一次请求的进度？ | `mini-sglang/python/minisgl/core.py` |
| [01 · 跟着一个请求走三轮](docs/01-first-token.md) | 为什么第一轮就能得到 E？怎么看懂输出的六列？两个参数分别控制什么？ | [01_trace.py](examples/01_trace.py) 只算长度 |
| [02 · 观察真实 Qwen3 推理](docs/02-qwen.md) | 用同一组输入，对照显卡上的真实推理过程 | [02_qwen.py](examples/02_qwen.py) 运行模型 |

**第一次读，从 [00](docs/00-source-map.md) 开始。** 前两课不需要安装依赖。已经看到 `1 prefill 4 4 5 2` 这一行，可以直接看[逐列解释](docs/01-first-token.md#现在看懂终端的六列)。

## 后续实验计划

| 顺序 | 想弄明白的问题 | 最小实验 |
| --- | --- | --- |
| 03 | 两个请求谁先结束？ | 让两个请求分别生成 1 和 3 个 token，跟踪 Batch 成员 |
| 04 | token 的 K、V 写到了哪里？ | 从位置索引追到页表与 `out_loc` |
| 05 | 同一段提示词会被算两遍吗？ | 对比两次请求的缓存命中长度 |
| 06 | 为什么 CPU 可以提前准备下一批？ | 对照 `normal_loop` 和 `overlap_loop` 的时间线 |

## 对照源码

本书锁定 [Mini-SGLang 9a91cfa](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2)。点击章节里的行号可直接阅读。若在本地跟读，建议把官方源码和本书放在同级目录，分别管理版本。

```text
inference-dev/
├── mini-sglang/            官方项目，阅读源码、运行模型
└── mini_sglang_cookbook/   本书，存放笔记与实验
```

在本书目录运行 `git -C ../mini-sglang rev-parse --short HEAD` 可查看本地源码版本。后续若更新上游，请以链接中的固定版本为准。
