# Mini-SGLang 单卡推理手册

从一次请求开始，沿着 Python 调度循环，追到 GPU 读写 KV Cache 的位置。每一课先猜结果，再运行一个小实验，最后翻到对应的源码。

## [第 1 课 · 生成 3 个 token，需要几轮计算？](docs/01-first-token.md)

在本仓库根目录运行，Python 3.10 及以上即可。第一个实验只模拟请求长度，无需安装 PyTorch、启动 Docker 或下载模型。

```bash
python3 examples/01_trace.py
python3 examples/01_trace.py --max-tokens 1
```

## [第 2 课 · 单卡运行 Qwen3-0.6B](docs/02-qwen.md)

首次使用请先按[环境准备说明](docs/02-qwen.md#第一次准备)下载上游源码、构建 Docker 镜像并校验模型。准备好后，在本仓库根目录运行下面的实验。

```bash
./sg run "中国的首都是哪里？请只回答城市名。" --trace
./sg run "A B C D" --raw --trace --max-tokens 3 --ignore-eos
```

先看模型的回答，再用第二条命令把每轮的输入数量、缓存长度和第 1 课对起来。示例读取本地模型，由 Mini-SGLang 调度，使用 FlashInfer 在 GPU 上执行。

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
