# GPU 推理优化与芯片后端设计

本项目用手写 CUDA 优化 MNIST 推理，并基于 NutShellGPU 开源设计完成从 RTL 到 GDS 的芯片后端流程。两项实验均在配备 NVIDIA H20 的平台上验证。

## 目录

| 路径 | 内容 |
| --- | --- |
| [`cuda_mnist/v7/`](cuda_mnist/v7/) | V7 均衡版，包含卷积、文件映射、双流流水线和测速入口 |
| [`cuda_mnist/v8/`](cuda_mnist/v8/) | V8 极限版，包含位打包、卷积查表、DP4A 和两种读取路径 |
| [`cuda_mnist/model/`](cuda_mnist/model/) | 17 KB 冻结权重与 V7、V8 的逐张参考预测 |
| [`nutshellgpu_backend/`](nutshellgpu_backend/) | OpenROAD 配置覆盖、收集器补丁和实测阶段摘要 |

## 手写 CUDA CNN 推理优化（NVIDIA H20）

**主推 V7 均衡版**（97.88%、0.32 ms/万张、24×）。精度要求允许时，可用 V8 文件映射路径取得更短延迟（96.14%、0.22 ms/万张、34×）。

| 版本 | MNIST 官方测试集准确率 | H20 延迟（ms/万张） | 相对 8×16 基线 |
| --- | ---: | --- | ---: |
| FP32 高精版 | **99.54%** | 原生 CUDA 准确率验证 | — |
| 早期 8×16 基线 | 98.80% | 7.50 ms（`fread`，正式记录） | 1.0× |
| 早期 8×8 候选 | 98.25% | 1.57 ms（`fread`，开发测试 C2） | 4.8× |
| **V7 均衡版** | **97.88%** | **0.32 ms**（`mmap` 文件映射） | **24×** |
| V8 极限版 | 96.14% | **0.22 ms**（`mmap` 文件映射），**0.62 ms**（`pread` 完整读取） | 34×（`mmap`） |

V7 比 V8 的文件映射版本多判对 **174 张**，每万张多用 **0.10 ms**。正式记录在同一进程预热 100 次后测量 10,000 次请求，取最快 1,000 次的均值。每次请求从打开测试文件计时，直到全部预测返回 CPU。8×8 开发记录的 C2 组测了 500 次请求，取最快 50 次的均值。加速比按未舍入的耗时计算，包含网络结构与文件读取路径的差异。

优化从压缩网络通道、减少中间特征图访存开始。V8 进一步使用位打包输入、首层卷积查表和 INT8 DP4A 分类器，并把输入分为 4 块，通过双 CUDA stream 异步重叠传输与计算。V8 的 `mmap` 路径每次实际消费的原始输入从完整读取的 **7.84 MB** 降到 **5.76 MB**（约少 **27%**），打包后送往 GPU 的输入为 **0.72 MB**。`pread` 路径每次完整读取原始文件后再打包。

![CUDA CNN 推理精度与延迟演进](cuda-inference-pareto.png)

### 编译与验证

在 Linux、CUDA Toolkit 和 GNU Make 环境下运行。H20 默认使用 `sm_90`。Ampere 选择 `SM=80` 或 `SM=86`，Ada 选择 `SM=89`，Makefile 会把它传给 `nvcc -arch=sm_XX`。[NVIDIA 编译参数文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-architecture)

```bash
make -C cuda_mnist -j2 SM=90

# 指向自行下载并解压的官方 MNIST 测试集
MNIST_DIR=/path/to/mnist
SM=90 bash cuda_mnist/run.sh v7 mmap smoke "$MNIST_DIR/t10k-images-idx3-ubyte" "$MNIST_DIR/t10k-labels-idx1-ubyte"
SM=90 bash cuda_mnist/run.sh v8 pread smoke "$MNIST_DIR/t10k-images-idx3-ubyte" "$MNIST_DIR/t10k-labels-idx1-ubyte"
```

`run.sh` 会按需编译。V8 也可选 `mmap`，V7 还支持 `fread`。两版都对照测试标签和参考预测检查全部 10,000 张图。换用其他 GPU 时设定对应的 `SM`，先运行 `smoke`。构建配置与历史记录的对应关系见 [CUDA 运行说明](cuda_mnist/README.md)。

## NutShellGPU 芯片后端设计（OpenROAD + sky130A）

流程从 RTL 综合跑到布局布线，并导出带模块标注的 GDS。本次综合得到 **24,275 个单元**，详细布线结束时剩余违规 **0**。H20 平台上 CPU 端 EDA 流程的各成功阶段合计 **9,723 秒**，其中详细布线占 **97.94%**。总耗时包含断点恢复前后成功完成的阶段。本次配置跳过了最终 DRC/LVS，20 ns 时序目标未达到。

下图由 KLayout 从实验生成的 GDS 导出。标注显示 `nsm` 核心、`scoreboard`、`simt_stack` 和顶层胶合逻辑的实例范围。

![NutShellGPU 完整 GDS 版图](nutshellgpu-gds-layout.png)

配置、运行步骤和指标见 [NutShellGPU 后端流程](nutshellgpu_backend/README.md)。仓库原创代码采用 [MIT](LICENSE) 许可。NutShellGPU、OpenROAD 与 PDK 通过上游环境使用，各自保留原有许可。
