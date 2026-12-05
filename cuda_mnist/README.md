# CUDA MNIST 构建与运行

Linux 需要 CUDA Toolkit、兼容的 C++ 编译器、GNU Make 及 Bash。CUDA 12.8 已构建 `sm_80`、`sm_86`、`sm_89`、`sm_90` 和 `sm_120` 的 V7/V8 目标。本地 RTX 5070 Ti（`sm_120`）完成了 V7 `fread` 和 V8 `mmap`、`pread` 的全测试集正确性核对。

| 版本 | 公开源码入口 | 运行选项 |
| --- | --- | --- |
| V7 均衡版 | [v7/v4_main.cu](v7/v4_main.cu) | `mmap` 或 `fread`，8 分块、双流 |
| V8 极限版 | [v8/benchmark.cu](v8/benchmark.cu) | `mmap` 或 `pread`，4 分块、双流 |

```bash
make -C cuda_mnist -j2 SM=90
bash cuda_mnist/run.sh --help
```

从仓库根目录运行，传入未压缩的官方测试集图片和标签文件。通过 `NVCC` 指定编译器可执行文件，`CUDA_LIB_DIR`、`CUDA_DRIVER_DIR` 可用于分目录安装。V8 默认用标量位打包，CPU 同时支持 AVX-512F 和 AVX-512BW 时可设 `AVX512=1`。这两个构建选项使用相同的位序和阈值。

`smoke` 模式用于验证完整请求和预测。`benchmark` 模式预热 100 次，连续执行 10,000 次请求，报告最快 1,000 次的均值。V7 的 `benchmark` 模式保留 H20 设备检查，并在临时目录写入本机测速结果。

### 源码与实测记录的对应关系

- **V7** 的 GPU 内核、预处理和分块实现来自归档的 H20 测速源码。公开入口增加了其他 GPU 的 smoke 检查，保留原有的 H20 正式计时路径。`mmap` 映射模式在程序参数内部称为 `zerocopy`。
- **V8** 保留归档的位打包卷积和 DP4A 分类核心。公开 driver [v8/benchmark.cu](v8/benchmark.cu) 提供可验证的映射和完整读取路径。两条路径都通过和历史预测逐张比对。公开版读取端使用单个 CPU 生产者，历史 H20 V8 记录使用两路 CPU 生产者。README 的 **0.22 ms / 0.62 ms** 是归档 H20 成绩，公开 driver 的运行结果会随硬件、读取实现及编译选项变化。
- 模型目录保存同一 4×8 CNN 的权重和两个版本各自的 10,000 个小端 int32 预测类别。测试标签需要调用者提供。
