# NutShellGPU 后端流程配置

这份目录提供学生规格的配置覆盖、指标收集器修复和实测摘要。RTL、OpenROAD 阶段 Tcl、PDK 及工具使用 [NutShellGPUbackend 上游仓库](https://gitee.com/gpuap/NutShellGPUbackend)，实验固定在提交 `d832f3b098ce9b6c016bac0ff02836f5a28f78eb`。上游源码及流程继续适用各自的许可。

准备课程提供的 OpenLane 2024.09.22 镜像和一个独立的上游检出目录，然后从展示仓库根目录执行：

```bash
git clone https://gitee.com/gpuap/NutShellGPUbackend.git
git -C NutShellGPUbackend checkout d832f3b098ce9b6c016bac0ff02836f5a28f78eb
git -C NutShellGPUbackend apply ../nutshellgpu_backend/preserve-baseline-dir.patch
bash nutshellgpu_backend/run_openroad.sh NutShellGPUbackend
```

`student.conf` 通过上游的环境变量覆盖入口设置实际设计参数。补丁使指标收集器沿用配置指定的学生结果目录。运行脚本默认从头执行，并把输出写到容器内的 `/work/baseline_showcase`。可通过环境变量 `BASELINE_DIR` 指定另一个容器路径。

[阶段摘要](stage-summary.json)来自 H20 平台上的 CPU 端 EDA 实验。实测直接使用课程镜像中的 Nix 工具，容器配额为 2 核、10 GiB，阶段合计包含断点恢复前后成功完成的阶段。上面的 Docker 命令用于复现设计配置，工具启动与资源环境以服务器为准。最终详细布线违规为 0。学生配置跳过了最终 DRC/LVS，20 ns 时序目标未达到。
