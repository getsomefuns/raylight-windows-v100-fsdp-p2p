# Raylight Windows 双 V100 FSDP + CUDA P2P

[简体中文](README.md) | [English](README_EN.md)

1.19.2（2026-11-30）：修复 Windows 内存记录器定期扫描进程工作集引起的双卡采样掉速。仍记录内存和显存，FSDP CPU 卸载和现有启动参数不变。见[实测及更新说明](docs/releases/2026-11-30-windows-memory-recorder.zh-CN.md)。

1.19.1（2026-11-26）：适配 MiniMax H3 Director 官方基线 `3cbc048`，保留本地缓存检查、导出保尾和人脸跟踪补丁。支持新版 SelfLift 接续分块修复与分段导出编号；原有双卡和启动方式不变。见[中文升级说明](docs/releases/2026-11-26-director-3cbc048.zh-CN.md)和[Director 补丁重放说明](patches/director/README.md)。

上一版 1.19.0 的官方 ComfyUI 核心及双卡 RelayVSR Flash 迁移见[升级说明](docs/releases/2026-11-24-relayvsr-production-migration.zh-CN.md)和[实测报告](docs/reports/2026-11-24-relayvsr-production-migration.zh-CN.md)。

1.18.5 修复压缩时间曲线模型的 BF16/FP16 时间表与 FP32 插值系数冲突。只将小型时间表临时转为 FP32，不改变模型主体精度或现有工作流。辅助张量核查、回归范围及使用说明见 [中文发布说明](docs/releases/2026-10-31-h3-adaln-curve-dtype.zh-CN.md)。

> **实验性 Preview**
> 面向原生 Windows、双 Tesla V100-SXM2-16GB、TCC 与 NVLink 的 Raylight
> FSDP2 权重分片与 CUDA IPC/P2P 通信分支。

本项目在上一阶段 Windows P2P/Ulysses 实现的基础上，增加了 FSDP2 所需的
`all_gather_into_tensor` CUDA 数据路径。经过验证的 LTX 2.3 Diffusion Model
会在两张 V100 之间真正分片；聚合权重和 Ulysses 张量通过 CUDA IPC、跨进程
CUDA Event 与 GPU P2P/NVLink 传输。Gloo/TCPStore 仍只负责初始化、建组和控制面。

在此基础上，分支现已验证 LTX 2.3 与 MiniMax H3 Diffusion Model 的 Windows 双卡 FSDP 路径，并为 MiniMax H3 提供可直接载入的 Turbo8 I2V 和 Turbo4 REF2VA 工作流。

1.18.4 修复 Director 静音输出经 `CreateVideo → SaveVideo` 时，PyAV 对零长度音频抛出 `Cannot allocate memory` 的问题。Raylight 将空音频补为对应片段等长的 CPU 静音，正常音频直接透传。保留现有 AUDIO 连线即可使用；详见 [1.18.4 中文发布说明](docs/releases/2026-10-23-director-empty-audio-save.zh-CN.md)。

1.18.3 修复 15 秒长参考视频在 SelfLift 高分辨率 Ulysses Attention 中，由共享 QKV 底层存储和额外完整 `all_to_all` 输出叠加导致的 OOM。MiniMax H3 现在分块投影到独立 Q/K/V 存储，Windows 双 rank CUDA P2P 原位复用通信布局，并让密集 xFormers 输出复用已消费的 Query。362 帧、768×1344 真机验收在高分辨率序列约 233,224 时成功输出；整卡观察峰值为 16,083/16,213 MiB。新增的全生命周期记录器统一保存系统 commit、进程私有内存、PyTorch allocator 和整卡显存 JSONL。该版本解决容量稳定性，不是速度优化；详见 [1.18.3 中文发布说明](docs/releases/2026-10-23-long-reference-oom-memory-recording.zh-CN.md)。

1.18.2 修复 MiniMax H3 FP8 模型配合 FSDP CPU offload 时，量化分片先搬到 CUDA、随后立即搬回 CPU，可能在 `comfy_kitchen QuantizedTensor.cpu()` 中触发 Windows `0xC0000005 access violation` 并使 Ray worker/raylet 一起退出的问题。CPU-offload 路径现在直接在 CPU 构造本 rank 分片，只转换 DTensor 外壳，不再执行大型量化权重的 CUDA→CPU 回拷。真实 REF2VA FP8 checkpoint + 0.65 Turbo4 LoRA 双 V100 预检完成 684 个 FSDP wrapper，P2P 约 60.10 GiB/s；全量测试为 `800 passed, 35 subtests passed`。详见 [1.18.2 中文发布说明](docs/releases/2026-10-19-windows-fsdp-quant-cpu-offload-fix.zh-CN.md)。

1.18.1 修复 Windows 长时间多段 Director 任务在反复加载 15.7GB NVFP4 Text Encoder 后，可能于后续片段直接以 `0xC0000005 access violation` 退出的问题。Windows TP2 Text Encoder 的 embedding、视觉塔和 50 层语言主干现在逐张量读取到自有 CPU buffer，不再通过 `safetensors.safe_open()` 为整个 checkpoint 建立 mmap；Linux 保持原生 mmap 路径。真实双 V100 探针已通过纯文本与 REF2VA 视觉输入，峰值约 7.35 GiB/卡，关闭后约 17–25 MiB。模型数值、TP2 分片、注意力、FSDP 和采样数学均未改变。详见 [1.18.1 中文发布说明](docs/releases/2026-10-19-windows-text-encoder-non-mmap-fix.zh-CN.md)。

1.18.0（O15.2）把 MiniMax H3 Director 的标准 `VAEDecode` VideoVAE 时间块分配给 GPU0 主进程与 GPU1 Ray worker 并行执行。107 帧、1920×1088 的官方 ComfyUI `vae.decode()` 对照从 65.78 秒降到热态 39.79 秒（1.653×、减少 39.51%），五次双卡运行均通过逐轮质量门禁；输出与原生结果逐元素一致。Director 两段实机回归的两次解码为 9.191/9.210 秒，输出 864×480、24 fps、146 帧。功能在 Ray MODEL 代理的 Director 执行作用域内自动启用，异常或不支持路径原生回退；AudioVAE 和 SelfLift 内部直接解码仍保持原生路径。全量测试为 `797 passed, 35 subtests passed`。详见 [1.18.0 中文发布说明](docs/releases/2026-10-18-o15.2-dual-v100-mmh3-vae-decode.zh-CN.md)和[O15.2 测试记录](docs/testing/minimax-h3/O15_2_DUAL_V100_VAE_DECODE_2026-10.zh-CN.md)。

1.17.1（O15.1）把已验证的 MiniMaxH3Director 坐标更新到官方 `4c6245e`。上游相对 `8151b29` 只有一个前端提交：导演包导入/导出现在显示上传、解压、打包、下载和写入时间轴进度；采样、Refine、SelfLift、FaceRefine、VAE 和缓存契约均未改变，因此 Raylight 不增加新的采样分支。本机两段双卡回归完成 146 帧、864×480、24 fps 输出，两卡峰值利用率 99%/97%，全量测试为 `769 passed, 35 subtests passed`。本版不缩短 VideoVAE 神经网络解码；PR #182 只优化解码后的段间 opening-grade 匹配。详见 [1.17.1 中文发布说明](docs/releases/2026-10-18-o15.1-mmh3director-4c6245e.zh-CN.md)和[O15.1 测试记录](docs/testing/minimax-h3/O15_1_MMH3DIRECTOR_4C6245E_2026-10.zh-CN.md)。

1.17.0（O15）把 MiniMaxH3Director 兼容坐标从官方 `576424f` 更新到 `8151b29`。新版 Director 的 Refine 对齐、FL2V 选择运行/续接修复、FFV1 无损缓存、自定义缓存目录、真实音频采样率、分段清理和 UI 更新均可与现有双卡代理共存。Raylight 额外实现了分段 LoRA 描述符桥：主进程不加载权重，当前片段的 LoRA 栈会传给两个 FSDP worker 并只应用于本次临时模型克隆，不污染下一片段或基础模型。两段真机测试完成 864×480、24 fps、146 帧输出，146/146 帧唯一；详见 [1.17.0 中文发布说明](docs/releases/2026-10-12-o15-mmh3director-8151b29.zh-CN.md)和[O15 测试记录](docs/testing/minimax-h3/O15_MMH3DIRECTOR_8151B29_2026-10.zh-CN.md)。

1.16.1 修复 MiniMaxH3Director 多段生成中，旧 FSDP `ModelPatcher` 克隆在清理或 Python 回收时误删新一段活动 `current_patcher` 的生命周期竞争。典型症状是前几段成功，到后续 SelfLift 高清阶段在 `prepare_state` 前报 `NoneType`。清理逻辑现在只允许当前所有者解除自身引用；模型精度、FSDP/P2P 数据路径和采样数学均未改变。Director 的 `confirm_first_pass=true` 仍按官方语义推迟 Refine/FaceRefine 到确认后的下一次执行。详见 [1.16.1 中文发布说明](docs/releases/2026-10-12-multisegment-patcher-lifecycle-fix.zh-CN.md)。

1.16.0（O14）把 MiniMaxH3Director 兼容坐标更新到官方 `576424f`，新增 SelfLift 两阶段状态回传、零噪声/固定噪声转发，并修复“画面正常但音频全是杂音”：Ray MODEL 代理现在完整复刻 MiniMaxH3 AV 的音频 flow 尺度（默认 `12/3=4`）。完整 SelfLift + SOL + Refine 双卡实测为 864×480、124 帧、24 fps，端到端 288.55 秒，音频 NaN/Inf 为 0，124/124 帧唯一。详见 [1.16.0 中文发布说明](docs/releases/2026-09-21-o14-mmh3director-576424f-selflift.zh-CN.md)和[O14 测试记录](docs/testing/minimax-h3/O14_MMH3DIRECTOR_576424F_SELFLIFT_2026-09.zh-CN.md)。

1.15.0（O13）适配 MiniMaxH3Director `19b6a73`：Director 自带 Refine、连续段逐步 remask、Refine 空间分块与逐步实时预览现在都会进入双 V100 worker，而不是静默丢失。新版 `shift_cache` 参数被显式接收，但主进程代理缓存不会跨进程序列化；远端权重仍由 Raylight 生命周期管理。Refine 分块用于降低显存，显存足够时关闭通常更快；实时预览只由 rank 0 经容量为 1 的非阻塞队列回传，关闭预览时不创建传输通道。详见 [1.15.0 中文发布说明](docs/releases/2026-09-12-o13-mmh3director-19b6a73-full-compatibility.zh-CN.md)和[O13 测试记录](docs/testing/minimax-h3/O13_MMH3DIRECTOR_19B6A73_2026-09.zh-CN.md)。

1.14.0（O12）把推荐运行时升级到 Python 3.12.10 + PyTorch 2.12.0+cu126，并新增对 TE-Speed 3.3 与 Sol-Attn V100 的可选 worker 内重放桥。现有工作流默认不启用任何第三方加速；插入节点后，patch 会从 Director MODEL 代理传到两个真实 FSDP worker。5.17 秒、864×480 REF2VA 热启动矩阵中，Sol 将 4/8 步采样分别从 85.23/170.90 秒降到 69.28/138.06 秒，约快 19%；TE 在该短轨迹中没有稳定独立收益。Python312 全量回归为 `725 passed` 与 `35 subtests passed`。详见 [1.14.0 中文发布说明](docs/releases/2026-09-10-o12-python312-torch212-h3-acceleration.zh-CN.md)和[O12 测试汇总](docs/testing/minimax-h3/O12_PYTHON312_H3_ACCELERATION_2026-09.zh-CN.md)。

1.13.1 是 O11 上的 MiniMaxH3Director 兼容补丁。它同时保留旧版 `d655912` 的 `comfy.sample.sample()` 桥，并适配新版 `b8f721c` 改用的 `sample_single_stage → BasicGuider/CFGGuider → SamplerCustomAdvanced` 路径；官方 MiniMax AV `NestedTensor`、外接 SIGMAS、`apply_shift` 及 Director 的采样参数均可正确传给双 V100 worker，远程失败也不会静默退回 GPU0。全量自动化测试为 `701 passed`，新版 Director 双卡实机冒烟验证完成 56 帧、864×480、24 fps 输出，两张 GPU 均达到 100% 利用率。此次补丁没有修改 Director、ComfyUI 核心、模型精度、FSDP 或 P2P 数据路径。详见 [1.13.1 中文发布说明](docs/releases/2026-09-03-mmh3director-b8f721c-compatibility.zh-CN.md)。

1.13.0（O11）修复长多模态 Text Encoder 中 SDPA 回退数学注意力和平方遮罩导致的 OOM。专用双卡 Loader 新增独立的 `AUTO`、`XFORMERS_GQA`、`TORCH_EFFICIENT`、`MATH_DEBUG` 路由；目标 V100 上 AUTO 选择 xFormers GQA。15 秒视频、7 张不同图片和 7000 字符提示词展开为 24,236 序列并完整通过，冷/热为 112.94/112.55 秒。追加的 Diffusion 生命周期优化又让用户真实 15 秒、365 帧、0.4 MP、7图+1视频+1音频 REF2VA Turbo4 完整生成：采样由 1999.41 秒降至 1456.12 秒，采样期整卡峰值由 16215/16230 MiB 降至 13005/12873 MiB，输出365帧且可解码。0.6 MP 仍未验收通过。详见 [O11 中文发布说明](docs/releases/2026-09-o11-text-encoder-efficient-attention.zh-CN.md)和[测试汇总](docs/testing/minimax-h3/TEXT_ENCODER_EFFICIENT_ATTENTION_O11_2026-09.zh-CN.md)。

1.12.0（O10）新增显式可选的 MiniMax H3 Qwen3-VL-32B NVFP4 Text Encoder TP2 容量路径。GPU0 完成视觉塔预处理后，50 层语言主干的 7 个 Linear 在两张 V100 上按张量维度分片并同时计算，层内 partial 通过 CUDA P2P/NVLink SUM 合并。正式验证中每卡峰值为 9.25/9.23 GiB，相比单卡 GPU0 峰值下降 31.9%；普通 I2V、REF2VA、Director 3 秒/5 秒和五段视频均通过数值与媒体质量验收。但 Text Encoder 冷/热中位数 27.17/26.91 秒，慢于单卡 20.76/10.37 秒，因此该能力只定级为默认关闭的实验性容量模式，不是推荐性能模式。详见 [O10 中文发布说明](docs/releases/2026-08-29-dual-v100-text-encoder-tp2.zh-CN.md)和[测试汇总](docs/testing/minimax-h3/DUAL_GPU_TEXT_ENCODER_TP2_2026-08.zh-CN.md)。

1.11.0（O9）把 Windows CUDA P2P 的 `all_to_all_single` 容量从“单次逻辑 payload 上限”改成固定显存预算：默认每 rank 只保留 `128 MiB` staging buffer，更大的 Ulysses/FSDP collective 会自动拆成多个 CUDA P2P 子块，不经过 CPU/Gloo，也不再要求用户按视频规格手工切换 256/512 MiB。历史 239,826,944 字节远端 payload、MiniMax H3 I2V/REF2VA、五段 Director + Refine 和 LTX 5 秒冷/热均已通过。详见 [O9 中文发布说明](docs/releases/2026-08-o9-adaptive-p2p-chunking.zh-CN.md)和[验收记录](docs/testing/windows-p2p/ADAPTIVE_CHUNKING_2026-08.zh-CN.md)。

1.10.2 完成单一源码治理加固：唯一可编辑 Git 工作树与 ComfyUI 纯部署副本严格分离，部署副本写入可核验的来源提交号；测试、FSDP 探针和基准工具同时支持正式工作树、`custom_nodes` 纯副本及干净 Git 克隆布局。Ray 的本地工作目录已移出节点源码树。详见 [1.10.2 中文发布说明](docs/releases/2026-08-28-single-source-hardening.zh-CN.md)。

1.10.1 修复 MiniMaxH3Director 多段续接同时带参考图时，Ray worker 内关键帧条件被参考图覆盖而产生的维度错位，并恢复续接关键帧和音频在目标时间轴中的位置。两段主采样与 Refine 已通过双 V100 实机验证。详见 [1.10.1 中文发布说明](docs/releases/2026-08-28-mmh3director-continuity-fix.zh-CN.md)。

1.10.0 新增显式可选的 `Ray MODEL Adapter (MMH3Director)`：保留 Director 单节点参数面板，同时把 Director 的扩散采样转交双 V100 FSDP/P2P Worker。t2v、i2v、fl2v、r2v、v2v、rv2v、同模型 Refine 和真实多段 R2V 均已实机通过。详见 [O8 中文发布说明](docs/releases/2026-08-22-o8-mmh3director-adapter.zh-CN.md)和[测试汇总](docs/testing/minimax-h3/MMH3DIRECTOR_ADAPTER_2026-08.zh-CN.md)。

MiniMax H3 O6 现已加入显式 `fp16_h3_safe` 模式：FP32 数值岛保护残差与敏感输出，主 Attention/MLP 分支使用 FP16。正式 I2V/REF2VA 采样分别达到 3.299×/3.416×，REF2VA 的当前最佳实验配置达到 3.714×；质量验收通过，但 4× 初始门槛尚未通过。完整的实装、资源数据和失败实验见[中文升级记录](docs/releases/2026-08-18-o6-minimax-h3-safe-fp16.zh-CN.md)与[英文升级记录](docs/releases/2026-08-18-o6-minimax-h3-safe-fp16.en.md)。

2026-08-19 的三档手工容量说明保留为历史记录；1.11.0 起默认改为 `128 MiB` 自动分块。`256/512 MiB` 仅作为高级性能对照，不再是运行较大工作流的必要条件。Rank/P2P 详细诊断仍默认关闭。

当前实现不是完整的 Windows NCCL，也不是通用 PyTorch `ProcessGroup`。它是针对
单机、双 rank、Windows V100 推理所需 collective 的定向兼容层。

## 上游与作者声明

本仓库是 [Raylight](https://github.com/komikndr/raylight) 的实验性分支，
上游项目由 **Komikndr / Micko Lesmana** 创建和维护。Raylight 使用 Ray 管理
ComfyUI 多 GPU worker，并结合 xDiT/xFuser、yunchang 和 FSDP 实现并行能力。

- 上游仓库：<https://github.com/komikndr/raylight>
- 本分支的上游基线：Raylight 1.9.0，提交
  `9a7c33d52b3d35e29f75ecff3c227de987f0d4cf`
- 当前分支版本：1.19.2；适配器前回退标签：`v1.9.0-pre-mmh3director`
- 许可证：Apache License 2.0
- 上一阶段 P2P/Ulysses 修改说明：[WINDOWS_P2P_CHANGES.md](WINDOWS_P2P_CHANGES.md)
- FSDP 修改说明：[WINDOWS_FSDP_CHANGES.md](WINDOWS_FSDP_CHANGES.md)
- FSDP 测试与验收：[docs/WINDOWS_V100_FSDP_TESTING.md](docs/WINDOWS_V100_FSDP_TESTING.md)
- P2P/Ulysses 历史测试：[docs/TESTING.md](docs/TESTING.md)
- MiniMax H3 O6 安全 FP16 升级记录：[中文](docs/releases/2026-08-18-o6-minimax-h3-safe-fp16.zh-CN.md) / [English](docs/releases/2026-08-18-o6-minimax-h3-safe-fp16.en.md)
- 启动脚本三档容量与日志开关更新：[中文](docs/releases/2026-08-19-launcher-controls.zh-CN.md) / [English](docs/releases/2026-08-19-launcher-controls.en.md)
- MiniMaxH3Director MODEL 适配器 1.10.0：[中文](docs/releases/2026-08-22-o8-mmh3director-adapter.zh-CN.md) / [English](docs/releases/2026-08-22-o8-mmh3director-adapter.en.md)
- MiniMaxH3Director 连续分段修复 1.10.1：[中文](docs/releases/2026-08-28-mmh3director-continuity-fix.zh-CN.md) / [English](docs/releases/2026-08-28-mmh3director-continuity-fix.en.md)
- 单一源码、部署与测试布局加固 1.10.2：[中文](docs/releases/2026-08-28-single-source-hardening.zh-CN.md) / [English](docs/releases/2026-08-28-single-source-hardening.en.md)
- O9 自适应 CUDA P2P 分块 1.11.0：[中文](docs/releases/2026-08-o9-adaptive-p2p-chunking.zh-CN.md) / [English](docs/releases/2026-08-o9-adaptive-p2p-chunking.en.md)
- O10 双 V100 Text Encoder TP2 1.12.0：[中文](docs/releases/2026-08-29-dual-v100-text-encoder-tp2.zh-CN.md) / [English](docs/releases/2026-08-29-dual-v100-text-encoder-tp2.en.md)
- O11 Text Encoder 高效注意力 1.13.0：[中文](docs/releases/2026-09-o11-text-encoder-efficient-attention.zh-CN.md) / [English](docs/releases/2026-09-o11-text-encoder-efficient-attention.en.md)
- MiniMaxH3Director `b8f721c` 兼容补丁 1.13.1：[中文](docs/releases/2026-09-03-mmh3director-b8f721c-compatibility.zh-CN.md) / [English](docs/releases/2026-09-03-mmh3director-b8f721c-compatibility.en.md)
- Python3.12/Torch2.12 与 H3 外部加速桥 1.14.0：[中文](docs/releases/2026-09-10-o12-python312-torch212-h3-acceleration.zh-CN.md) / [English](docs/releases/2026-09-10-o12-python312-torch212-h3-acceleration.en.md)
- MiniMaxH3Director `19b6a73` 完整兼容 1.15.0：[中文](docs/releases/2026-09-12-o13-mmh3director-19b6a73-full-compatibility.zh-CN.md) / [English](docs/releases/2026-09-12-o13-mmh3director-19b6a73-full-compatibility.en.md)
- 多段 FSDP patcher 生命周期修复 1.16.1：[中文](docs/releases/2026-10-12-multisegment-patcher-lifecycle-fix.zh-CN.md) / [English](docs/releases/2026-10-12-multisegment-patcher-lifecycle-fix.en.md)
- MiniMaxH3Director `576424f` / SelfLift 1.16.0：[中文](docs/releases/2026-09-21-o14-mmh3director-576424f-selflift.zh-CN.md) / [English](docs/releases/2026-09-21-o14-mmh3director-576424f-selflift.en.md)
- MiniMaxH3Director `8151b29` / 分段 LoRA 1.17.0：[中文](docs/releases/2026-10-12-o15-mmh3director-8151b29.zh-CN.md) / [English](docs/releases/2026-10-12-o15-mmh3director-8151b29.en.md)
- MiniMaxH3Director `4c6245e` 兼容认证 1.17.1：[中文](docs/releases/2026-10-18-o15.1-mmh3director-4c6245e.zh-CN.md) / [English](docs/releases/2026-10-18-o15.1-mmh3director-4c6245e.en.md)
- 双 V100 MiniMax H3 VideoVAE 解码 1.18.0：[中文](docs/releases/2026-10-18-o15.2-dual-v100-mmh3-vae-decode.zh-CN.md) / [English](docs/releases/2026-10-18-o15.2-dual-v100-mmh3-vae-decode.en.md)
- Windows 多段 Text Encoder 非 mmap 稳定性修复 1.18.1：[中文](docs/releases/2026-10-19-windows-text-encoder-non-mmap-fix.zh-CN.md) / [English](docs/releases/2026-10-19-windows-text-encoder-non-mmap-fix.en.md)
- Windows FSDP 量化 CPU-offload 原生崩溃修复 1.18.2：[中文](docs/releases/2026-10-19-windows-fsdp-quant-cpu-offload-fix.zh-CN.md) / [English](docs/releases/2026-10-19-windows-fsdp-quant-cpu-offload-fix.en.md)
- 长参考视频 Attention OOM 与内存记录 1.18.3：[中文](docs/releases/2026-10-23-long-reference-oom-memory-recording.zh-CN.md) / [English](docs/releases/2026-10-23-long-reference-oom-memory-recording.en.md)
- Director 静音保存兼容修复 1.18.4：[中文](docs/releases/2026-10-23-director-empty-audio-save.zh-CN.md) / [English](docs/releases/2026-10-23-director-empty-audio-save.en.md)

本项目保留上游许可证、版权与归属信息。Windows P2P 兼容层、测试、脚本和
文档是此分支新增的实验性工作，不代表上游作者对该 Windows 实现作出支持承诺。

## 项目定位

### 适合谁

本分支面向以下使用场景：

- 必须使用原生 Windows，不希望迁移到 WSL/Linux。
- 使用两张 Tesla V100-SXM2-16GB，并已切换到 TCC 模式。
- 两卡之间有可用 NVLink/CUDA P2P，希望 LTX 2.3 或 MiniMax H3 的 FSDP 权重聚合与序列并行
  通信实际走 GPU P2P，而不是通过 CPU 主存中转。
- 接受 Ray 在 Windows 上仍属于 Beta、功能与性能弱于 Linux + NCCL。
- 愿意固定经过验证的软件版本，并在运行工作流前执行完整自检。

### 它解决什么

- 让已验证的 LTX 2.3 与 MiniMax H3 Diffusion Model 持久权重分片保存在两张 16GB V100 上。
- 支持 MiniMax H3 FP8-scaled checkpoint、FSDP CPU offload、官方 Turbo LoRA、同 checkpoint 热复用和切换 checkpoint 时的 worker 回收。
- 为 FSDP2 的 CUDA `all_gather_into_tensor` 和 Ulysses 的
  `all_to_all_single` 提供专用 P2P 快速路径。
- 默认 128 MiB 固定 staging 显存预算；合法的大 collective 自动分块，逻辑 payload 不再决定持久 buffer 大小。
- 保留 Gloo 作为 Windows 可用的进程组、控制面和兼容回退。
- 启动时同时验证元素正确性和真实 P2P 带宽。
- 在配置不变时复用健康的 Ray worker，减少重复初始化开销。
- 提供真实 LTX 张量尺寸的正确性、故障和性能探针。

### 它不是什么

- 不是 yunchang 的替代或 fork。yunchang 仍负责 Ulysses attention 与张量拆分。
- 不是完整的 Windows NCCL 实现。
- 不是通用 PyTorch `ProcessGroup` 或完整的 ProcessGroupNCCL 替代。
- 不能把两张 16GB 显卡简单等同为一张透明的 32GB 显卡。
- 不会自动分片整个 ComfyUI 工作流；当前 FSDP 范围是通过 `RayUNETLoader`
  加载的 Diffusion Model。
- 当前不支持 GGUF + FSDP、多于两个 rank、多机和训练反向传播。

## RelayVSR 双 V100 Flash 与 Director 集成

迁移验收状态以[本次报告](docs/reports/2026-11-24-relayvsr-production-migration.zh-CN.md)为准。
需要包含原生 RelayVSR 的官方核心；本次固定 ComfyUI `2fcb6ce`（0.46.0），配套依赖见
[requirements-windows-v100-relayvsr.txt](requirements-windows-v100-relayvsr.txt)。只更新 Raylight，不能给旧核心补齐 VSR 后端。

VSR 关键帧采样仍是官方单卡路径，只有耗时的 Flash 解码窗口分配给两张 V100，同进程双 GPU 执行，保留 FP32 原版运算。
这不是 VSR FSDP、NCCL 或透明的 32GB 显存池。H3 采样仍走本分支原有双卡 FSDP/P2P。

### Director：推荐的紧凑工作流

1. 启动方式不变：运行环境根目录的 `start_raylight_p2p.ps1`，保持两张 CUDA 设备可见；升级后重启 ComfyUI 并强制刷新浏览器。
2. 载入[Director + 双卡 VSR 界面工作流](example_workflows/Minimax_H3_Director_DualV100_RelayVSR.json)。重新选择本机 H3 模型、编码器、VAE、Turbo4 LoRA，以及上游公开示例图 `Minimax_H3_REF2VA_Raylight.jpg`。
3. `Ray MODEL Adapter (MMH3Director)` 的 MODEL 接 Director；原生 `UNETLoader` 加载 `relayvsr_x2_lightx2v_int8_convrot.safetensors`，`VAELoader` 加载 `relayvsr_flash_vae_x2_fp32.safetensors`，两者接作者的 `MiniMax H3 Director RelayVSR` 参数节点，再把其 VSR 输出接 Director 的 `vsr`。
4. 模型分别放在 `models/diffusion_models`、`models/vae`（已映射的共享模型目录同样有效）。x4 时同时改为 `relayvsr_x4_int8_convrot.safetensors` 和 `relayvsr_flash_vae_x4_fp32.safetensors`，不能混配。
5. 先保持示例的固定种子 42、H3 四步／对应 Turbo4 LoRA、864×480、24fps、56 帧；VSR 固定种子 42、一步、euler/simple、CFG/denoise/detail 均为 1。不需要额外的独立 VSR 解码节点或第二个 RayInitializer。

Raylight 自动在 VSR 开始前取得现有两个 H3 worker 的独占 GPU 租约，卸载非活跃显存；原生 VSR 采样和双卡 Flash 完成、清理后再交回 H3。
不会为每段销毁 Ray workers，也不删除一采 AV／分段缓存。默认不保留 Flash GPU 模型池；ComfyUI 图像缓存、H3 CPU 缓存和 CUDA 上下文可能仍占资源，不能宣称空闲内存归零。
不连接 VSR 时，原工作流不加载 VSR 模型，也不进入这些处理。

VSR 参数、模型或 VAE 来源改变后，旧 VSR 成片不能充当未选段的有效输出；遇到拒绝时先用一致设置刷新相关段。
作者的缓存检查接口未提供完整 VSR 参数，界面因此显示“VSR 最终匹配未验证”，不是已确认匹配，也不是缓存损坏。

### 独立超分

已有视频可用[静音基准 API 工作流](example_workflows/RelayVSR_DualV100_Raylight.json)：`KSampler.samples` 与同一份低清 `images` 接 `RelayVSR Flash Decode (Ray)`，选择配套 Flash VAE，`worker_count=2`、`keep_workers=false`。
该路线不创建 Ray 集群；如本进程已有 Ray 会话，必须先结束它，节点不会替用户杀集群。保留 H3 workers 的日常 Director 工作流应使用上一节的集成路线。
`keep_workers=true` 只为同类 VSR 连跑保留自有 GPU 模型；切换其他工作流前结束保留或重启。通常保持 false。

### 性能与边界

修复后 480×864、10 秒、240 帧、24fps、2× 三次全流程约 111–113 秒，Flash 约 71.5 秒，与既有双卡优化基线相当。
原单卡参考约 133.3 秒 Flash／183.5 秒全程，仅作同一 VSR 实验的历史对照，不代表所有 Director 工作流都会得到该加速比。
完整原始帧比较、1MP 2×／4×、多段缓存、资源峰值及失败实验见[迁移报告](docs/reports/2026-11-24-relayvsr-production-migration.zh-CN.md)；最初隔离实验见[历史报告](docs/reports/2026-11-24-relayvsr-dual-flash.zh-CN.md)。

启动脚本的 `max_split_size_mb:128` 曾造成高分辨率 Flash 保留显存翻倍并变慢。现在只在 VSR 作用域内临时移除该限制，清理后验证恢复；H3 worker 策略、精度和 P2P 分块预算不变，无需新启动参数。
独立节点只作用于 Flash（其 KSampler 已经执行）；Director 集成覆盖 VSR 采样和 Flash。恢复／清理不可确认时拒绝后续 GPU 工作并要求重启。
P2P 的 128MiB 是通信缓冲预算，与此 allocator 参数不是一回事。

注意阶段口径：独立480p基准的Flash窗口约占6015/5989MiB，但前面的原生KSampler仍可让整轮GPU0峰值达到16209MiB。不能把Flash峰值当全工作流容量。Director集成的VSR采样也受作用域保护，资源结果需看对应集成案例，不能套用独立数字。

本次不启用 DynamicVRAM，不验收 PDD、多头解码或任意第三方并发 CUDA 线程；不推断未测试的 480p/10 秒/4× 或任意长片容量。
Pika 仍未实机验收。测试环境、回滚说明和原有功能范围见本次中英文发布记录。

## O12 MiniMax H3 可选加速节点

新核心兼容说明：TE 3.3 的旧整模型 forward 替换不能直接覆盖新版 H3。Ray MODEL 路线改为在保留新版 mask、USP 和安全 FP16 的循环中调用 TE 的原生残差缓存控制器，两个 rank 一致同意才复用；不连接 TE 则不启用。命中缓存不等于已经证明整个工作流稳定提速，具体实测范围见 1.19 迁移报告。

O12 不把第三方实现复制进 Raylight，而是提供一层窄范围桥接：外部节点仍按普通 ComfyUI 方式写入 MODEL patch，Raylight 只把可序列化配置送进两个真实 worker，并在那里调用已安装的原节点。

推荐连接顺序：

```text
RayUNETLoader -> Ray MODEL Adapter (MMH3Director)
              -> [TE-Speed，可选]
              -> [Sol-Attn (V100)，可选]
              -> MiniMaxH3Director
```

- 不连接两个外部节点就是原 Base 路径，旧工作流和数值行为不变。
- 只连接 Sol 是当前最确定的采样加速方案；5.17 秒 REF2VA 的 4/8 步热采样均比 Base 快约 19%。
- TE-only 在本次 4/8 步短轨迹中没有稳定收益。TE+Sol 可用于复现串联拓扑，但不能保证比 Sol-only 更快。
- Sol 是稀疏近似注意力，画面与 Base 不会像素相同。正式生产前应使用自己的素材做质量复核。

本仓库不包含外部节点源码或二进制。需要对应节点时分别安装 [TE-Speed-MiniMaxH3-OSS](https://github.com/HELPMEEADICE/TE-Speed-MiniMaxH3-OSS) 与 [ComfyUI-MiniMaxH3-SolAttn-V100](https://github.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100)；Sol 还必须有匹配 Windows、Python 3.12、V100 的 kernel。

可直接加载的对照工作流位于 `example_workflows/o12`，共包含 Turbo4/Turbo8 的 `Base`、`TE`、`Sol`、`TE_Sol` 八个 JSON。部署到本项目开发机后，对应 UI 路径为 `ComfyUI/user/default/workflows/O12`，输出统一保存到 `ComfyUI/output/video/raylight_o12`。

## MiniMax H3 双 V100 Text Encoder TP2（实验性）

### 节点连接与模式

该能力只支持 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`，必须显式使用 `Load MiniMax H3 Text Encoder (Dual V100 TP2)` 节点。把 `RayInitializer.ray_actors_init` 接到该节点，再把它输出的 `clip` 接到原 MiniMax H3 conditioning/Director 路径；第二个 `ray_actors_init` 输出继续传给 Ray Diffusion 节点。旧 `CLIPLoader`、旧 JSON 和普通 ComfyUI CLIP 路径不变。

| `execution_mode` | 行为 | 当前定位 |
|---|---|---|
| `tp2` | GPU0 运行视觉塔；50 层语言主干的 Linear 权重和计算拆到两张 V100，层内结果用 CUDA P2P SUM 合并 | 实验性容量模式，默认不启用 |
| `single_gpu_fallback` | 调用 ComfyUI 原生 MiniMax CLIP loader | 推荐兼容路径；不会静默切换 |

`text_encoder_attention` 只控制 Text Encoder；`RayInitializer.XFuser_attention` 仍只控制 Diffusion 采样，二者不是同一个开关。

| Text Encoder Attention | 行为 |
|---|---|
| `AUTO` | 推荐默认；V100 实测选择 `XFORMERS_GQA`，不会选择 Math |
| `XFORMERS_GQA` | 五维 GQA + 结构化因果 mask；长序列限制 KV 组工作区并复用 Q 存储 |
| `TORCH_EFFICIENT` | 显式扩展 K/V 后强制 PyTorch Efficient；失败时明确报错 |
| `MATH_DEBUG` | 只供不超过 2048 token 的数值对照，不能运行真实长上下文 |

TP2 编码开始前，主进程主动卸载当前 ComfyUI GPU 模型，并向两个 Ray worker 同时申请 Text Encoder GPU 租约。租约期间 worker 的 Diffusion Model 退出显存但保留可重建的 checkpoint/mmap 状态，禁止新的采样模型换入；编码成功、异常或中断都会在 `finally` 中归还两张卡。这个机制避免视觉塔、语言分片和 Diffusion 权重在同一时刻争抢显存，但不把两张 16GB 显卡变成透明 32GB 池。

### 能力、数据和限制

- 视觉塔仅在 GPU0 执行；语言主干 50/50 层、每层 7 个 Linear 都有两卡计算重叠。
- TP2 不是 Text Encoder FSDP，也不是连续层 Pipeline；每个 Linear 按 row/column 维度分片，两卡都参与同一层。
- 热路径每次编码有 100 次 P2P SUM，累计双向 payload 4,453.12 MiB、累计 70.70 ms，约占语言计算 1.96%。
- 正式 3 次中位数：TP2 冷/热 27.17/26.91 秒；单卡冷/热 20.76/10.37 秒。TP2 速度门槛失败。
- TP2 峰值显存 9.25/9.23 GiB，每卡低于 14 GiB；GPU0 相对单卡 13.58 GiB 峰值下降 31.9%。
- 普通 I2V、普通 REF2VA、Director 3 秒、Director 5 秒与 3 秒×5 段均完成；输出逐帧可解码、无黑段、无 NaN/Inf，worker 最终退出后两卡回到约 10 MiB。
- 不支持其他 Qwen3-VL checkpoint、Text Encoder LoRA、batch>1、多于两卡、多机、训练或静默单卡回退。
- 当前最大瓶颈是每次约 16.4 秒的 NVFP4 分片加载，不是 NVLink/P2P。需要速度时继续使用普通 `CLIPLoader` 或 `single_gpu_fallback`。
- O11 最大 Text Encoder 验收为 15 秒视频、7 图、7000 字符、24,236 expanded sequence；冷/热 112.94/112.55 秒，内部双卡峰值约 10.70/11.06 GiB，结束后语言权重释放。
- 用户真实 7图+1视频+1音频、5802 字符输入展开 12,302 序列，62.88 秒完成，双卡分配峰值 9244/9451 MiB，证明还有余量。
- 上述最大输入只保证 Text Encoder。15 秒 REF2VA Diffusion 在 1056×608 和 864×480 均已实测于第一步 OOM；已验证完整采样 smoke 为 3 秒、864×480、Turbo4。

## MiniMaxH3Director 适配器

### 两条工作流路径

| 路径 | 采样控制面 | 适合场景 | 兼容状态 |
|---|---|---|---|
| 原显式 Ray sampler | `RayUNETLoader` + XFuser sampler/guider/scheduler 节点 | LTX、现有 MiniMax H3 I2V/REF2VA 工作流、精细拆分参数 | 完整保留；旧 JSON 无需迁移 |
| Director MODEL 代理 | `RayUNETLoader` → `Ray MODEL Adapter (MMH3Director)` → `MiniMaxH3Director` | 用一个 Director 节点管理 seed、steps、sampler、scheduler、shift、时长、FPS、分辨率、分镜和输出 | 1.10.0 新增；显式选择才启用 |

代理本身不保存模型权重。它只标记“这个 MODEL 的采样请求交给哪些 Ray Worker”，并只拦截自己的精确类型。旧版 Director 在 `comfy.sample.sample()` 入口被桥接；新版 Director 在 `sample_single_stage()` 进入 `BasicGuider → SamplerCustomAdvanced` 之前被桥接。桥把 conditioning、latent、固定 seed、采样参数和可选 SIGMAS 交给两个 Worker，等待返回 latent，再由 Director 继续 VAE、音频、拼接和保存。因此不存在 Director 本地采样一次、Raylight 再采样一次的重复计算。

普通 ComfyUI `MODEL` 完全透传。代理请求失败时明确报错，不会静默退回 GPU0。MiniMaxH3Director 源码未修改；兼容坐标包括旧版 `d655912`、`b8f721c`、`19b6a73`、`576424f`、`8151b29` 和当前已验证的 `4c6245e`。SelfLift 低清/高清转场会回传最终 step state；代理同时保留 MiniMaxH3 AV 音频 flow 尺度，避免画面正常而音频损坏。

### 能力边界

- 已验证 t2v、i2v、fl2v、r2v、v2v、rv2v、同 checkpoint Refine 和多段 R2V。
- 每个 Director pass 对应一个远程 operation；多段按段调用但复用相同 Worker、Gloo 组和 FSDP shard。
- Director `8151b29` 的分段 LoRA 可直接使用：全局 `RayLoraLoader` 仍构成基础栈，每段最多 8 个 active、非零 LoRA 由两个 worker 临时叠加；切换到空栈或不同栈时不会继承上一段补丁。
- 自定义缓存目录、raw/FFV1 缓存、选择运行/分段导出、真实音频采样率和段间 prefetch 清理属于 Director 主进程能力；Raylight 不加速这些步骤，但已验证它们的接口不会破坏远程采样。
- Director 仍负责并保留所有生成参数；Raylight 只负责 GPU 数量、并行度、FSDP、CPU offload、attention 和 Worker 生命周期。
- 只有 Diffusion Model 被 FSDP 分片。显式 O10 节点可让受支持 Text Encoder 的语言主干使用独立 TP2；其视觉塔仍在 GPU0。1.18.0 的 Director 标准 VideoVAE 解码不是 FSDP，而是主进程 GPU0 与 rank1 GPU1 的时间块并行；AudioVAE、拼接和保存仍在 ComfyUI 主进程。
- 主进程预处理模型会在远程采样前卸载出 GPU，避免与 rank 0 抢显存；可重载权重仍可能占用物理内存/commit，多段与长视频必须同时监控 RAM 和 pagefile。
- Director 自带同模型 Refine 会继续交给双 worker；新版空间分块在每个 worker 的真实 sampler 上执行。分块降低瞬时显存但增加 kernel 调用，显存足够时建议关闭。
- 连续模式的动态 remask 会在两个真实 worker MODEL 上重建；未知回调明确失败，不静默退化。
- 开启 Director 实时预览时，仅 rank 0 抽取最多 16 个视频 latent 帧，经非阻塞单槽队列回传给 Director 的原预览回调；关闭预览时没有该队列或额外预览传输。
- 1.18.0 会在 Ray MODEL 代理的 Director `execute` 作用域中自动并行标准 `VAEDecode`：rank1 采样期间仅在 CPU 后台预载 VAE，采样结束后与 GPU0 各解一半时间块并按官方 5 帧重叠语义融合。连续多次标准解码会复用已加载 VAE；下一次扩散采样前会释放 GPU1 VAE 显存。失败、未知 VAE、单卡或非代理调用均回到原生解码。
- 该桥不拦截 AudioVAE，也不拦截 SelfLift 内部绕过 `VAEDecode` 而直接调用 `vae.decode()` 的路径；这些仍由 Director/ComfyUI 原生执行。标准节点形式的主解码、Refine/FaceRefine 解码可进入本路径。
- 需要另一 checkpoint、不同权重或绕过 `sample_single_stage()`/旧 `comfy.sample.sample()` 接口的自定义 Refine 不作保证。

## 当前 FSDP 实现与能力边界

### 当前结论

当前 `windows-v100-fsdp-p2p` 分支已经实现并验证：

> 在原生 Windows、双 V100 TCC、NVLink 环境下，用 PyTorch FSDP2 对
> LTX 2.3 与 MiniMax H3 Diffusion Model 做真实权重分片，并用自定义 CUDA IPC/P2P
> all-gather 替代 NCCL 的关键数据通信路径。

这不表示整个 ComfyUI 工作流中的所有模型都会自动分片，也不表示两张 16GB GPU
变成了一张透明的 32GB GPU。当前解决的是已验证 Diffusion Model 的单卡显存容量问题；模型支持必须逐项验收。

### 两张 GPU 是否参与计算

是。以下数据来自最终通过视觉验收的 LTX FSDP + 原始 BF16 LoRA 运行：

- GPU0 峰值：16,224 MiB、100%、354.54W。
- GPU1 峰值：16,156 MiB、100%、348.43W。
- 487 个监控样本中，189 个样本两卡利用率同时超过 80%，284 个样本同时超过 50%。
- 双卡高负载样本的平均利用率约为 94.8% / 95.0%。
- 两个 rank 在两阶段采样返回的视频/音频 latent 逐元素完全一致。

两卡不是在工作流的每个阶段都同时满载：

| 工作流阶段 | GPU0 | GPU1 | 当前原因 |
|---|---:|---:|---|
| 文本编码、图片预处理 | 普通路径主要工作；TP2 路径视觉塔+语言分片 | TP2 语言主干参与 | Text Encoder TP2 是独立实验路径，不是 FSDP |
| Diffusion Sampler 1 | 高负载 | 高负载 | FSDP 双 rank 采样 |
| Latent Upscale | 主要工作 | 多数空闲 | 普通 Upscaler 节点 |
| Diffusion Sampler 2 | 高负载 | 高负载 | FSDP 双 rank 采样 |
| Director 标准 VideoVAE 解码 | 时间块并行 | 时间块并行 | 1.18.0 在代理作用域自动启用；AudioVAE/SelfLift 直接解码除外 |
| Audio VAE 解码 | 主要工作 | 多数空闲 | 保持 Director/ComfyUI 原生路径 |

MiniMax H3 I2V 和 REF2VA 的已验收运行同样证明两个 rank 完成采样且两卡达到高利用率。
所以准确表述是：**FSDP 扩散采样阶段双卡共同运算；整个工作流并非始终双卡满载。**

### 权重如何分片和计算

当前实现不是“前一半层在 GPU0，后一半层在 GPU1”，而是：

1. 每个 FSDP 权重张量分成两份，两个 rank 各长期保存一份。
2. 当前层计算前，两份权重通过 CUDA P2P/NVLink 临时 all-gather。
3. 两张 GPU 都得到当前层的完整临时权重并执行 forward。
4. 当前层完成后释放完整临时权重，重新只保留各自分片。
5. 对下一层重复上述过程。

LTX 2.3 实测注册了 2,999 个 FSDP wrapper、2,620 个 DTensor；每个 rank
长期保存的 Diffusion Model payload 约为 11,203 MiB。MiniMax H3 实测每个 rank 注册 684 个 FSDP wrapper。
每张 GPU 仍需为当前完整层、
激活张量、LoRA、所选 P2P staging buffer 和 CUDA 工作区保留临时显存；当前启动脚本默认每张 GPU
使用固定 128 MiB 并自动分块，因此峰值仍可能接近 16GB，但不会为了单次大 payload 永久扩大 buffer。

### 哪些模型会被分片

| 模型或组件 | 当前是否 FSDP 分片 | 说明 |
|---|---|---|
| LTX 2.3 Diffusion Model | 是 | 通过 `RayUNETLoader` 进入 FSDP |
| MiniMax H3 Diffusion Model | 是 | FP8-scaled I2V/REF2VA checkpoint 已通过双 rank FSDP/P2P 验收 |
| Diffusion Model 内的视频/音频 Transformer | 是 | 属于 LTXAV Diffusion Model 本体 |
| Text Encoder | 否（FSDP）；实验性 TP2 | 普通 CLIP 默认不分片；O10 节点仅支持 MiniMax H3 Qwen3-VL-32B NVFP4，视觉塔仍在 GPU0 |
| Video VAE | 不做 FSDP；Director 标准解码可时间并行 | 1.18.0 由 GPU0/GPU1 分配时间块；未知/失败路径原生回退 |
| Audio VAE | 否 | 当前使用普通 `VAELoader + LTXVAudioVAEDecode` |
| Spatial Latent Upscaler | 否 | 当前使用普通 `LatentUpscaleModelLoader` |
| Temporal Upscaler | 默认否 | 只有未来作为 Diffusion Model 单独接入并验证后才可能分片 |
| Distilled LoRA | 支持，但不是基础权重式分片 | 作为延迟 CPU sidecar，在两个 worker 上应用 |
| GGUF Diffusion Model | 否 | 当前明确禁止 GGUF + FSDP |

Distilled LoRA 不会像主模型权重一样长期一分为二。其 payload 主要保留在 CPU，
在相应层执行时再传入并计算，所以会增加物理内存、传输量和运行时间。当前 BF16
Distilled LoRA 已通过 121 帧视频、音频和双 rank 一致性验收。MiniMax H3 官方 FL2V Turbo8 与 REF2V Turbo4 LoRA 也已通过 FSDP 加载、双 rank 采样和媒体检查。

### FSDP 与 NCCL 的关系

FSDP 与 NCCL 不是二选一：

- **FSDP** 决定模型权重如何切分、何时聚合以及何时重新分片。
- **NCCL** 是 Linux/NVIDIA 常用的 GPU collective 通信实现。

原版 Raylight 的典型路径是：

```text
PyTorch FSDP2
    -> ProcessGroupNCCL
    -> NCCL AllGather / ReduceScatter / AlltoAll
    -> NVLink / PCIe / 多机网络
```

本 Windows 分支的路径是：

```text
PyTorch FSDP2
    -> torch.distributed.all_gather_into_tensor
    -> Windows 定向 collective 路由
    -> CUDA IPC / P2P / NVLink
```

Gloo/TCPStore 仍承担 rendezvous、进程组建立、控制和少量不符合快速路径条件的操作；
已经匹配的 FSDP 权重 payload 不经过 CPU 主存。当前实现覆盖 Raylight Windows
双卡推理所需的关键 collective，但没有实现 NCCL 的完整能力：

- 仅单机、严格两个 rank。
- 当前按推理验证，没有训练、反向传播和通用 reduce-scatter/all-reduce 后端。
- 没有多机、任意 GPU 数量和 NCCL 的自动拓扑算法。
- 仅对满足约束的 CUDA 连续张量进入快速路径。
- 不支持 GGUF + FSDP，量化格式和模型类型仍需逐项验证。

### 与原版和上一阶段 P2P 版比较

| 项目 | 原版 Raylight | `raylight-windows-v100-p2p` | 当前 FSDP 分支 |
|---|---|---|---|
| 主要平台 | Linux + NCCL | Windows 双 V100 | Windows 双 V100 |
| 主要并行方式 | USP/FSDP/CFG/DP | Ulysses USP | FSDP2 |
| 模型权重 | FSDP 时分片 | 每卡完整一份 | Diffusion Model 真正分片 |
| 计算方式 | 可组合多种并行 | 拆分序列计算 | 当前两个 rank 执行同一模型 forward |
| CUDA 数据通信 | NCCL | P2P `all_to_all` | P2P `all_gather`，并保留 `all_to_all` |
| 支持规模 | NCCL 支持多卡、多机 | 严格双卡、单机 | 严格双卡、单机 |
| 主要价值 | 通用性和标准实现 | 提升已有模型的采样速度 | 让单卡装不下的模型可以运行 |
| 当前性能状态 | 随上游模型/硬件而异 | 热对热约快 10.28% | LTX 正确性通过；MiniMax H3 安全 FP16 功能/质量通过，采样 3.299×–3.714×，4× 门槛未通过 |

原版 Raylight 当前把 LTX 2/2.3/2.5 的 FSDP 标记为“逻辑支持、等待测试”。
本分支完成了 Windows + 双 V100 的 LTX 2.3 与 MiniMax H3 实际输出验收，但适用范围更窄。

### 与物理内存和虚拟内存的关系

最终 FSDP + LoRA 运行记录：

| 指标 | 峰值/结果 |
|---|---:|
| 物理内存 | 64,108.9 MiB，约 62.6 GiB |
| Windows 提交内存 | 112,649.9 MiB，约 110 GiB |
| 页面文件实际使用 | 约 476 MiB 降至约 466 MiB |
| FSDP CPU Offload | false |
| safetensors mmap | true |

这次成功运行没有依靠页面文件搬运 FSDP 权重。高内存来自 ComfyUI 主进程、
两个 Ray worker、模型结构和元数据、Text Encoder/VAE/Upscaler 的普通加载与卸载、
LoRA CPU sidecar、mmap 映射和文件缓存。

- **物理内存**是真正驻留 RAM 的数据。
- **提交内存**是 Windows 对进程内存作出的可用性承诺，不等于已经写入页面文件。
- **页面文件使用量**才是实际占用磁盘交换空间的部分。
- mmap 允许文件页在需要时读取并被系统回收，避免每个 worker 都急切复制完整权重。

如果物理内存不足，mmap 文件页可能被丢弃后重新从模型文件读取，普通匿名内存和
CPU offload 数据可能进入页面文件。页面文件可以推迟 OOM，但换页会导致 rank
停顿、采样显著变慢，严重时触发 P2P 协调超时。它不是性能扩展方案。

完整条件、失败历史、根因和视觉验收见
[Windows 双 V100 FSDP 测试记录](docs/WINDOWS_V100_FSDP_TESTING.md)。

## 支持范围

### 当前快速路径的硬性条件

| 项目 | 要求 |
|---|---|
| 操作系统 | 原生 64 位 Windows，单机 |
| GPU | 恰好两张可见 CUDA GPU |
| 已验证型号 | 2× Tesla V100-SXM2-16GB |
| 驱动模式 | 两卡均为 TCC；WDDM 未支持、未验证 |
| GPU 通信 | CUDA peer access、CUDA IPC、跨进程 CUDA Event 可用 |
| Ray worker | 两个 worker / 两个 rank |
| 已验收 FSDP 配置 | LTX：CPU Offload=false、Ulysses/Ring/CFG=0/0/0；MiniMax H3 完整工作流：CPU Offload=true、Ulysses/Ring/CFG=2/1/1；均为 FSDP=true、DP=1 |
| Collective | 双 rank CUDA `all_gather_into_tensor` 与 `all_to_all_single` |
| FSDP 范围 | 已验证的 LTX 2.3 与 MiniMax H3 Diffusion Model；Text Encoder 不做 FSDP，但 O10 提供独立、默认关闭的 MiniMax H3 TP2；VAE、Upscaler 不分片 |

物理上是否通过同一个 PCIe 插槽、载板或桥接芯片连接，不是代码判断条件。
真正的准入标准是 CUDA P2P 能否工作，以及完整探针的正确性与带宽是否达标。

### 已验证软件矩阵

| 组件 | 已验证版本 |
|---|---|
| Windows | NT build 22631.6199 / 23H2 |
| NVIDIA 驱动 | 577.00 |
| Python | 3.12.10 x64（推荐）；3.10.11 为回滚 profile |
| PyTorch | 2.12.0+cu126（推荐）；2.7.0+cu126 为回滚 profile |
| torchvision | 0.27.0+cu126 |
| torchaudio | 2.11.0+cu126 |
| xformers | 0.0.35 |
| Ray | 2.57.0 |
| xFuser | 0.4.5 |
| yunchang | 0.6.4 |
| ComfyUI | 0.46.0，固定官方提交 `2fcb6cef9ab1b6dc556b7cff1765a0724ad5e884` |
| 核心配套包 | kitchen 0.2.42 / aimdo 0.6.0 / frontend 1.59.11 |
| Raylight 上游基线 | 1.9.0，提交 `9a7c33d52b3d35e29f75ecff3c227de987f0d4cf` |
| Diffusion Attention | Base 使用 `XFORMERS_MEMORY_EFFICIENT`；O12 可选 Sol-Attn V100；不安装 FlashAttention |

机器可读版本清单见
[environment-windows-v100.json](environment-windows-v100.json)，Python 依赖见
[requirements-windows-v100-relayvsr.txt](requirements-windows-v100-relayvsr.txt)（包含Torch2.12基础profile及本次核心配套包）。旧
[requirements-windows-v100.txt](requirements-windows-v100.txt) 保留为 Python310/Torch2.7 回滚 profile。

## 用户指南

### 本项目开发机的单一源码与部署规则

本项目开发机只保留一个可修改、提交和推送的 Git 仓库：

```text
E:\ComfyUI-py310\raylight-windows-v100-fsdp-p2p
```

ComfyUI 实际加载的 `E:\ComfyUI-py310\ComfyUI\custom_nodes\raylight` 是由正式仓库生成的部署副本，不是 Git 工作树，不应直接修改。修改正式仓库后，先停止 ComfyUI 和 Ray worker，再执行：

```powershell
cd E:\ComfyUI-py310\raylight-windows-v100-fsdp-p2p
.\scripts\deploy-to-comfyui.ps1 -SourceRoot E:\ComfyUI-py310\raylight-windows-v100-fsdp-p2p -ComfyUIRoot E:\ComfyUI-py310\ComfyUI
```

部署工具从不可变的 Git `HEAD` 归档生成副本（不会复制尚未提交的工作树内容），写入 `.raylight-deployed-commit` 来源标记，先在临时目录完成 SHA-256 与来源提交校验，再替换运行目录；首次部署失败会删除无效目标，覆盖部署失败会恢复原部署。只检查是否发生部署漂移而不修改文件：

```powershell
.\scripts\deploy-to-comfyui.ps1 `
  -SourceRoot E:\ComfyUI-py310\raylight-windows-v100-fsdp-p2p `
  -ComfyUIRoot E:\ComfyUI-py310\ComfyUI `
  -VerifyOnly
```

`DEPLOYMENT_VERIFIED` 表示所有受管理文件和来源提交一致，且除了 `__pycache__`、pytest/Ruff 缓存等明确运行时缓存及部署来源标记外，没有未管理文件。本次开发部署／核验使用PowerShell7，并显式传入上面的`-SourceRoot`；不以继承了其他版本模块路径的Windows PowerShell5.1子进程宣称部署工具兼容性。日常ComfyUI启动入口不变。Ray工作目录位于系统临时目录，不再写入节点源码树。普通用户仍可按下一节直接克隆到`custom_nodes\raylight`；上述单一源码结构用于本项目的开发和实机部署。

本机原始日志、遥测、接触表和其他不进入 Git 的证据统一保存在正式工作树的 `.local/artifacts` 下；`.local` 已被 Git 忽略。可维护的结论、计划和精简测试汇总仍保存在 `docs`。

### 1. 准备硬件和驱动

在继续前确认：

1. 两张 V100 均处于 TCC 模式。
2. `nvidia-smi nvlink -s` 能看到活动链路。
3. NVIDIA `p2pBandwidthLatencyTest` 的 peer access、正确性和带宽测试通过。
4. 系统没有残留的 ComfyUI/Ray worker 占用 GPU。

开发机器每张 V100 检测到 6 条约 `25.781 GB/s` 的 NVLink，项目完整探针
测得约 `59 GiB/s` 单向远端有效传输带宽。其他拓扑可以尝试，但必须通过自检。

### 2. 安装固定版本环境

建议使用独立 Python 3.12.10 环境，不要直接改动其他 ComfyUI 环境。O12 没有覆盖或删除旧 Python310；需要回滚时显式传入旧解释器即可。

```powershell
$PY = "<你的 Python 3.12.10 路径>\python.exe"
cd <ComfyUI>\custom_nodes
git clone `
  https://github.com/getsomefuns/raylight-windows-v100-fsdp-p2p.git raylight

& $PY -m pip install -r ..\requirements.txt -r .\raylight\requirements-windows-v100-relayvsr.txt
& $PY -m pip install -e .\raylight
```

注意：

- 本节以已经备份并固定到官方 `2fcb6ce` 的ComfyUI为前提；不等于无条件升级到任意最新版。旧0.31.0核心／配套包属于回滚配置，不能直接加载原生RelayVSR。
- O12 V100 验证环境固定为 `torch==2.12.0+cu126`；旧 `2.7.0+cu126` 仅作为回滚 profile。
- 原候选 `torch==2.8.0+cu126` 的 Windows Gloo 最小探针失败，不能用于本分支的控制面；不要因为外部节点宣称由 2.8 编译就强制停留在 2.8。
- 不要为这个配置安装 FlashAttention。
- 不要把它替换成 cu128/cu130 PyTorch wheel；此分支验证的是包含 `sm_70`
  支持的 cu126 wheel。
- 上游 Raylight 的宽松依赖范围不足以保证本分支使用的 PyTorch CUDA IPC
  私有接口长期兼容，因此复现时应使用锁定文件。

### 3. 运行环境自检

先运行不占用 Ray worker 的基础检查：

```powershell
cd <ComfyUI>\custom_nodes\raylight
.\scripts\verify-windows-v100.ps1 -PythonPath $PY
```

再运行真正的双 Ray actor CUDA P2P 发布门槛：

```powershell
.\scripts\verify-windows-v100.ps1 -PythonPath $PY -RunP2PProbe
```

完整探针会检查：

- Windows、Python、PyTorch 和关键依赖版本。
- 两张 GPU 的型号与 TCC 模式。
- NVLink 链路是否可见。
- 双 Ray actor CUDA IPC/P2P 元素正确性。
- 115,343,360 字节真实尺寸传输是否达到默认 `50 GiB/s` 门槛。

任何一项失败都不应直接运行大型工作流。降低带宽门槛只会移除保护，不会改善硬件。

### 4. 启动 ComfyUI

验证路径与参数但不真正启动：

```powershell
.\scripts\start-comfyui-windows-p2p.ps1 `
  -PythonPath $PY `
  -ValidateOnly
```

正式启动：

```powershell
.\scripts\start-comfyui-windows-p2p.ps1 -PythonPath $PY
```

启动时会显示 staging budget、自动分块状态和高级 `128/256/512 MiB` 覆盖。默认直接使用 `128 MiB`，无需按分辨率、帧数或模型手工调节：

```powershell
# 默认 128 MiB：较大的 collective 自动拆块，推荐日常使用
.\scripts\start-comfyui-windows-p2p.ps1 -PythonPath $PY -P2PCapacityMiB 128

# 256 MiB：高级性能对照；每 rank 多占 128 MiB 持久显存
.\scripts\start-comfyui-windows-p2p.ps1 -PythonPath $PY -P2PCapacityMiB 256

# 512 MiB：高级性能对照；每 rank 比默认多占 384 MiB 持久显存
.\scripts\start-comfyui-windows-p2p.ps1 -PythonPath $PY -P2PCapacityMiB 512
```

普通使用时 Rank/P2P 详细诊断默认关闭。只有排查性能或同步问题时才启用：

```powershell
.\scripts\start-comfyui-windows-p2p.ps1 `
  -PythonPath $PY `
  -EnableDiagnostics
```

容量和日志开关都在 Ray worker 启动时读取。切换前需先 `Ctrl+C` 停止 ComfyUI，停止旧 Ray
进程并重新启动；它们不会改变已经运行的 worker。`-ValidateOnly` 只显示最终配置，不会启动
ComfyUI。为兼容旧自动化，脚本仍接受 `-P2PCapacityBytes`，新命令应优先使用 MiB 参数。

默认打开：

```text
http://127.0.0.1:8188
```

脚本相当于使用以下关键 ComfyUI 参数：

```text
main.py --listen 127.0.0.1 --port 8188 --disable-cuda-malloc --disable-dynamic-vram --reserve-vram 3
```

`--disable-cuda-malloc` 对已验证的 V100 VAE 路径是必要条件，用于避免
`cudaErrorNotSupported / operation not supported`。默认 `-ReserveVramGiB 3` 为主进程
CLIP/VAE 临时计算留出空间；它已修复 0.9MP MMH3Director 双参考图在 Qwen3-VL NVFP4
解量化阶段的冷启动 OOM。单参考图或历史 O6 精确复现可显式使用 `2`，更多/更大的参考图
可尝试 `4`，代价是更多 Text Encoder 权重转到 CPU、预处理可能变慢。当前默认脚本没有添加
`--highvram` 或 `--disable-smart-memory`。

### 5. 网卡选择

Gloo 默认自动选择本机 IPv4。如果 Windows 选中了 VPN、Hyper-V、WSL 或 TUN
网卡，可以显式指定物理网卡地址：

```powershell
.\scripts\start-comfyui-windows-p2p.ps1 `
  -PythonPath $PY `
  -GlooHost <物理网卡 IPv4>
```

仓库没有写入开发机器的局域网 IP。

### 6. 加载 LTX 2.3 示例工作流

示例工作流：

[example_workflows/LTX2_3_i2v_Raylight_Windows_FSDP_5s.json](example_workflows/LTX2_3_i2v_Raylight_Windows_FSDP_5s.json)

模型与自定义节点清单：

[docs/ltx23-model-manifest.md](docs/ltx23-model-manifest.md)

上游示例输入图片随仓库保留：

[example_workflows/LTX2_3_i2v_Raylight.jpg](example_workflows/LTX2_3_i2v_Raylight.jpg)

原版、Windows P2P 版与 FSDP 版 LTX 工作流都包含测试提示词，并引用这个图片文件名。运行前请将
该图片复制到 ComfyUI 的 `input` 目录，或在 `Load Image` 节点中重新选择它。仓库仍不
包含模型权重；模型文件需要从模型作者认可的来源另行取得。

RayInitializer 使用以下设置：

| 设置 | 值 |
|---|---:|
| GPU | 2 |
| ulysses_degree | 0 |
| ring_degree | 0 |
| cfg_degree | 0 |
| dp_degree | 1 |
| sync_ulysses | true |
| clear_vram_after_sampling | true |
| FSDP / FSDP_CPU_OFFLOAD | true / false |
| XFuser_attention | TORCH_EFFICIENT |
| skip_comm_test | true |
| use_mmap | true |

`skip_comm_test=true` 只跳过 Raylight 原有的通用通信测试，不会跳过此分支的
CUDA P2P 正确性和带宽检查。

### 7. 确认实际启用了 P2P

首次初始化应看到类似日志：

```text
[Raylight] Windows Gloo init OK ...
[Raylight] Windows CUDA P2P enabled: ...
```

配置不变的后续任务应看到：

```text
[Raylight] Reusing 2 live Ray workers for unchanged configuration
```

如果 P2P 初始化、正确性或带宽检查失败，受支持的快速路径会直接报错，不会把同一次
受支持操作静默降级为主存中转后继续假装使用 NVLink。

### 8. 实机复现 MiniMax H3 O6

O6 建议使用 REF2VA Turbo4 做实机验收。它比 I2V Turbo8 少一半采样步数，也是当前
最适合复现 O6 最快结果的工作流。这里有两种不同的“最快”：

| 测试 | 工作流 | 5 GiB host registration | 历史采样 | 历史冷端到端 |
|---|---|---|---:|---:|
| 安全 FP16 主结果 | REF2VA Turbo4 safe FP16 | 关闭 | 54.2174 s/it | **394.110 s** |
| 最快采样结果 | REF2VA Turbo4 safe FP16 | 开启 | **49.8680 s/it** | 424.241 s |
| FP32 对照 | REF2VA Turbo4 default | 关闭 | 185.2034 s/it | 932.031 s |

5 GiB 注册减少逐步采样期间的提交等待，但增加采样前的注册和初始化成本。因此它是
“最快采样”，不是“最快完成整段视频”。建议依次跑安全 FP16 主结果、5 GiB 最快采样、
FP32 对照；每组都使用独立冷启动，三组总计约需 30 分钟。

#### 8.1 定义本机路径并清理旧进程

下例把 ComfyUI、Python 和本仓库放在同一个独立环境根目录下；请按实际位置修改第一行：

```powershell
$EnvRoot = "<你的独立 ComfyUI 环境根目录>"
$ComfyRoot = Join-Path $EnvRoot "ComfyUI"
$RepoRoot = Join-Path $ComfyRoot "custom_nodes\raylight"
$PY = Join-Path $EnvRoot "Python310\python.exe"
$Ray = Join-Path $EnvRoot "Python310\Scripts\ray.exe"
```

先在旧 ComfyUI 窗口按 `Ctrl+C`，再停止该环境遗留的 Ray 进程：

```powershell
& $Ray stop --force
nvidia-smi --query-gpu=index,name,driver_model.current,memory.used,utilization.gpu --format=csv,noheader
```

确认两张 V100 均为 TCC、利用率接近 0 且旧任务显存已释放，再开始下一组冷测试。不要
用同一 ComfyUI 进程中的第二次热运行与下表冷启动数字比较。

#### 8.2 运行安全 FP16 主结果

1.11.0 已验证用默认 128 MiB staging 自动搬运 239,826,944 字节的 Ulysses 远端 payload；无需为 1120×768 工作流提高容量。先关闭可选 host registration，再启动：

```powershell
Remove-Item Env:RAYLIGHT_FSDP_CPU_OFFLOAD_HOST_REGISTER -ErrorAction SilentlyContinue
Remove-Item Env:RAYLIGHT_FSDP_CPU_OFFLOAD_HOST_REGISTER_MIB -ErrorAction SilentlyContinue

Set-Location $RepoRoot
.\scripts\start-comfyui-windows-p2p.ps1 `
  -PythonPath $PY `
  -ComfyRoot $ComfyRoot `
  -ReserveVramGiB 2
```

`fp16_h3_safe` worker 会自动启用已验收的块边界 CUDA cache trim，不要求启动脚本额外设置环境变量。只有在诊断对照时才应在启动前显式设置 `$env:RAYLIGHT_H3_BLOCK_CACHE_TRIM = "0"` 关闭；关闭后15秒最大输入的物理显存会明显升高。

浏览器打开 `http://127.0.0.1:8188`，载入：

[example_workflows/Minimax_H3_REF2VA_Windows_V100_FSDP_Turbo4_FP16_Experimental.json](example_workflows/Minimax_H3_REF2VA_Windows_V100_FSDP_Turbo4_FP16_Experimental.json)

两处 `LoadImage` 都应选择 `minimax_h3_ref2va_green_robots.jpg`。该输入的仓库原图是
[example_workflows/Minimax_H3_REF2VA_Raylight.jpg](example_workflows/Minimax_H3_REF2VA_Raylight.jpg)；
运行前应复制到 ComfyUI `input` 目录并使用工作流要求的文件名。提示词保持不变，即使
文本中写有 “10 seconds”；O6 计时规格由节点参数决定，实际是 124 帧、24 FPS，播放
时长约 5.167 秒。

提交前逐项核对：

| 节点/参数 | 固定值 |
|---|---|
| `MiniMaxH3ReferenceToVideo` | width=1120、height=768、length=124 |
| `PrimitiveFloat (Duration)` | 5 |
| `CreateVideo` | FPS=24 |
| 两个 `LoadImage` | `minimax_h3_ref2va_green_robots.jpg` |
| `RayUNETLoader` | `minimax_h3_ref2va_pruned_fp8_scaled.safetensors`；`weight_dtype=fp16_h3_safe` |
| `RayLoraLoader` | REF2V Turbo4 LoRA；strength=1.0 |
| `RayBasicScheduler` | simple、steps=4、denoise=1 |
| sampler | `res_multistep` |
| seed | `547879687678090`，控制方式设为 fixed |
| `SaveVideo` 前缀 | `video/raylight_o6/manual_ref2va_o6_safe_fp16_nohost` |

GUI 工作流保留了 `Resolution Selector (Size)`。O6 benchmark 当时在 API 层把宽高覆盖为
1120×768；手动 GUI 复现时必须断开它到 `MiniMaxH3ReferenceToVideo` 的 width/height
两条线，使数值框出现后再输入 1120 和 768。保留默认 0.4 MP 就不是 O6 同规格测试。

`RayInitializer` 必须保持：

| 参数 | 值 |
|---|---:|
| address / namespace | `local` / `default` |
| GPU / Ulysses / Ring / CFG / DP | 2 / 2 / 1 / 1 / 1 |
| sync Ulysses | true |
| clear VRAM after sampling | false |
| FSDP / FSDP CPU offload | true / true |
| xFuser attention | `TORCH_EFFICIENT` |
| skip comm test / use mmap | true / true |

首次只 Queue 一次。终端应出现两个 rank 的 MiniMax H3 safe-FP16、FSDP 和 Windows
CUDA P2P 初始化信息，采样期间两张 GPU 都应明显参与。历史阶段参考值：

| 阶段 | 秒 |
|---|---:|
| Ray 初始化 | 37.614 |
| 模型加载 | 19.400 |
| 预处理 | 36.134 |
| Sampler 节点 | 246.844 |
| VAE 解码 | 42.984 |
| 视频保存 | 8.965 |
| Prompt 端到端 | 394.110 |

#### 8.3 运行 5 GiB 最快采样结果

先 `Ctrl+C`、执行 `& $Ray stop --force`，并等显存释放。必须在新 ComfyUI/Ray worker
启动前设置注册开关：

```powershell
$env:RAYLIGHT_FSDP_CPU_OFFLOAD_HOST_REGISTER = "1"
$env:RAYLIGHT_FSDP_CPU_OFFLOAD_HOST_REGISTER_MIB = "5120"

Set-Location $RepoRoot
.\scripts\start-comfyui-windows-p2p.ps1 `
  -PythonPath $PY `
  -ComfyRoot $ComfyRoot `
  -ReserveVramGiB 2
```

仍使用同一个 safe-FP16 工作流和完全相同的输入、提示词、1120×768、124 帧、4 步及
固定种子，只把保存前缀改为：

```text
video/raylight_o6/manual_ref2va_o6_safe_fp16_hostreg5g
```

日志还应出现 `FSDP_HOST_REGISTER` 和约 5120 MiB 容量信息。历史正式口径为
49.8680 s/it、Sampler 节点 249.977 秒、端到端 424.241 秒。UI 的瞬时 tqdm 值或
Sampler 节点总时间不等于正式 s/it；正式值使用最慢 rank 的完整采样区间除以 4 步。

#### 8.4 运行 FP32 对照

再次停止 ComfyUI/Ray，删除两个 host-registration 环境变量，保留 256 MiB P2P buffer，
然后按 8.2 的命令重新启动。改为载入：

[example_workflows/Minimax_H3_REF2VA_Windows_V100_FSDP_Turbo4.json](example_workflows/Minimax_H3_REF2VA_Windows_V100_FSDP_Turbo4.json)

输入、提示词、几何、帧数、步数、种子和 RayInitializer 均与 safe-FP16 测试相同；唯一
核心精度差异是 `RayUNETLoader weight_dtype=default`。保存前缀建议设为：

```text
video/raylight_o6/manual_ref2va_o6_baseline_fp32
```

历史结果为 185.2034 s/it、Sampler 774.778 秒、端到端 932.031 秒。

#### 8.5 视频与日志验收

已有本机历史基线的文件名为：

```text
<ComfyUI>\output\video\raylight_o6\minimax_h3_ref2va_o6-baseline-fp32-p2p256_run0_00001_.mp4
<ComfyUI>\output\video\raylight_o6\minimax_h3_ref2va_o6-safe-fp16-full-reviewed_run0_00001_.mp4
<ComfyUI>\output\video\raylight_o6\minimax_h3_ref2va_o6-safe-fp16-hostreg5g-scoped-full_run0_00001_.mp4
```

新结果应为正常 H.264 1120×768、124 帧、24 FPS 视频；检查黑屏、彩色噪声、单帧冻结、
音频 NaN/Inf、机械手/织物运动连续性。不要要求 MP4 文件哈希相同，容器时间戳和编码
元数据可以不同。ComfyUI Manager 日志通常位于 `<ComfyUI>\user\comfyui_8188.log`。
每次至少记录 Prompt 总时间、Sampler 时间、终端 s/it、双卡显存/利用率、物理/提交/
分页内存峰值、输出路径和视频/音频检查结论。

为保持同规格，不要启用 sampling profiler、pin-memory 实验、6 GiB registration、全局
FP16 dtype allowlist、FlashAttention、`--highvram` 或 `--disable-smart-memory`。这些配置
不是 O6 已验收结果的一部分。

### 9. 使用 MiniMaxH3Director 双卡工作流

1. 使用本仓库根目录的 `start_raylight_p2p.ps1` 启动 ComfyUI。当前已验收默认值为 `128 MiB` 自动分块 staging budget、`3 GiB` 主进程显存预留，正常使用保持详细诊断关闭。
2. 加载 `example_workflows/MMH3Director_Windows_V100_FSDP.json`。本机部署副本通常为 `<ComfyUI>\user\default\workflows\MMH3Director.json`。
3. 在 Ray 初始化节点保持 `GPU=2`、`ulysses_degree=2`、`ring_degree=1`、`FSDP=true`、`FSDP_CPU_OFFLOAD=true`。V100 使用 `fp16_h3_safe`；checkpoint 与 Turbo LoRA 必须匹配 FL2VA 或 REF2VA 模式。
4. Director 节点直接设置任务类型、seed、steps、sampler、scheduler、video/audio shift、Megapixels、宽高比、FPS、时长、Prompt group、分镜和输出。不要再连接一套 XFuser sampler/guider/scheduler。
5. 检查唯一模型路径：`RayInitializer → RayLoraLoader → RayUNETLoader → Ray MODEL Adapter (MMH3Director) → MiniMaxH3Director`。普通 MODEL 接到 Director 不会启用双卡代理。
6. 首次运行是冷启动；相同 checkpoint 再运行会复用两个 Worker 和 FSDP shard。改变 seed 或 Director 参数不需要重启 ComfyUI。切换 FL2VA/REF2VA checkpoint 时分支会成对回收旧 Worker 后重建。
7. 一个会话结束且不再生成时，使用连接到同一 `RAY_ACTORS` 链的 `RayKill` 做最终回收。普通 ComfyUI 显存清理节点不能保证销毁 Ray Worker、raylet 和 GCS。
8. 双卡生效时，采样阶段两张 V100 都应出现高利用率；日志每个 Director pass 只有一个 operation，不能出现本地 sampler 第二次执行。完整实测方法见 [O8 测试汇总](docs/testing/minimax-h3/MMH3DIRECTOR_ADAPTER_2026-08.zh-CN.md)。

同 checkpoint 连续生成、同模型 Refine 与多段生成均已通过。多段不会为每一段重建 Worker，但 CLIP/VAE 的主进程权重和中间结果仍可能推高物理内存与 commit；更长视频不能只按显存判断容量。若需要强制隔离两个大型工作流，可在前一个工作流末尾 `RayKill`，等待 GPU/Worker 清空后再启动下一个。

#### O12 加速工作流实机复现

本机建议用明确参数启动，以复现发布矩阵：

```powershell
cd E:\ComfyUI-py310
.\start_raylight_p2p.ps1 `
  -PythonPath E:\ComfyUI-py310\Python312\python.exe `
  -P2PCapacityMiB 128 `
  -ReserveVramGiB 4
```

然后在 ComfyUI 的 `O12` 工作流目录选择：

- `MMH3Director_O12_REF2VA_Turbo4_Sol.json`：当前推荐的 4 步采样加速方案。
- `MMH3Director_O12_REF2VA_Turbo8_Sol.json`：当前推荐的 8 步采样加速方案。
- `..._TE_Sol.json`：复现两个外部节点串联；本轮端到端最低，但采样不比 Sol-only 更快。
- `..._Base.json`：精确 Base 对照；`..._TE.json`：TE-only 实验对照。

首次执行包含模型读取与 Ray 启动。保持 ComfyUI 不关闭、checkpoint 不变，修改 seed 后再次运行才是热启动。O12 工作流已经把 MODEL 链、`fp16_h3_safe`、双 rank FSDP、128 MiB 自动分块所需节点设置固化；不要再增加第二套采样器。正常使用保持 `EnableDiagnostics` 关闭。所有结果写到 `E:\ComfyUI-py310\ComfyUI\output\video\raylight_o12`。

## 启动脚本设置了什么

| 设置 | 默认值 | 作用 |
|---|---:|---|
| `PYTHONUTF8` | `1` | 统一 Windows/Ray 日志编码 |
| `PYTHONIOENCODING` | `utf-8` | 避免 worker 输出乱码 |
| `USE_LIBUV` | `0` | 使用不依赖 libuv 的 TCPStore |
| `MASTER_ADDR` | `127.0.0.1` | 本机 distributed rendezvous |
| `MASTER_PORT` | `29500` | rendezvous 端口 |
| `RAY_DEBUG_DISABLE_MEMORY_MONITOR` | `1` | 避免 Ray 因高内存占用提前杀 worker |
| `RAY_memory_usage_threshold` | `1` | 将 Ray 内存阈值提高到 100% |
| `RAYLIGHT_WINDOWS_P2P` | `1` | 启用 Windows CUDA P2P 快速路径 |
| `RAYLIGHT_WINDOWS_P2P_CAPACITY_BYTES` | `134217728` | 每 rank 128 MiB 持久 staging budget；更大的合法 collective 自动分块 |
| `RAYLIGHT_WINDOWS_P2P_MIN_GIB_S` | `50` | 启动带宽硬门槛 |
| `RAYLIGHT_RANK_DIAG` | `0` | 默认关闭 Rank/P2P 详细诊断；`-EnableDiagnostics` 设为 `1` |
| `CUDA_VISIBLE_DEVICES` | `0,1` | 固定两张目标 GPU 的可见顺序 |
| `--reserve-vram` / `-ReserveVramGiB` | `3 GiB` | 给主进程 CLIP/VAE 与量化权重临时解量化保留工作空间 |

内存监控覆盖可能让系统在压力过高时进入换页；它是为了避免 Ray 过早终止大型工作流，
不是免费的性能优化。请监控系统内存和 swap/pagefile。

P2P capacity 是每张 GPU 的持久 CUDA staging 显存预算，不是视频时长或分辨率的直接换算，也不再是逻辑 payload 上限。默认 128 MiB；更大的合法 collective 会在同一个逻辑调用内依次走多个 CUDA P2P/NVLink 子块。增大 budget 不会增加系统内存或分页文件的固定预留，但会按差额增加每张 GPU 的常驻显存。256/512 MiB 仅适合有显存余量时做性能对照；O9 实测默认 128 MiB 对 256/512 MiB payload 保留匹配大 buffer 中位带宽的 98.91%/98.50%。

## 技术说明

### 数据路径

```mermaid
flowchart LR
    A["ComfyUI 工作流"] --> B["Raylight Ray workers"]
    B --> C{"并行调用"}
    C --> D["FSDP2 all_gather_into_tensor"]
    C --> E["Ulysses all_to_all_single"]
    D --> F["CUDA IPC / P2P / NVLink 快速路径"]
    E --> F
    G["TCPStore + Gloo"] --> B
    G --> H["初始化、建组、控制与其他 collective"]
```

FSDP2 继续调用标准 `torch.distributed.all_gather_into_tensor`，yunchang/xFuser
继续调用标准 `torch.distributed.all_to_all_single`。Ray worker 内部路由器只拦截
双 rank、CUDA、连续张量和受支持参数组合。大于当前 staging buffer 容量的 FSDP
all-gather 与 Ulysses all-to-all 都会自动分块传输。已匹配快速路径一旦发生错误会 poison 当前 endpoint，不会静默改用
CPU 主存后继续假装使用 NVLink；其他不匹配调用仍保留 Gloo 兼容路径。

### P2P 实现

核心实现位于：

- `src/raylight/distributed_worker/windows_p2p.py`
- `src/raylight/distributed_worker/windows_gloo.py`
- `src/raylight/distributed_worker/ray_worker.py`
- `src/raylight/distributed_worker/parallel_group_manager.py`
- `src/raylight/nodes.py`

每个 rank 持有：

- 一个持久 CUDA staging buffer；底层 worker 与启动脚本均默认 128 MiB，逻辑 collective 可由多个子块完成。
- 可导出的 CUDA IPC storage handle。
- `ready` 和 `consumed` 跨进程 CUDA Event。
- Windows named shared memory + event 控制面。
- 单独 CUDA stream、递增 operation ID、超时和 poison 状态。

对于 Ulysses all-to-all，发送方把本 rank 需要发送的半块写入持久缓冲区；对于 FSDP
all-gather，则把本地权重分片按所选容量切块写入。对端确认 operation ID 和尺寸后，
等待 CUDA Event，并直接从 peer buffer 复制到目标 CUDA 张量。

### Gloo 仍然负责什么

Windows Gloo/TCPStore 仍负责：

- 两个 Ray worker 的 rendezvous 和进程组初始化。
- xFuser subgroup 的建立。
- 控制、barrier 以及不满足快速路径条件的 collective。
- COMM tester 在 Windows 下的兼容路径。

因此，本项目应称为 **Raylight Windows CUDA P2P 数据面兼容层**，不能称为
“Windows NCCL”。

### Ray worker 复用

RayInitializer 会根据拓扑、并行配置、GPU 选择和 P2P/Gloo 环境生成稳定 session
key。配置相同且 worker 健康时复用现有 actor；配置改变或健康探测失败时清除缓存并
重新初始化。它减少 Ray 生命周期开销，但不保证所有模型权重永久驻留 GPU。

## CUDA 版本说明

同一台机器可能同时看到三个 CUDA 数字：

- `nvidia-smi CUDA Version`：驱动支持的 CUDA API 上限。
- `nvcc --version`：本机安装的 CUDA 开发工具包。
- `torch.version.cuda`：PyTorch wheel 实际绑定的 CUDA 运行时。

本项目运行时最重要的是第三项：已验证值为 CUDA 12.6，即
`torch==2.12.0+cu126`。旧 `torch==2.7.0+cu126` 只作为回滚 profile。当前 Raylight Python 实现没有自编译 CUDA 扩展，因此运行分支本身
不要求本机安装 CUDA Toolkit 12.9；编译 NVIDIA CUDA samples 时才需要 Toolkit。

## 测试与实测数据

### 发布前验证

- Windows P2P、trace、session、runtime、mmap、metadata、模型加载同步和发布配置测试均纳入持续测试；当前结果以 [FSDP 测试记录](docs/WINDOWS_V100_FSDP_TESTING.md)、[P2P/Ulysses 历史记录](docs/TESTING.md) 与实际测试命令输出为准。
- 真实 LTX 张量尺寸：516,096、8,388,608、28,835,840 和
  115,343,360 字节。
- 两个 rank、全部尺寸：`0 mismatch / 0 maximum error`。
- operation ID 不一致、缺失 peer：约 2 秒内按预期超时。
- xFuser 双 rank subgroup 集成探针通过。
- 115,343,360 字节、100 次 P2P 探针：约 `59.27 GiB/s` 每方向。

### LTX 2.3 端到端基准

上一阶段 Windows P2P/Ulysses 结果：

| 场景 | 端到端耗时 |
|---|---:|
| 单 V100 冷启动 | 519.94 s |
| 单 V100 热启动 | 316.60 s |
| 双 V100 P2P 复用会话中位数 | 284.06 s |

P2P/Ulysses 的公平热对热提升为 10.28%，但它仍在每张 GPU 保存完整模型。

当前 FSDP 最终正确性基线：

| 场景 | 冷端到端 | Sampler 1 | Sampler 2 | GPU0/1 峰值显存 | 视觉结果 |
|---|---:|---:|---:|---:|---|
| FSDP 无 LoRA | 479.83 s | 约 11.0 s/it | 约 41.7 s/it | 16,218/16,208 MiB | 连贯，PASS |
| FSDP + 原 BF16 LoRA | 551.82 s | 约 15.0 s/it | 约 45.6 s/it | 16,224/16,156 MiB | 连贯，PASS |
| O9 默认 128 MiB，冷启动 | 517.13 s | 14.9 s/it | 45.9 s/it | 16,224/16,152 MiB | 121/121 唯一帧，PASS |
| O9 默认 128 MiB，同进程热启动 | 386.36 s | 14.9 s/it | 47.8 s/it | 16,234/16,156 MiB | 121/121 唯一帧，PASS |

FSDP 当前首先证明显存分片、双卡计算和输出正确性；LTX 性能仍需单独优化。

### MiniMax H3 已验收状态

| 能力 | 当前结果 |
|---|---|
| I2V / REF2VA FSDP | 双 rank、CUDA P2P、FP8-scaled checkpoint 已通过 |
| Worker 生命周期 | 同 checkpoint 复用；切换 checkpoint 时回收旧 actor，防止提交内存累积 |
| Turbo 工作流 | 可直接载入的 Turbo8 I2V 与 Turbo4 REF2VA 已生成并通过节点/API 检查 |
| 已验收完整规格 | I2V 640x640、56 帧；REF2VA 864x480、124 帧 |
| 当前计算策略 | 默认模式为 FP8 存储、FP32 计算；`fp16_h3_safe` 使用 FP32 数值岛和 FP16 Attention/MLP |
| O6 | 功能与质量通过；I2V/REF2VA 为 3.299×/3.416×，REF2VA 可选实验最佳 3.714×；4× 门槛未通过 |
| O7 | LTX/LTXAV 模型专用安全 FP16 预研，等待 O6 性能收尾后校正 |
| O8 Director MODEL 代理 | t2v/i2v/fl2v/r2v/v2v/rv2v、Refine、多段、媒体、复用与回收均通过；旧路径性能门槛通过 |
| O9 自适应 P2P 分块 | 默认 128 MiB；历史大 payload、I2V、REF2VA、Director 多段/Refine 与 LTX 冷/热均通过 |
| O10 Text Encoder TP2 | 1.12.0 已完成 Gate A–F：容量、数值、视频与双卡计算通过；性能失败，定级为默认关闭的实验性容量模式 |
| O11 Text Encoder 与 Diffusion 生命周期优化 | 1.13.0 已完成 Gate A–F；15秒+7图+7000字符通过 Text Encoder，15秒/0.4MP/7图+视频+音频 Turbo4 完整采样与媒体质量通过；0.6MP 仍未通过 |

O6 同规格本机 FP32 对照组已经锁定：I2V Turbo8 端到端 1463.67 秒、采样 160.72 s/it；REF2VA Turbo4 端到端 932.03 秒、采样 185.20 s/it。初始 4× 门槛分别为不高于 40.1799 和 46.3008 s/it；当前结果尚未达到。11× 仅保留为后续研究目标，不是当前版本能力。O5 的旧规格记录不作为 O6 分母。

- MiniMax 验证汇总：[docs/testing/minimax-h3/README.md](docs/testing/minimax-h3/README.md)
- O6 本机 FP32/安全 FP16 汇总：[中文](docs/testing/minimax-h3/SAFE_FP16_FSDP_2026-08.zh-CN.md) / [English](docs/testing/minimax-h3/SAFE_FP16_FSDP_2026-08.md)
- Turbo 使用说明：[docs/testing/minimax-h3/TURBO_WORKFLOW_USAGE.md](docs/testing/minimax-h3/TURBO_WORKFLOW_USAGE.md)
- O6 计划：[中文](docs/superpowers/plans/2026-08-18-minimax-h3-safe-fp16-fsdp.zh-CN.md) / [English](docs/superpowers/plans/2026-08-18-minimax-h3-safe-fp16-fsdp.md)
- O7 预研：[docs/superpowers/plans/2026-08-18-ltx-safe-fp16-research.md](docs/superpowers/plans/2026-08-18-ltx-safe-fp16-research.md)
- O8 Director 适配器测试：[中文](docs/testing/minimax-h3/MMH3DIRECTOR_ADAPTER_2026-08.zh-CN.md) / [English](docs/testing/minimax-h3/MMH3DIRECTOR_ADAPTER_2026-08.md)
- O8 实施计划：[中文](docs/superpowers/plans/2026-08-22-mmh3director-model-adapter.zh-CN.md) / [English](docs/superpowers/plans/2026-08-22-mmh3director-model-adapter.md)
- O9 自适应 P2P 验收：[docs/testing/windows-p2p/ADAPTIVE_CHUNKING_2026-08.zh-CN.md](docs/testing/windows-p2p/ADAPTIVE_CHUNKING_2026-08.zh-CN.md)
- O10 Text Encoder TP2 计划：[docs/superpowers/plans/2026-08-29-o10-minimax-h3-dual-v100-text-encoder-tp2.zh-CN.md](docs/superpowers/plans/2026-08-29-o10-minimax-h3-dual-v100-text-encoder-tp2.zh-CN.md)
- O11 高效注意力计划：[docs/superpowers/plans/2026-09-01-o11-minimax-h3-text-encoder-efficient-attention.zh-CN.md](docs/superpowers/plans/2026-09-01-o11-minimax-h3-text-encoder-efficient-attention.zh-CN.md)
- O11 测试汇总：[docs/testing/minimax-h3/TEXT_ENCODER_EFFICIENT_ATTENTION_O11_2026-09.zh-CN.md](docs/testing/minimax-h3/TEXT_ENCODER_EFFICIENT_ATTENTION_O11_2026-09.zh-CN.md)

## 已知限制

- 只支持单机、严格两个 rank；当前不支持多机、任意 GPU 数量或训练反向传播。
- WDDM 未作为发行配置验收；FSDP/NVLink 发布门槛要求 TCC。
- 只有通过 `RayUNETLoader` 加载的 Diffusion Model 获得 FSDP 权重分片。
- GGUF 不能通过当前实现获得 FSDP 权重分片。
- LTX/LTXAV 应保持 ComfyUI 默认 BF16/FP32 推理范围；实测强制全局 FP16 会产生全黑视频和音频 NaN/Inf。
- Text Encoder、Video/Audio VAE 和 Spatial/Temporal Upscaler 当前不做 FSDP 权重分片；仅受支持的 MiniMax H3 Text Encoder 可显式选择独立 TP2。
- VAE 编解码与文本编码当前不会自动使用两张 GPU。
- Director 适配器同时保留 MiniMaxH3Director `d655912` 的旧采样桥，并验收 `b8f721c`、`19b6a73` 与 `576424f` 的阶段桥；其他接口坐标必须重新验收，不兼容版本会明确失败。
- Director 多段复用减少模型重载，但不能消除主进程 CLIP/VAE、中间 latent、RAM 与 commit/pagefile 压力。
- 远程 Director 逐步预览只传输 rank 0 的稀疏 CPU latent；TAE/WebP 编码和最终解码仍由 Director/ComfyUI 主进程处理。
- FSDP 仍需要当前完整层、激活、P2P buffer、LoRA 和 CUDA 工作区的临时显存。
- Ray Windows 支持仍为 Beta，进程启动和内存开销高于 Linux。
- 其他 GPU、驱动、量化格式和模型必须自行通过完整自检与视觉验收。

## 常见问题

### 网页打不开

确认启动窗口仍在运行，并检查：

```powershell
Invoke-WebRequest http://127.0.0.1:8188/ -UseBasicParsing
```

没有监听通常表示 ComfyUI 尚未启动完成或已经退出。先查看启动日志，不要把网页问题
误判为 Raylight/P2P 故障。

### `use_libuv was requested`

使用仓库启动脚本。它会设置 `USE_LIBUV=0`，同时显式使用
`TCPStore(..., use_libuv=False)`。

### Gloo 显示主机名或选择了错误网卡

使用 `-GlooHost <物理网卡 IPv4>`。不要把某台机器的局域网 IP 写进公共脚本。

### P2P 低于 50 GiB/s

检查 TCC、NVLink 链路、peer access、GPU 拓扑以及是否有其他进程占用 GPU。只有在
你理解性能后果时才调整 `-MinimumP2PGiBs`。

### VAE `operation not supported`

确保通过本项目脚本启动，并保留 `--disable-cuda-malloc`。

### 启用了 FSDP 后报错

先确认当前检出的是 `windows-v100-fsdp-p2p`，而不是已发布的上一阶段 P2P/Ulysses
分支。使用对应的 FSDP 示例工作流：LTX 保持 Ulysses/Ring/CFG=0/0/0，MiniMax H3 保持 2/1/1；两者均为 GPU=2、FSDP=true、DP=1；
LTX 已验收工作流使用 FSDP_CPU_OFFLOAD=false，MiniMax H3 完整工作流使用 true。并查看
[Windows FSDP 测试记录](docs/WINDOWS_V100_FSDP_TESTING.md)中的准入条件和已知限制。

## 仓库结构

```text
raylight/
├─ src/raylight/                         Raylight、Windows P2P 与 FSDP 适配
│  └─ integrations/mmh3director/         Director MODEL 代理、桥与契约
├─ scripts/
│  ├─ start-comfyui-windows-p2p.ps1     通用启动脚本
│  └─ verify-windows-v100.ps1           环境和真实 P2P 自检
├─ tests/                                单元测试与独立探针
├─ example_workflows/                    LTX、MiniMax H3 与 Director 示例/验收工作流
├─ benchmark_payloads/                   可直接用于 API 基准的 5 秒 payload
├─ docs/
│  ├─ WINDOWS_V100_FSDP_TESTING.md       FSDP 测试、失败历史与验收
│  ├─ windows-v100-p2p.md                上一阶段 Windows P2P 技术指南
│  ├─ ltx23-model-manifest.md            模型与节点清单
│  ├─ TESTING.md                         P2P/Ulysses 历史测试
│  ├─ testing/minimax-h3/                MiniMax H3 分阶段验证与使用说明
│  ├─ releases/                          中英文版本升级说明
│  ├─ superpowers/plans/                 O1-O8 计划与验收门槛
│  └─ windows-v100-fsdp-test-results-2026-08.csv  FSDP 精简数据
├─ environment-windows-v100.json         机器可读验证矩阵
├─ requirements-windows-v100-torch212.txt O12 Torch2.12 基础锁定依赖
├─ requirements-windows-v100-relayvsr.txt 1.19 官方核心与VSR配套依赖
├─ requirements-windows-v100.txt         Python310/Torch2.7 回滚依赖
├─ WINDOWS_P2P_CHANGES.md                上一阶段 P2P 修改说明
└─ WINDOWS_FSDP_CHANGES.md               当前 FSDP 修改说明
```

## 后续优化方向

- O6 已完成 MiniMax H3 显式安全 FP16 功能和质量适配；继续优化 I2V 3.299×、REF2VA 最佳 3.714× 到双工作流至少 4×。
- 保留 FP32 数值岛和当前质量门槛；不得用不完整 tqdm 值、microbenchmark 或牺牲同步/媒体正确性替代正式同规格结果。
- O7 评估 LTX/LTXAV 模型专用 FP32 数值岛与 FP16 矩阵计算，不启用全局 LTX FP16。
- 分析 CUDA P2P 微基准约 108 GiB/s、项目探针约 59 GiB/s 与 FSDP 实际 all-gather 的差距。
- 降低 FSDP 逐层 all-gather、LoRA sidecar、Python 控制面和同步开销。
- 评估多 buffer/ring slot、批量控制、预取和通信/计算重叠。
- 评估 FSDP + Ulysses 组合，但在正式验收前不声明支持。
- O11 已解决长上下文注意力与 MLP 峰值，并通过15秒0.4MP最大输入的完整 Diffusion/媒体验收；后续继续优化 TP2 的约16.7秒分片加载、0.6MP边界和整卡物理显存。VAE 与 Upscaler 仍需分别评估，不能把独立 TP2 或未来能力误称为 FSDP 已覆盖。
- 在获得真实硬件和视觉验证后扩展模型与 GPU 支持矩阵。

## 安全与可再分发内容

仓库包含源码、脚本、测试、配置，以及上游随项目发布的示例工作流和配套素材。
其中，LTX 2.3、MiniMax H3 原版/Windows FSDP 测试工作流、内置提示词和可再分发的上游示例输入图片
均保留在 `example_workflows` 目录中。

仓库不包含：

- 模型权重、LoRA、VAE 或文本编码器。
- 测试生成的视频输出。
- 完整 Python/ComfyUI 环境快照。

模型权重和未随仓库提供的其他素材，应由用户从授权来源自行取得，并遵守各自许可证。

## 许可证与致谢

本项目继续遵循上游 Raylight 的 Apache License 2.0，详见 [LICENSE](LICENSE)。

感谢以下项目及其贡献者：

- [Raylight](https://github.com/komikndr/raylight) — Komikndr / Micko Lesmana
- [xDiT / xFuser](https://github.com/xdit-project/xDiT)
- [yunchang / Long Context Attention](https://github.com/feifeibear/long-context-attention)
- [Ray](https://github.com/ray-project/ray)
- [PyTorch](https://github.com/pytorch/pytorch)
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)

如需报告问题，请附上环境验证脚本输出、错误日志、RayInitializer 设置和最小复现工作流。
