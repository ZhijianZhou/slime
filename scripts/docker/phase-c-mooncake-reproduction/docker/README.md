# Docker — GLM-5.1 Phase C PD-disagg image (single-file build)

**Reproduces**: `559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest@sha256:d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337` (W30 verified, 12-run pilot bench TPOT 28-40 ms / peak 984 tok/s @ BSZ=64 CTX=1024).

## 文件

- `Dockerfile` — single-file 合并版。等于把 `/home/ubuntu/fsx/glm51_sglang/docker/Dockerfile` (env-only base) 和 `../manifests/Dockerfile.mooncake-patch` (mooncake EFA layer) 拼到一起,FROM 一个公网可拉的 `lmsysorg/sglang` 镜像即可,**不依赖任何内部 ECR base image**。
- `build-and-push.sh` — `docker build` + ECR login + push 一把梭,所有版本通过 `--build-arg` pin 死,默认值就是 W30 验证过的版本组合。

## 一把梭

```bash
cd /home/ubuntu/fsx/glm51_sglang/docs/phase-c-mooncake-reproduction/docker
bash build-and-push.sh
```

会:
1. `docker pull lmsysorg/sglang:v0.5.12.post1-cu130@sha256:ceaf8b...` (digest pin)
2. `docker build` 跑 stage 1 (EFA + UCCL-EP + nixl) + stage 2 (mooncake EFA build),build-time sanity gate 任何环节失败立刻 abort
3. `aws ecr get-login-password ... | docker login` (default us-east-2)
4. `docker tag + push` 到 `559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest`(可选同时 push `:latest`)

仅本地构建不 push:`bash build-and-push.sh --build-only`
仅 push 已构建的本地 tag:`bash build-and-push.sh --skip-build`

## 怎么改 pin (升级 SGLang / mooncake / UCCL)

每个 ARG 都可以 `--build-arg KEY=VALUE` 覆盖,或 `KEY=VALUE bash build-and-push.sh` 走环境变量。改完后:
1. **必跑** `docker build` (不要直接信任 `--skip-build`),让 build-time gate 验证: PR #903 还在 / mooncake `engine.so > 30 MB` 且 `EFA syms ≥ 50` / nixl import / sglang import。
2. 部署到 4× p5en 后跑 `kubectl apply -f ../manifests/job-bench-phase-c-pilot.yaml`,确认 12 runs 都通过 + TPOT 在 28-40ms 区间。
3. 把新的镜像 SHA 更新到 `../README.md` 第 41 行 `SHA256: ...`,以及 `../CHANGELOG.md` 时间线。

## 关键 build args (默认值都是 W30 verified)

| ARG | 默认 | 备注 |
|---|---|---|
| `SGLANG_BASE` | `lmsysorg/sglang:v0.5.12.post1-cu130` | 公网可拉,无需 ECR 凭据 |
| `SGLANG_BASE_DIGEST` | `sha256:ceaf8b16e02d165143633ac228bbb994a05fe77d7e0526cf035ae4bbf4eacc36` | 防止 base 漂移 |
| `EFA_VERSION` | `1.48.0` | aws-efa-installer release |
| `AWS_OFI_NCCL_VERSION` | `1.19.2` | matches NCCL 2.28.x in SGLang base |
| `UCCL_COMMIT` | `cc5cedd0662c7edae66502405159ce58a0db8c1d` | **必须含 PR #903** (build-time 自动 gate) |
| `NIXL_VERSION` | `1.2.0` | PyPI `nixl-cu13` |
| `MOONCAKE_REF` | `de19e8fbdf408d1aaf4d4d2a715538ce6658c835` | 当前 ECR 镜像里实测的 commit (2026-06-03 18:21+08:00) |
| `GO_VERSION` | `1.23.4` | mooncake build 依赖,与原始 g7e build 一致 |

## Build 时间预估

p5en.48xlarge 本地 `docker build`: **~25-40 分钟** (受 git clone github 速度 + apt 下载影响最大)。
- Stage 1 (EFA + UCCL): ~15-25 min (UCCL-EP CUDA 编译占大头)
- Stage 2 (mooncake): ~10-15 min (CMake + make -j64 编译 mooncake C++)

## 必须的运行时配置 (不在镜像里)

镜像是**纯环境** —— 无 launch 脚本、无硬编码 env。以下 hard requirement 必须由 K8s ConfigMap 提供:

- `KV_BACKEND=mooncake` + `MOONCAKE_PROTOCOL=efa`
- `FI_HMEM_CUDA_USE_DMABUF=1` + `FI_HMEM=cuda` (peermem 不是 hard requirement,见 [TROUBLESHOOTING.md 坑 #4](../TROUBLESHOOTING.md))
- `PYTORCH_CUDA_ALLOC_CONF=""` (DO NOT set `expandable_segments:True`)
- + 启动时从 `/fsx/sglang-patches/` cp PR #25083 patch 文件 (见 [../sglang-patches/README.md](../sglang-patches/README.md))

参考 `../manifests/configmap-phase-C-{prefill,decode,router}.yaml` 实际装载的 env 集。

## Stage 1 vs 原始 base Dockerfile 是否完全一致?

是 — Stage 1 复制自 `/home/ubuntu/fsx/glm51_sglang/docker/Dockerfile` (W26 build,git pinned)。差异只有:

1. 把 `RUN pip install nanobind` + UCCL clone/checkout/build 合成了一个 RUN 段落(layer 数量从 3 降到 1,没改命令)。
2. 把 `RUN rm -rf /var/lib/apt/lists/*` 合并到 ofi-nccl 段尾巴。
3. `cmake ninja-build` 提到 stage 1 apt 段,避免 stage 2 再 update 一次 apt cache。

逻辑等价。如需要"100% byte-equal"对比,build 完后 `docker history glm51-pd:phase-c-mooncake` 比对 ECR 镜像的 history。

## Build 失败排查

build-time gate 抛 FATAL 时,看下面的 grep 关键字:
- `FATAL: ibverbs-providers .* < 59` → EFA installer 没成功升级 rdma-core,通常是 `--disable-build-ngc` 没传(我们已传)或 base 镜像变了。
- `FATAL: PR #903 not present` → `UCCL_COMMIT` 太老,bump 到含 PR #903 的 commit。
- `FATAL: engine.so .* < 30MB --> NOT EFA build` → mooncake build 走了 stub 路径(检查 `dependencies.sh -y` 是否成功;libfabric 是否被它当成"已装"跳过)。
- `FATAL: EFA syms .* < 50` → cmake `-DUSE_EFA=ON` 没生效(检查 cmake 输出里 `USE_EFA = 1`)。
- `FATAL: stale stock cuda13 wheel still present` → purge 那一段没走到,通常是 base 换了 Python 版本路径 (`/usr/local/lib/python3.12` 变成别的)。

详细 root-cause 看 [../TROUBLESHOOTING.md](../TROUBLESHOOTING.md) 坑 #2 (stale wheel) / 坑 #3 (protocol hardcoded)。
