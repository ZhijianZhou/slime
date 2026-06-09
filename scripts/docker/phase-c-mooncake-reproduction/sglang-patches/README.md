# SGLang PR #25083 Backport Patches

**用途**: 把 SGLang 0.5.12.post1 里 mooncake `protocol="rdma"` 硬编码改成读 `MOONCAKE_PROTOCOL` env var。p5en + EFA 部署必须 `MOONCAKE_PROTOCOL=efa`,否则 mooncake 走 RDMA 路径,GPU memory 注册 fail (`fi_mr_regattr Bad address`)。

参考: [SGLang PR #25083 by whn09](https://github.com/sgl-project/sglang/pull/25083)

## 文件

| 文件 | 替换路径(容器内 SGLang 安装路径)| 改了什么 |
|---|---|---|
| `mooncake_transfer_engine.py` | `/sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py` | 第 195 行 `"rdma"` → `os.environ.get("MOONCAKE_PROTOCOL", "rdma")` |
| `model_runner.py` | `/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py` | 第 926 行同样 pattern |

## 部署方式

`statefulset-phase-C-{prefill,decode}.yaml` 的 entrypoint 里有这一段(由 FSx PVC 挂载 `/fsx`):

```bash
if [ -f /fsx/sglang-patches/mooncake_transfer_engine.py ]; then
  cp /fsx/sglang-patches/mooncake_transfer_engine.py \
     /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
  echo "[entrypoint] applied PR #25083 mooncake_transfer_engine.py patch"
fi
if [ -f /fsx/sglang-patches/model_runner.py ]; then
  cp /fsx/sglang-patches/model_runner.py \
     /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py
  echo "[entrypoint] applied PR #25083 model_runner.py patch"
fi
```

## 复现步骤

1. **本目录里这两个 .py 拷到 FSx 的 `sglang-patches/` 目录**(集群所有节点都能看到 `/fsx/sglang-patches/...`)
   ```bash
   # 假设 FSx 挂在 /home/ubuntu/fsx
   mkdir -p /home/ubuntu/fsx/sglang-patches
   cp ./mooncake_transfer_engine.py ./model_runner.py /home/ubuntu/fsx/sglang-patches/
   ```

2. **deploy Phase C** — entrypoint 自动 cp 到 SGLang 安装路径

3. **验证 patch 生效**(pod 启动 log):
   ```
   [entrypoint] applied PR #25083 mooncake_transfer_engine.py patch
   [entrypoint] applied PR #25083 model_runner.py patch
   ```
   以及运行时 mooncake C++ 输出:
   ```
   transfer_engine_py.cpp:96] Using default malloc/free for protocol: efa
   transfer_engine_py.cpp:202] Topology discovery complete for EFA. Found 16 devices.
   ```

## 升级 SGLang 版本时

如果 SGLang 升到上游已合 PR #25083 的版本(2026-06+ 通常都合了),这两个 patch 文件就不再需要,可以从 entrypoint 里删掉 cp 步骤。

只有在 base image SGLang 版本 < PR #25083 合并版时才需要这两个文件。
