# verl-agent 环境

`conda-linux-64.explicit.txt` 记录 Conda 包的确切构建，`pip-installed.txt` 是版本清单，`pip-freeze.txt` 另含本机 editable 安装的来源。源码 checkout 在新机器上应重新执行 `python -m pip install -e ./AgentRLOPD --no-deps`。

完整 Linux x86-64 运行目录放在 [verl-agent Release](https://github.com/DonghFu/fdh-webshop-props/releases/tag/verl-agent-linux-64-20261124)。从 Release 下载所有 `verl-agent-linux-64.tar.zst.part*` 和 `SHA256SUMS` 到同一目录，校验后按文件名顺序合并并解压至原前缀。

```bash
sha256sum -c SHA256SUMS
cat verl-agent-linux-64.tar.zst.part* | zstd -dc | tar -xf - -C /gemini/space/fdh
/gemini/space/fdh/verl-agent/bin/python --version
```

这是实装前缀快照，保留 Python、CUDA 用户态依赖、PyTorch、vLLM、Ray 和 WebShop Java。部分脚本和软链接含原前缀，建议在匹配的 Linux 主机恢复到 `/gemini/space/fdh/verl-agent`。CUDA 驱动由目标主机提供。
