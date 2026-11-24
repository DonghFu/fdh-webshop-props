# verl-agent 依赖清单

这些文本文件记录 1635 上 Linux x86-64 的依赖版本，供重建运行环境时参考。

- `conda-linux-64.explicit.txt` 记录 Conda 包、渠道和精确构建。
- `pip-installed.txt` 记录 Python 包的版本。
- `pip-freeze.txt` 另含旧主机上的 editable 安装位置。

先从 Conda 明细建立基础环境，再参照 pip 清单补齐 vLLM、Ray 等 Python 包。Linux 主机需要兼容的 NVIDIA 驱动和 WebShop 所需的 Java 11。用当前 checkout 路径重新安装 editable 源码。

```bash
conda create --prefix /gemini/space/fdh/verl-agent --file verl-agent/conda-linux-64.explicit.txt
conda activate /gemini/space/fdh/verl-agent
python -m pip install -e ./AgentRLOPD --no-deps
```

原启动脚本默认从环境目录的 `share/webshop-java/usr/lib/jvm/java-11-openjdk-amd64` 查找 Java。若 Java 单独安装，启动时用 `JAVA_HOME` 指到该 Java 11 目录。完整启动步骤见 [项目 README](../README.md)。
