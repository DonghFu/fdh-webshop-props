# WebShop Parquet 占位数据

这两份 Parquet 为 veRL 提供 batch 行。实际请求从 WebShop 根据商品与属性生成的任务池中抽取。正式入口需要 16 行训练数据和 128 行评测数据。

```bash
/gemini/space/fdh/verl-agent/bin/python - <<'PY'
from pathlib import Path
from datasets import Dataset

root = Path("/gemini/space/fdh/webshop-online-props-data")
root.mkdir(parents=True, exist_ok=True)
for split, count in (("train", 16), ("test", 128)):
    rows = [
        {
            "data_source": "text",
            "prompt": [{"role": "user", "content": ""}],
            "ability": "agent",
            "extra_info": {"split": split, "index": index},
        }
        for index in range(count)
    ]
    Dataset.from_list(rows).to_parquet(str(root / f"{split}.parquet"))
PY
```
