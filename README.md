# BIRD-Interact Full600 · Valibra public development kit

Start a new interactive text-to-SQL method with 600 public tasks and metadata for 22 PostgreSQL databases. The first user question is in `amb_user_query`. Use `selected_database` to find the schema, column descriptions and knowledge base, and `instance_id` to match a task to its evaluation record.

从[公开题面](bird-interact-full/bird_interact_data.jsonl)开始开发，按 `selected_database` 找到同名数据库目录。需要执行 SQL 时，按[数据库启动说明](database/README.md)拉取固定版本的镜像并核验 22 个库。

| File | Purpose |
| --- | --- |
| [Public tasks](bird-interact-full/bird_interact_data.jsonl) | One JSON record per task. |
| [Database metadata](bird-interact-full/) | Each database has a schema, column descriptions and an external knowledge base. |
| [PostgreSQL setup](database/README.md) | Pull the pinned upstream Linux/amd64 image, start a fresh database volume and verify the 22 required databases. |

## Local evaluation

Request the Full ground truth and test cases from `bird.bench25@gmail.com` using the subject `[bird-interact-full GT&Test Cases]`. Once you receive the file, run the command below from the kit root with Python 3. Use a separate output file. Keep the merged file on the evaluator side, and configure your own model credentials locally. [Upstream access instructions](https://github.com/bird-bench/BIRD-Interact#dataset-uses)

```bash
mkdir -p local-evaluation
python3 tools/combine_public_with_gt.py \
  bird-interact-full/bird_interact_data.jsonl \
  /path/to/bird_interact_full_gt_kg_testcases_08022.jsonl \
  local-evaluation/recombined.jsonl
```

To check the downloaded kit on Linux or WSL, run `sha256sum --check SHA256SUMS` from its root.

## Sources and licenses

- **Public dataset.** The BIRD Team and Google Cloud curated BIRD-Interact Full. The public task file, 66 metadata files and dataset card are reproduced byte-for-byte from revision `5d78b0722433c3821e1ebda5d8c39d24070049d7` under CC BY-SA 4.0. The dataset card includes the authors’ citation. [Dataset card](bird-interact-full/README.md) · [Source snapshot](https://huggingface.co/datasets/birdsql/bird-interact-full/tree/5d78b0722433c3821e1ebda5d8c39d24070049d7) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Merge tool.** `tools/combine_public_with_gt.py` is the unmodified upstream BIRD-Interact script at commit `451fe2c3518ee1cf908d8139e2913483bd519381`. [Source](https://github.com/bird-bench/BIRD-Interact/blob/451fe2c3518ee1cf908d8139e2913483bd519381/combine_public_with_gt.py) · [Upstream MIT license](tools/LICENSE)
- **Kit instructions and verification SQL.** Distributed by the Valibra project under its MIT license. [Project](https://github.com/TianciGao/Valibra) · [MIT license](LICENSE)
