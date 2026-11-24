# Pinned ScienceWorld task-ID source files

These are unmodified files independently downloaded from
`AgentGym/AgentGym-RL-Data-ID`, revision
`99d0b7923bf126d9c6cdea5f362d2d41ccb5d493`. They contain task IDs,
not model weights or simulator binaries. Keeping the 100,176 bytes in Git lets
the user's training platform prepare this benchmark without Hugging Face access.

| Local file | Upstream path | Bytes | SHA256 |
|---|---|---:|---|
| sciworld_train.json | train/sciworld_train.json | 90600 | 9b7ce7f214c738de96d0048919e08e8241c5c2bca48843c53dae5098b938e28d |
| sciworld_test.json | eval/sciworld_test.json | 9576 | 78fbe5ed7ba545f1a2ee08397a5e740f622872b6a3ee70315d349c4287675c79 |

Canonical URLs:

- https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID/resolve/99d0b7923bf126d9c6cdea5f362d2d41ccb5d493/train/sciworld_train.json
- https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID/resolve/99d0b7923bf126d9c6cdea5f362d2d41ccb5d493/eval/sciworld_test.json

Copy only the two JSON files to `$SCIENCEWORLD_DATA_ROOT/scienceworld_agentgym/source/`
and run `python -m benchmark.scienceworld_data --data-root "$SCIENCEWORLD_DATA_ROOT"`
without `--download`. The normal SHA, unique-ID, category, and split checks still
apply. Existing correct source files can be reused.
