# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`、`recover`/`reconcile`、`recover-bench`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

复原对账（撤回批/坏孔/异常尖峰不入账、乱序分片与整轮拟合一致、并发重演预警随账更新、撤回批不可复活、系统自动决定恢复发布）：

```sh
PYTHONPATH=src python3 -m prop_cav_reduce.cli recover --items 600
PYTHONPATH=src python3 -m prop_cav_reduce.cli recover --strategy staged
PYTHONPATH=src python3 -m prop_cav_reduce.cli recover-bench --items 1000 --batch-size 50
make recover recover-bench
```
