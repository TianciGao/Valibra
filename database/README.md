# 启动 BIRD-Interact Full 数据库

BIRD-Interact 上游提供的 PostgreSQL 镜像内置了 22 个评测数据库的初始化脚本和数据。下面的命令按固定摘要从 Docker Hub 拉取 Linux/amd64 镜像，使用 PostgreSQL 14.12。[上游项目](https://github.com/bird-bench/BIRD-Interact) · [上游数据库镜像](https://hub.docker.com/r/shawnxxh/bird-interact-postgresql-full)

## 首次启动

在启用 Linux 容器的 Docker 环境中，从本目录打开 Bash。首次启动使用新的数据卷 `bird-full600-pgdata`。输入你为本次开发设置的数据库密码。

```bash
image='docker.io/shawnxxh/bird-interact-postgresql-full@sha256:de4b88f6f3211238318a3dc265914f4e38122ec67ece642bbf3df0c3b781040c'
docker pull --platform linux/amd64 "$image"

read -rs -p '设置本地数据库密码: ' POSTGRES_PASSWORD && echo
export POSTGRES_PASSWORD
docker run -d --platform linux/amd64 --name bird-full600-db \
  -e POSTGRES_USER=root -e POSTGRES_PASSWORD \
  -p 127.0.0.1:55432:5432 \
  -v bird-full600-pgdata:/var/lib/postgresql/data \
  "$image"
unset POSTGRES_PASSWORD
docker logs -f bird-full600-db
```

等待日志依次出现 `PostgreSQL init process complete` 和 `database system is ready to accept connections`，再按 Ctrl+C 退出日志查看。之后可以用 `docker stop bird-full600-db` 停止容器，用 `docker start bird-full600-db` 继续使用同一份数据。

## 核验与连接

```bash
docker exec -i bird-full600-db psql -X -U root -d postgres < verify.sql
```

`verify.sql` 检查任务所需的每个库名及其连接状态。全部通过时，输出 `Full benchmark databases present: 22 of 22`。若有缺失，输出列出库名并返回错误。

开发程序连接 `127.0.0.1:55432`，使用账号 `root` 和首次启动时设置的密码。每道任务的 `selected_database` 字段指定应连接的库名。
