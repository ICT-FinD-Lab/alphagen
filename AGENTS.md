# 项目协作约定（AGENTS.md）

本文件是 AlphaGen Studio 项目的协作契约，供所有协作者与自动化流程（AI Agent / CI）遵循。

## 第一铁律：调整即同步 README

`README.md`（中文）是本项目**唯一权威总入口**。任何对项目代码的调整，都必须在**同一次提交中**同步更新 README：

1. **新增**：新增文件、方法、算子、参数、API、页面、依赖 → 更新 README 的「目录结构 / 方法表 / API 表 / 参数说明 / 依赖说明」等对应章节。
2. **删除**：删除功能或文件 → 清理 README 中对应描述与链接，杜绝死链。
3. **变更**：修改函数签名、参数名、默认值、命令、路径 → 同步修正 README 中的示例与说明。
4. **提交前自检**：核对 README 中出现的路径、命令、链接与实际代码一致。

若一次调整确实不影响对外描述（如纯内部重构、注释修正），需在提交信息中注明 `docs: no README change needed` 并说明理由。

## 其他约定

- 项目 fork 来源：`https://github.com/huyonghao/alphagen`（原始项目 `https://github.com/ICT-FinD-Lab/alphagen`）。
- 主链路为单标的因子挖掘（`single_asset/`）+ Web 看板（`web/`）；`research/`、`scripts/`、`alphagen_qlib/` 等为原论文遗留 / 研究存档，非主链路。
- 文档一律中文；`docs/` 下的 HTML 为深度教学与审计报告，`README.md` 为总入口导航。
- 默认自动提交推送到 fork 的 `master` 分支（推送凭据由用户提供，不得写入任何文件）。
