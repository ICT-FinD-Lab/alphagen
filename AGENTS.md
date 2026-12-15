# 项目协作约定（AGENTS.md）

本文件是 AlphaGen Studio 项目的协作契约，供所有协作者与自动化流程（AI Agent / CI）遵循。

## 第一铁律：调整即同步 README

`README.md`（中文）是本项目**唯一权威总入口**。任何对项目代码的调整，都必须在**同一次提交中**同步更新 README：

1. **新增**：新增文件、方法、算子、参数、API、页面、依赖 → 更新 README 的「目录结构 / 方法表 / API 表 / 参数说明 / 依赖说明」等对应章节。
2. **删除**：删除功能或文件 → 清理 README 中对应描述与链接，杜绝死链。
3. **变更**：修改函数签名、参数名、默认值、命令、路径 → 同步修正 README 中的示例与说明。
4. **提交前自检**：核对 README 中出现的路径、命令、链接与实际代码一致。

若一次调整确实不影响对外描述（如纯内部重构、注释修正），需在提交信息中注明 `docs: no README change needed` 并说明理由。

## 第二铁律：后端能力必须在前端完整覆盖

后端新增或变更的**变量 / 参数 / 常量 / 输入 / 输出 / API 端点 / 功能按钮**，必须在**同一次提交中**在前端有对应的、真实生效的入口：

1. **参数全覆盖**：`web/api/catalog.py` 中每个方法的每个参数（含 `global_config`、`backtest_params`、`data_gen_params`、`evaluate_params`），前端都要能查看和调整；前端控件由 catalog 动态渲染，禁止硬编码字段导致后端新参数在前端"失联"。
2. **输入输出全覆盖**：后端端点返回的每个字段、接受的每个请求字段，前端都要正确消费或提交，不存在"后端产出前端不显示"或"前端有无用假控件"。
3. **命令真实消费**：`_build_command` 必须真实消费 catalog 暴露的每个参数；目标脚本的 argparse 必须接受生成的每个 flag。
4. **守护测试**：上述覆盖关系由自动化测试守护（`tests/test_coverage_contract.py`），任何新增后端能力而未同步前端会导致测试失败。

## 第三铁律：前后端必须有单元测试守护

非法数据、错误参数、链路断裂必须在入口被自动化测试提前发现，而不是等到运行时：

1. **后端测试**（`tests/`，pytest）：数据导入校验的全部边界（缺列 / 非数值 / 负价格 / 行数不足 / 恒定价 / 标的不足 / 面板稀疏）、列名归一化、上传拦截、校验端点、命令构建与参数透传，必须有断言。
2. **前端测试**（`web/frontend/src/**/*.test.ts(x)`，vitest）：API 错误解析（校验报告结构化透传）、校验报告展示、catalog 动态参数渲染等关键逻辑必须有断言。
3. **提交前自检**：`python3.11 -m pytest tests/ -q` 与 `pnpm --dir web/frontend test -- --run` 必须全绿，再提交。

## 第四铁律：参数与常量的唯一真相源在前端

所有**用户参数、密钥、配置项与常量**必须由前端维护并通过请求体/表单传入，后端是纯粹的执行者：

1. **参数读取前端传**：后端不得从环境变量（`os.environ` / `getenv`）读取用户提供的值作为默认来源，也不得在请求模型里为这类值提供隐藏默认值兜底。缺失即返回 422/400，由前端补全。
2. **密钥前端传入**：API Key 等敏感值只从前端本次请求传入，只进请求头/请求体，不进 URL、不写日志、不落盘、不回显、不回退环境变量。前端本地判断配置状态与掩码，不向后端查询「是否已配置」。
3. **常量前端维护**：方法参数、默认值、范围、枚举、展示文案等常量统一在 `web/api/catalog.py` 定义并由前端动态渲染，后端不在业务代码里另立一份与之重复的默认值。
4. **守护测试**：`tests/test_fuyao.py::test_no_env_var_reference_in_source` 等测试守护「适配层零环境变量引用」，新增取数/配置项时须同步扩展守护断言。

> 说明：训练子进程由 `config_store.apply_to_env()` 注入的 `AG_*` 变量属于「前端配置向子进程传递的实现机制」，其真相源仍是前端 `runtime_config.json` / catalog，不算后端自行从环境读取用户参数。

## 其他约定

- 项目 fork 来源：`https://github.com/huyonghao/alphagen`（原始项目 `https://github.com/ICT-FinD-Lab/alphagen`）。
- 仓库结构已精简为 4 算法主链路：核心库 `alphagen/`、挖掘核心 `single_asset/`、Web 看板 `web/`、测试 `tests/`、`docs/` 文档、`images/` 图片。原论文遗留的 `research/`、`scripts/`、`alphagen_qlib/`、`alphagen_llm/`、`alphagen_generic/`、`alphagen/trade/`、`data_collection/` 等僵尸子系统已彻底删除，禁止复活；如需查阅可从 git 历史找回。
- 文档一律中文；`docs/` 下的 HTML 为深度教学与审计报告，`README.md` 为总入口导航。
- 默认自动提交推送到 fork 的 `master` 分支（推送凭据由用户提供，不得写入任何文件）。
- 测试框架：后端 `pytest`（见 `requirements.txt`）；前端 `vitest + @testing-library/react + jsdom`（见 `web/frontend/package.json`）。
