# 五问复盘：deepseek-v41-cpu-lab 第七轮（pin 清单单一事实源）

日期：2026-12-07（用户 m05265「全做」→ m05465「继续」授权）
对象：`aidless/deepseek-v41-cpu-lab`，HEAD 基线 `83211ef`
范围：`v41lab/pins.json` 成为唯一 pin 来源；provenance / report / selftest / 测试 / CI / README 全部读它；新增可选源 HEAD 校验与未知源名判红；95 单测、53 项自测、mypy strict 15 文件 0 error。

## 1. 性能 ×100

不适用，不假报。这是审计门不是热路径。真实收益是**改动半径**：此前四个 SHA 散落在 workflow、两个测试文件、provenance 与 README 共 9 处，改一个 pin 要同步 9 处且漏一处不会被发现；现在只有 `v41lab/pins.json` 一处，CI 在运行时从它派生 checkout ref 与环境变量。判据：`grep -rn "68f0edbe" --include=*.py --include=*.yml v41lab tests .github` 只剩注释与 pins.json 自身。

## 2. 删掉一半代码保留功能

审视过，不删。`EXPECTED_EXTRA_COMMITS` / `PIN_FILE_NAMES` 都是对 `PINS` 的一行派生，没有第二份数据。真正删掉的是重复：`tests/test_provenance_extra.py` 里硬编码的四 SHA 字典（4 行数据）换成 `{name: entry["commit"] for name, entry in provenance.PINS.items()}`，并顺手删掉该测试里一行 `... if False else None` 的死代码。

## 3. 边界与漏洞

- **补上两个真实的静默通过口**：①可选源目录存在但 HEAD 不是 pin 时，旧代码只把 commit 记进 `extra_commits`，公式检查照样 PASS；现在每个已提供的源都追加 `commit.<name>` 行，不一致即 DRIFT。②`extra_sources` 里拼错的源名（如 `flashmlaa`）旧代码静默丢弃，等于少跑该源全部检查；现在判 `source.<name>` DRIFT。
- **清单缺失/损坏不再回退**：`load_pins()` 对不可读、非 JSON、无 pin、无 commit 字段一律 `SourceBlocked`（BLOCKED），绝不静默用硬编码 SHA 顶替。
- **门必须能红（实测）**：把副本里的 pin 改成 `000…0` 后必须 exit 1 且 `commit.pinned` 在 `failed`。首次本机验证 rc=0——因为 `python -m v41lab` 把 cwd 放在 `sys.path` 首位，`PYTHONPATH=/tmp/mut` 被真包盖住，跑的还是好清单。改为在副本目录内运行后 rc=1、`failed=['commit.pinned']`；CI 同一步同样在副本内运行，并加了注释说明原因。这是本轮抓到的真问题：**一个不会红的反证等于没有反证**。
- **更新后必须能装**：`pins.json` 由 `[tool.setuptools.package-data]` 打进 wheel；实测 `pip wheel` 后 wheel 内含 `v41lab/pins.json`。
- **未测**：真实 CI 运行（本轮只本地验证 shell 片段与 YAML 解析）、真实 `pip install` 后的 gate 运行。

## 4. 假设无限时间重审方案

更彻底的做法是把清单做成带 schema 校验的类型化配置（例如 pydantic），并在 `provenance` 输出里带 `manifest_sha256`，让台账能引用「我审的是哪一版清单」。当前不做：零依赖是项目约束，且 `pins.json` 由 git 本身版本化，哈希可随时用 `git hash-object` 取。次优已做：`load_pins()` 逐条校验 `commit` 字段类型，测试覆盖三种坏清单。

## 5. 顶级工程师打磨一遍

已做：`load_pins()` 的错误信息带文件名与原因；CLI `--expect-commit` 默认改为 `None` 并从清单解析（原默认值在 import 时固化）；`report.py` 的 provenance 段输出完整 `pins` 映射；README 的计数与 27→30 项说明同步；`docs/evidence.html` 重新生成且不再泄漏开发者 home 路径（`_redact`，带回归测试）。欠：真实 CI 绿尚未取得；`docs/evidence.html` 的 golden 段仍为 BLOCKED（无 SM100，明示）。

## 待办

- [ ] 提交并推送后确认真实 CI 双版本 test 与 provenance job 全绿
- [ ] CI 绿后再决定是否需要把 `commit-flashmla/commit-deepgemm/commit-v32` 的 DRIFT 用例并入主测试套件
- [ ] SM100 到手后生成 kv_layout golden 并跑 PASS 路径（沿用前轮）
