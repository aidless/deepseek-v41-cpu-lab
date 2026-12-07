# 五问复盘：deepseek-v41-cpu-lab Day 1 切片

日期：2026-12-06
对象：新仓库 `aidless/deepseek-v41-cpu-lab`（本地 commit `3c34cb1`，已推送 main）
范围：`kv-layout` + `yoco` 两个命令、20 项命名自测、21 项单元测试；零第三方依赖。

## 1. 性能 ×100

**不适用，且不许假报。** 这是公式参考库，不是热路径；单次 CLI 运行 ~50ms，瓶颈是 Python 解释器启动，不是算法。没有可测的吞吐基线，也没有把任何计算变快 100 倍的空间。真实收益在别处：把审计报告里的公式变成任何人 30 秒能复算的命令（原来要读 900 行 C++）。判据：`git clone && python3 -m v41lab selftest` 在无 GPU/无 torch 机器上全绿——本机已验证 20/20。

## 2. 删掉一半代码保留功能

**审视过，不删。** 全部 671 行里：公式实现 ~200 行、自测 ~70 行、单测 ~120 行、CLI ~110 行、README/pyproject/LICENSE ~170 行。可砍的是 CLI 的 markdown 输出分支（~10 行）与 dataclass 包装（~30 行），但前者是用户明确要的「JSON+Markdown+退出码」，后者让 JSON 字段有单一出处。测试占 28%，删测试凑「一半」违反反造假约束。结论：当前体量已是该功能的最小完整形态。

## 3. 边界与漏洞

- **已证实并防住**：`block_size % ratio != 0` → exit 2（实测 bad_ratio_rc=2）；window≤0、chunk 越界、position 越界均抛错非静默。
- **已证实的语义陷阱写进了测试**：完全早于 keep 区的 chunk 仍保留 1 个占位 token（`compact_chunk_guard_19`）；mask 不减 query 行数（README/assumptions 明示）。
- **诚实标注的缺口**：`kv-layout` 只算 SWA state slot + 统一 ratio 的 paged block，不含压缩 state 张量与 index KV——JSON 的 `assumptions` 数组明说，不冒充完整布局。
- **未测**：与生产 C++ 的对拍（本机无 SM100）；`pip install -e .` 的 console script 入口（只测了 `python3 -m`）。
- **修过的真 bug**：初版 `layout_defaults` 自测用了默认 backtracking=0 却断言 213888（那是 backtracking=7 的值），首跑即红，改为显式传参后绿——自测确实能失败，不是装饰。

## 4. 假设无限时间重审方案

最优形态不是加更多命令，而是**每条公式带「来源锚点 + 独立对拍」**：现在 provenance 写在 README，下一步应把 `path:line` 放进每个函数的 docstring，并在有 SM100 时用真实 DeepInfer 输出做 golden-file 对拍。roadmap 三个命令（sparse-cost/dflash/so-fork）各自先写命名检查再实现，宁慢勿虚。当前不做：不引入 numpy/torch「顺便加速」，那会破坏零依赖卖点。

## 5. 顶级工程师打磨一遍

已做的打磨：错误类型分化（LayoutError/YocoError）、fail-closed 退出码（0/1/2）、JSON assumptions 显式声明口径、selftest 每检查一行 PASS 且计数=实际行数（符合 L-ops-1263 约定）、README 给逐字可跑的复现命令。还欠的：CI workflow（GitHub Actions 跑 unittest+selftest）尚未建；type hints 已全但没跑 mypy。这两项列入待办，不冒充已完成。

## 待办

- [ ] 加 GitHub Actions CI（unittest + selftest，双 Python 版本）
- [ ] `pip install -e .` 后验证 `v41lab` console script
- [ ] roadmap：sparse-cost / dflash / so-fork（各带命名检查）
- [ ] 有 SM100 时与生产实现对拍 golden files

---

# 第二轮迭代（2026-12-06，dflash + so-fork）

## 1. 性能 ×100
不适用，不假报。dflash 的 `marginal_equals_target` 对 3 词表要枚举 `Zp·Zq` 个 draw，是**故意穷举**（证明恒等式），不是采样器；生产路径 O(vocab)。可测指标只有「自测墙钟」：48 项 ~0.08s，60 个单测 ~0.10s，瓶颈是解释器启动。没有 100× 空间。

## 2. 删掉一半代码保留功能
审视后不删。dflash 的 `heights_cdf` 与 `sweep_rejection` 在功能上可由 `marginal_equals_target` 内部重写，但它们是**可独立引用的教学/对拍单元**，删了会让「拒绝采样怎么工作」无法单点验证。so-fork 的 `copy_with_state` 是修复方向的可执行反例，不是死代码。当前总量 ~900 行，仍是该功能的最小完整形态。

## 3. 边界与漏洞
- 已防：`s` 越界、零 draft 权重、p==q 残差未定义、负权重、空分布全部抛 `DflashError`；so-fork 明确「definition 保留 / progress 重置」两平面。
- 已诚实标注：dflash 只覆盖 `x>=0`，`x=-1` outside-mass 路径未建模；CUDA 用定点+树搜索，本库用精确有理数，**不是** kernel 的性能等价物；so-fork 是状态记录复现，不是跑真实 xgrammar。
- 修过的真 bug：so_fork 重名 dataclass 导致 `copy_without_status` 引用旧类（运行时静默错类），已删重复定义——这类错误单测不一定抓到，靠 mypy strict 暴露。
- 未测：`--s` 只用于展示，未做 CLI 级 fuzz；xgrammar 真实回滚仍只在审计报告的 CPU 探针里。

## 4. 假设无限时间重审方案
最优不是继续加命令，而是把「可复算证据」做成**一条命令产出全部 JSON + 一个 HTML 对照页**。当前 5 命令各输出各的，读者要自己拼。下一步应加 `v41lab report --out docs/evidence.html`，把 kv/yoco/sparse/golden/crosscheck/dflash/so-fork 的结果与假设渲染成单页——但这是新功能，不在本轮范围。

## 5. 顶级工程师打磨一遍
已做：mypy strict 0 error、48 项命名自测每行 PASS 且计数=行数、60 单测、CI 加 strict type check 与两命令冒烟、README 命令表与计数同步、失败路径 exit 2/3 分流。还欠：`--s` 的 fuzz、dflash 的 outside-mass 建模、so-fork 接真实 xgrammar。均列入待办，不冒充完成。

## 待办（本轮新增）
- [ ] dflash 支持 `x=-1` outside mass
- [ ] `v41lab report` 单页证据渲染
- [ ] so-fork 接真实 xgrammar（需 CPU 版）

---

# 第三轮迭代（2026-12-07，outside-mass + report + xgrammar）

## 1. 性能 ×100
不适用，不假报。三件新增都是**覆盖度**而非速度：outside-mass 把 DFlash 采样域补完整；report 把 7 个 JSON 合成一页；xgrammar-probe 把「模拟状态复现」升级为「真实 matcher 行为验证」。可测的是 73 单测 7.2s、50 自测 ~0.1s，没有 100× 空间。

## 2. 删掉一半代码保留功能
审视后不删。report.py 的 HTML 与 Markdown 两套渲染不是重复：CI 用 Markdown（可 grep 断言），用户用 HTML（浏览器一页审）。xgrammar_probe 的 SKIPPED 分支不是死代码：零依赖是本仓卖点，缺依赖时必须显式标 SKIPPED 而非静默 pass（呼应 golden 的 BLOCKED exit 3）。

## 3. 边界与漏洞
- 已防：outside<0 拒绝；x=-1 永不接受且永不从残差采样（5 项新单测钉住）；report 保留 BLOCKED 不丢；xgrammar 缺失报 SKIPPED。
- 已证实的真结论：真实 xgrammar `fork()` 保留状态（子 mask `[1,3]`），新建 matcher（模拟 `copy_without_status`）回到 `[0]`——**状态丢失在 DeepInfer 的 copy 方法，不在 xgrammar**。这把上一轮的 latent defect 从「状态记录复现」升级为「真实库行为证明」。
- 未测：CUDA bitmask kernel、engine loop、DeepInfer 的 trigger/bound 包装（需 deepinfer 在 PYTHONPATH）；report 的 HTML 只做了结构断言没做浏览器截图。
- 修过的真 bug：`sweep_rejection` 的 walrus 写法和 xgrammar `np.full` 参数顺序，都在 RED→GREEN 里抓到。

## 4. 假设无限时间重审方案
最优不是继续加命令，而是把 `report` 变成**可提交的对拍基线**：golden 文件从 BLOCKED 变 PASS 时，report 自动 diff 两次结果。当前不做：不引 xgrammar 进硬依赖（会破坏零依赖卖点），不伪造 SM100 结果。

## 5. 顶级工程师打磨一遍
已做：TDD RED→GREEN（先写 6 项 outside 测试跑红再实现）、mypy strict 0 error / 14 files、73 单测、50 自测计数=行数、CI 加 xgrammar 安装与两命令冒烟、README 命令表与计数同步、SKIPPED/BLOCKED 显式退出语义。还欠：report HTML 浏览器截图、DeepInfer 包装层的 xgrammar 探针。列入待办。

## 待办（本轮新增）
- [ ] DeepInfer trigger/bound 包装层的真实 xgrammar 探针（需 deepinfer PYTHONPATH）
- [ ] report HTML 浏览器截图验证（dark theme / 移动宽度）
- [ ] SM100 golden producer（有硬件时）

---

# 第四轮迭代（2026-12-07，source drift gate）

## 1. 性能 ×100
不适用，不假报。本轮新增的是**证伪能力**：v41lab 不再只算自己的公式，而是读真实 DeepInfer 源码（pinned `68f0edbe`）逐条对拍，漂移就 exit 1。收益是把「研究结论」变成可重跑的门，不是把计算变快。

## 2. 删掉一半代码保留功能
不删。provenance.py 的 AST 解析（字节 profile）与文本断言（guard/公式/字段）覆盖两类不同漂移；删任一类就漏掉一半公式。报告新增第 8 节也是必要：不把门结果放进单页证据，审稿人看不到。

## 3. 边界与漏洞
- 已防：源码缺失 → BLOCKED exit 3；commit 漂移 → DRIFT；字节 profile 改 512→256、guard 改 0→1、align 公式改、fork 复制 progress 字段——四种篡改各一条反证，全被抓到（tests/test_provenance.py 7 项）。
- 修过的真 bug：正则 `return (.+)` 贪婪吞到几百行导致假 DRIFT，改 `[^\n]+` 后 PASS；这是「门必须能红」之外的「门不能假红」。
- 未测：DeepInfer 源码 commit 变了但公式没变会误报 DRIFT（设计如此——强制显式 `--expect-commit` 更新）；没有 CI job 拉真实源码（只读本机 checkout）。

## 4. 假设无限时间重审方案
最优形态是让 CI 也拉 pinned DeepInfer 做每日 provenance，这样上游改公式当天就报；当前只在本地/报告里跑。不做：不改上游、不把路径写死成 GitHub API token。

## 5. 顶级工程师打磨一遍
已做：TDD 反证 5 条 + real PASS；只读源码（无 import torch）；exit 0/1/3 三态；命名自测 51；80 单测；mypy strict 15 files 0 error；README/CI/report 全同步。还欠：CI 定时拉源码 job。列入待办。

## 待办（本轮新增）
- [x] CI 加每日 job 拉 DeepInfer pinned commit 跑 provenance（需网络，谨慎）
- [ ] 对拍扩展到 V3.2 sparse kernel 与 sampler 常量

---

# 第五轮迭代（2026-12-07，CI 每日对拍）

## 1. 性能 ×100
不适用，不假报。真实收益是把「发现上游漂移」从人工想起来跑变成每天 03:17 UTC 自动跑 + 每次 push/PR 跑；判据是 workflow 文件含 `schedule.cron`、`provenance` job、pin HEAD 断言、tamper 反证，CI 双版本+runs-on 实测绿。

## 2. 删掉一半代码保留功能
不删。保留 test job 的 `/nonexistent` BLOCKED 断言（证明缺源不静默 PASS）与独立 provenance job 的真实源码 PASS——两者测的是不同承诺，删一就缺一类。

## 3. 边界与漏洞
- 已防：CI job 显式 `test "$(git -C DeepInfer rev-parse HEAD)" = <pin>`，fetch 失败/错 commit 立即红；tamper 四项各一条反证；`V41LAB_DEEPINFER_SOURCE` env 可配，CI 无本地 checkout 时不误 skip（job 内先 fetch 再跑）。
- 修过：`tests/test_provenance.py` 的 SOURCE 曾硬编码本机路径导致 CI 必红；改为 env 优先 + 默认本地路径。
- 未测：GitHub Actions 上 `actions/checkout@v4` 对 `deepseek-ai/DeepInfer` pinned SHA 的 shallow fetch 是否受 rate limit（推送后 CI 实跑验证）。

## 4. 假设无限时间重审方案
最优是不 pin 固定 commit 而每日拉 `main` 自动重算「本仓公式是否仍命中当前源码」；当前 pin 是刻意选择：pin 让每日红只可能是源码被篡改/仓库被攻击，而上游正常演进不会误报。代价是上游改公式需要人工更新 pin 并发版——已在 README 写明，避免「每日无理由红」。

## 5. 顶级工程师打磨一遍
已做：workflow 加 `schedule` + `workflow_dispatch`；独立 `provenance` job 拉 pinned 源并跑真实门 + tamper 反证；README 加“Continuous drift detection”段；test job 改名为 BLOCKED 断言；本地 80 单测/51 自测/mypy strict 绿；报告 8 节含 provenance。欠：CI 实跑绿（推送后验证）。

---

# 第六轮迭代（2026-12-07，对拍扩展到 V3.2 sparse kernel + DFlash sampler）

## 1. 性能 ×100
不适用，不假报。本轮仍是证伪能力：对拍从 10 项扩到 **27 项**（+6 V3.2 配置、+6 FlashMLA PR #98 topk 契约、+2 DeepGEMM PR #200 logits 分配、+3 DFlash p_star/accepted/heights）。收益=审计报告里「谁真只算 top-k」的结论也进每日门；判据=`v41lab provenance --source … --v32 … --flashmla … --deepgemm …` 输出 PASS + 27 checks。

## 2. 删掉一半代码保留功能
不删。四组检查各自独立：V3.2 常量（成本模型底数）、FlashMLA（真稀疏证据）、DeepGEMM（稠密 logits 证据）、DFlash（采样公式）；删任一组就有一份报告的结论失去每日守护。

## 3. 边界与漏洞
- 已防：可选源缺失 → `skipped_sources` 且不静默 PASS；CI 设 `V41LAB_REQUIRE_SOURCES=1` 时缺 checkout 直接 fail；四源 HEAD 各自断言；四类篡改（index_topk、topk 对齐、logits 分配、p_star）各有反证。
- 修过：`_mk_row` 缺返回注解（mypy）；`torch.empty` 与源码 `torch::empty` 前缀不匹配导致假 DRIFT；test_provenance 仍断言 10 项、fixture 未含 random_sampling.py。
- 未测：CI 上 FlashMLA/DeepGEMM 的 PR-head SHA 是否仍可从主仓 shallow fetch（推送后验证）。

## 4. 假设无限时间重审方案
最优是让 `provenance` 直接 `git clone` 四个源（自包含），现在靠调用方传路径——因为 v41lab 的卖点是零依赖/只读，自己 clone 会引入网络与磁盘副作用。次优是 `--all-pins` 从一份 JSON 读四个 SHA，当前硬编码在 CI 与测试常量里，两处漂移风险已知但由 CI 断言兜底。

## 5. 顶级工程师打磨一遍
已做：27 项检查分四个 section、可选源 env/CLI 双通道、report 自动带 extras、CI 四源 checkout + pin 断言 + tamper 双套件、README 命令示例、selftest 52、85 单测、mypy strict 0 error、五问登记。欠：CI 实跑绿。

## 待办（本轮新增）
- [ ] 把四个 pin 收敛到 `pins.json`，CI 与测试共用一份
- [ ] 对拍再扩到 sampler 的 RNG/seed 语义（需要更多锚点）
