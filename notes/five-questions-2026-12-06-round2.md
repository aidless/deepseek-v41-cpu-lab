# 五问复盘：deepseek-v41-cpu-lab Z1/Z2/Z3

日期：2026-12-06（第二轮，用户「全做」授权）
对象：`aidless/deepseek-v41-cpu-lab` 新增 sparse-cost / golden / crosscheck 三命令
范围：42 项命名自测、43 项单元测试；零第三方依赖不变。

## 1. 性能 ×100

不适用，不假报。公式库无热路径。真实收益：sparse-cost 把审计报告 §6 的 FLOPs 表变成一条命令（原来要手算 2·n²·H·(dk+dv)）；crosscheck 把两套块模型的口径分叉变成 1,459 项自动对拍。判据：`v41lab sparse-cost` 三组长度与报告表 1.5% 内一致——15/15 golden 检查全绿。

## 2. 删掉一半代码保留功能

审视过，不删。新增 ~450 行里公式 ~120、框架 ~130、测试 ~200。golden 框架的 Probe/Verdict dataclass 可压成 dict（省 ~40 行），但会丢掉「BLOCKED 原因必须带 hint」的结构约束——那是本轮的核心诚实性设计，不删。测试占 44%，删测试凑数违反反造假约束。

## 3. 边界与漏洞

- **修掉两个真 bug**：①indexer FLOPs 初版误用 QK+AV 双项（2×偏大），首跑 9/15 golden 检查红；改为 MQA logits 单项 `2·n²·hi·di` 后 15/15 绿。②golden 探针在 import 时绑定函数引用，mock 无法替换导致 3 个单测红；改为运行时查表后全绿。两次都是「自测先红后绿」，门有效。
- **诚实性设计**：golden 无 SM100/nvcc/golden 文件时输出 BLOCKED + exit 3，CI 显式断言这一点——防止未来有人把「没跑」写成「通过」。
- **已防**：非整除 ratio、零长度、坏 shape、坏 offset 均抛错；crosscheck 对 paged-kv 缺席报 SKIPPED 而非 PASS。
- **未测**：真实 SM100 对拍（硬件 blocked，明示）；dflash/so-fork 仍在 roadmap。

## 4. 假设无限时间重审方案

最优形态是把 golden 案例扩到 yoco/sparse-cost 并接 CI 的硬件 runner；当前不做，因为没有 SM100。次优是 crosscheck 直接链接 paged-kv 的 C++ 头文件做编译期对拍（现在跑其测试二进制，已足够：74+133 全绿）。不引入 numpy/torch。

## 5. 顶级工程师打磨一遍

已做：错误类型分化、exit code 语义化（0/1/2/3）、JSON assumptions 显式、selftest 计数=PASS 行数（L-ops-1263）、CI 增加 golden-BLOCKED 断言与 sparse-cost/crosscheck 冒烟、README provenance 补 V3.2 配置与 paged-kv 锚点。欠：mypy 未跑；dflash/so-fork 未实现（roadmap 明示）。

## 待办

- [ ] dflash / so-fork 命令（各带命名检查）
- [ ] SM100 到手后生成 kv_layout golden 并跑 PASS 路径
- [ ] mypy strict 一遍
