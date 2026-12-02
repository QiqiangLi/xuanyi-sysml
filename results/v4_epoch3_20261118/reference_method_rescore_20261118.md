# V4 方法评分修订：按参考答案核对

本次只重算方法名称匹配，不重新生成回答，不修改训练/测试数据，也不改动工作与依赖分数。此前 v4_evaluation_report.md 使用语义适用性评审口径，31/42为已确定正确、另11题未决；它与本次参考答案匹配不是同一指标，不能混用。旧报告保留供追溯，本文件是参考答案口径的修订结果。

本次规则：模型声明的方法名必须属于该题冻结的 accept_methods，精确匹配，不做语义扩展；同时记录 references 的方法键以便核对。多答案题命中任一允许方法即可，不要求输出全部方法。名称属于七法不等于命中该题参考方法。

|题型|每模型题数|基模命中|适配器命中|
|---|---:|---:|---:|
|全部|42|0/42（0%）|23/42（54.76%）|
|纯自然语言需求|22|0/22（0%）|10/22（45.45%）|
|含模型事实/标识的叙述|20|0/20（0%）|13/20（65.00%）|

方法指标差距为54.76个百分点。工作、依赖分数仍按原独立评分口径，不因本次方法匹配结果连带清零。本次不是重新进行方法语义合理性判定，也不是七法名称合法率。

## 逐题方法名称对照

|题号|基模方法|适配器方法|允许参考方法|基模命中|适配器命中|
|---|---|---|---|---:|---:|
|HYB-OLD-T2-NEW-002|基于场景的需求工程方法 (Scenario-Based Requirements Engineering)|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-003|需求驱动的系统工程方法 (Requirements-Driven Systems Engineering)|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-011|需求驱动的系统架构分解与接口状态映射法|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-010|需求驱动的系统边界界定与组成分解法|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-008|需求驱动的系统架构分解与追踪映射|OOSEM|OOSEM / SYSMOD|0|1|
|HYB-OLD-T2-NEW-012|基于需求驱动的功能分解与逻辑分配方法|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-013|需求驱动的系统架构分解与接口定义方法|OPM|OOSEM / SYSMOD|0|0|
|HYB-OLD-T2-NEW-014|需求驱动的系统工程方法 (Requirements-Driven Systems Engineering)|RePoSyD|OOSEM / SYSMOD|0|0|
|V3-ADD-ARCADIA-TEST-002|基于行为序列的逻辑责任缺口分析与接口需求推导|JPL State Analysis|Arcadia|0|0|
|V3-ADD-ARCADIA-TEST-001|基于功能交互与数据流的逻辑协同缺口分析法|Arcadia|Arcadia|0|1|
|V3-ADD-ARCADIA-TEST-003|基于责任分配差异的功能分解与追踪论证法|OOSEM|Arcadia|0|0|
|V3-ADD-ARCADIA-TEST-004|基于接口缺口分析的逻辑责任推导法|OOSEM|Arcadia|0|0|
|V3-ADD-OPM-TEST-001|基于数据流与状态边界的对象身份映射分析|OPM|OPM|0|1|
|V3-ADD-OPM-TEST-003|语义概念区分与状态流建模|OPM|OPM|0|1|
|V3-ADD-OPM-TEST-002|基于用例驱动的概念模型构建法|OPM|OPM|0|1|
|V3-TEST-JPL-001|基于状态机与反馈控制回路的增量式需求建模|JPL State Analysis|JPL State Analysis|0|1|
|V3-TEST-JPL-002|基于状态与约束的增量需求建模法|JPL State Analysis|JPL State Analysis|0|1|
|V3-TEST-JPL-003|基于数据融合的状态估计与门控放行规划|JPL State Analysis|JPL State Analysis|0|1|
|V3-ADD-OPM-TEST-004|对象存续与状态转换追踪法|OPM|OPM|0|1|
|V3-TEST-REP-002|需求驱动变更影响分析与追溯规划|RePoSyD|RePoSyD|0|1|
|V3-TEST-REP-001|需求驱动的信息架构与交付映射法|RePoSyD|RePoSyD|0|1|
|V3-TEST-JPL-004|基于缺口分析的架构定义法|JPL State Analysis|JPL State Analysis|0|1|
|V3ADD-PBSE-TEST-009|基于约束的配置完整性门禁规划|OOSEM|PBSE|0|0|
|V3ADD-PBSE-TEST-010|基于需求追溯的配置一致性分析与模式演进决策|RePoSyD|PBSE|0|0|
|V3-TEST-REP-003|基于契约的协同变更控制与双向追溯建模|RePoSyD|RePoSyD|0|1|
|V3-TEST-REP-004|需求驱动的系统工程方法（Requirements-Driven Systems Engineering）|RePoSyD|RePoSyD|0|1|
|V3ADD-PBSE-TEST-012|语义差异分析与通用化评估法|RePoSyD|PBSE|0|0|
|V3ADD-PBSE-TEST-011|基于接口扩展的模式化建模方法|OOSEM|PBSE|0|0|
|V4-NL-TEST-ARCADIA-001|基于需求分解与组织行为建模的对比分析|Arcadia|Arcadia / SYSMOD|0|1|
|V4-NL-TEST-OPM-001|基于需求分解与行为建模的SysML v2概念规划|OPM|OPM / OOSEM|0|1|
|V4-NL-TEST-OPM-002|基于需求分解与数据流建模的 SysML v2 规划方法|OPM|OPM / OOSEM|0|1|
|V4-NL-TEST-ARCADIA-002|基于场景的权衡分析 (Scenario-Based Trade-off Analysis)|JPL State Analysis|Arcadia / OOSEM / SYSMOD|0|0|
|V4-NL-TEST-JPL-001|基于需求分解与行为建模的迭代规划方法|JPL State Analysis|JPL State Analysis / OOSEM|0|1|
|V4-NL-TEST-JPL-002|基于需求分解与行为状态建模的MBSE方法|JPL State Analysis|JPL State Analysis / OOSEM|0|1|
|V4-NL-TEST-PBSE-001|基于需求分解与差异分析的模块化架构规划|OPM|PBSE / RePoSyD / OOSEM|0|0|
|V4-NL-TEST-PBSE-002|基于需求分解与差异化的模块化建模方法|OPM|PBSE / SYSMOD|0|0|
|V4-NL-TEST-OOSEM-001|基于需求与架构权衡的迭代规划方法|Arcadia|OOSEM / Arcadia / SYSMOD|0|1|
|V4-NL-TEST-OOSEM-002|基于需求的模块化接口规划法|OOSEM|OOSEM / Arcadia|0|1|
|V4-NL-TEST-RePoSyD-002|基于需求追溯的架构分解与接口定义方法|RePoSyD|RePoSyD / Arcadia|0|1|
|V4-NL-TEST-RePoSyD-001|需求驱动的功能与接口分解法|RePoSyD|RePoSyD / SYSMOD|0|1|
|V4-NL-TEST-SYSMOD-001|基于需求与用例的边界澄清法|OPM|SYSMOD / OOSEM|0|0|
|V4-NL-TEST-SYSMOD-002|基于需求分解与场景分析的MBSE规划方法|RePoSyD|SYSMOD / OOSEM|0|0|