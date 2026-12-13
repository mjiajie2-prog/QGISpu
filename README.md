# Geo3Law — 地理学第三定律工具（QGIS 插件）

**把"地理环境越相似，目标属性越相似"变成可复现、可批量、可引用的 GIS 算子。**

[![QGIS](https://img.shields.io/badge/QGIS-3.34%20LTR%20–%204.x-1f6f78)](https://qgis.org)
[![License: GPL v2+](https://img.shields.io/badge/License-GPL--2.0--or--later-blue)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-lightgrey)](#引用)

---

## 这是什么

地理学第三定律（Zhu et al., 2018）指出：**地理环境越相似，目标属性越相似**。
这句洞见在论文里很常见，在 GIS 里却长期没有对应按钮——常规插值仍然假设"距离近 = 相似"，
而现实中相邻两点的海拔、土壤、气候可能完全不同。

Geo3Law 提供八个 Processing 算法加一个引导式面板：

| 算法 | 作用 |
|---|---|
| `geo3law_selftest` | 00 内置自检：19 项算法断言，无需输入，可进 CI |
| `geo3law_similarity` | 01 相似度图层：每个像元有多像最近的样本（出图前必查） |
| `geo3law_predict` | 02 地理相似性预测：连续目标，相似度加权推断 |
| `geo3law_classify` | 03 相似性分类：类别目标，相似度加权投票 |
| `geo3law_loo_cv` | 04 留一交叉验证：逐样点精度 + 一行汇总指标 |
| `geo3law_sensitivity` | 05 敏感性分析：配置网格的精度曲面 |
| `geo3law_represent` | 06 代表性评分：哪个样点真正在起作用 |
| `geo3law_sampling` | 07 相似性采样设计：贪心 maximin 覆盖环境空间 |

**双形态**：每个功能既是 Processing 算法（可批处理、可进模型、可 `qgis_process`），
也由 Dock 面板以五步工作流串起来（数据 → 模型 → 运行 → 质控 → 复现）。
两者共享同一份核心代码，不存在实现漂移。

**零配置依赖**：核心只用 **numpy + scipy**（QGIS 自带）。
不需要在 OSGeo4W 里 `pip install` 任何东西——这是同类插件最大的流失点。

---

## 安装

```
QGIS → 插件 → 管理并安装插件 → 搜索 "Geo3Law" → 安装
```

或从 ZIP 安装（`dist/geo3law-0.1.3.zip`），或用命令行：

```bash
qgis_process plugins enable geo3law
qgis_process list | grep geo3law
qgis_process run geo3law:geo3law_predict \
    --COVARIATES=/data/cov.tif \
    --SAMPLES=/data/samples.gpkg \
    --FIELD=y --K=12 \
    --OUTPUT=/data/pred.tif
```

要求 QGIS ≥ 3.34 LTR；`metadata.txt` 声明 `supportsQt6=True`，兼容 4.x。

---

## 五分钟上手

1. 准备**同格网、同坐标系**的协变量栅格（DEM、气候、土壤…；多波段可直接整份加入）。
2. 准备带目标字段的**点图层**。
3. 打开面板（工具栏 Geo3Law 图标），① 数据里添加协变量、选样点与字段。
4. 点**"先做交叉验证"**——日志里的 R²/OA 就是这份样本能支撑的精度上限。
5. 点**"生成预测图"**，得到五波段结果。
6. ④ 质控里跑一次**敏感性分析**，看你的核函数选择是否比别的差很多。

---

## 先看效果：一键示范（约 40 秒）

不想先准备数据？仓库里带一套带**采样偏倚**的示范数据（`demo/data/`：508×507 @30 m 小流域，
5 个地形协变量，160 个训练点 + 40 个独立验证点，目标为土壤有机碳），已提交进仓库，开箱即用：

```bash
cd demo && run_all.bat      # 8 个算法、共 10 次调用，结果写入 demo/results/
```

结果（每个数字都由 `demo/results/` 里的溯源记录给出，重跑可直接逐位比对）：

| 指标 | 数值 |
|---|---|
| 独立验证（40 点，模型从未见过） | R² = 0.693，RMSE = 1.148 g/kg |
| 留一交叉验证（n = 158） | R² = 0.717，RMSE = 1.124 g/kg |
| IDW 基线（k=12, p=2，同 40 个验证点） | R² = 0.137，RMSE = 1.976 g/kg |
| 分类 4 级（侵蚀等级，LOO n = 158） | OA = 0.785，Kappa = 0.698 |
| 外推覆盖 | 独立验证点 sim_max 的 p10 = 0.803；预测图外推像元占 3.63% |

第三行是这份数据的要点：同一批验证点上，IDW 的 R² 只有 0.137，按环境相似性推断是 0.693。
相邻样点分处谷底与坡面时，地理距离本身就不可靠，而环境相似性仍然有效。

---

## 输出约定

栅格输出统一五个语义波段，字段名即含义：

| 波段 | 含义 | 怎么用 |
|---|---|---|
| `sim_max` | 到最近样点的相似度 | 低值 = 外推区，应掩膜或单独制图 |
| `sim_mean` | top-k 邻域平均相似度 | 低值 = 局部样本稀疏 |
| `pred` | 相似度加权推断值（分类时为类别码） | 成果图主图层 |
| `uncert` | 邻域加权离散度 / 1−最大类得票率 | 不确定性制图 |
| `extrap` | 0/1 外推标记 | 统计外推面积占比并写进报告 |

样点输出字段：`rep_score`（代表性，全部样本之和 = k）、`used_pixels`、`nn_sim`、
`crowd`、`mean_sim`、`rare`。

**溯源三重写入**：图层元数据、文件内 GDAL 元数据（`gdalinfo` 可见 `GEO3LAW_*`）、
同名 `.geo3law.json` 旁车文件。文件被单独拷走，参数也不会丢。
每个记录带参数指纹，两次运行可直接比对。

---

## 大栅格策略

对 m 个像元、n 个样点，朴素实现需要 m×n 相似度矩阵（1e7 像元 × 1e3 样本 ≈ 80 GB）。
本插件窗口化读取协变量，只计算 `窗口 × n`，立即归约为 top-k 并写盘；
内存由"分块预算"控制（默认 200 万像元/块）。分块与整体计算**逐位一致**，
由自检用例 `chunked_equals_unchunked` 保证。

---

## 验证

不写"经过充分测试"，只给可重跑的数字：

```bash
cd demo && run_all.bat              # 真实 QGIS 跑全部 8 个算法，共 10 次调用
python -m geo3law.core.selftest     # 19 项算法断言，不需要 QGIS
```

当前状态（QGIS 3.44.14 / Python 3.12 / numpy 2.4.6）：**19/19 自检通过、
8/8 算法端到端通过（`EXIT=0` × 10）、示范数据全流程通过**。

0.1.3 是一次**对抗性回归**：另写了四套独立测试台（不复用插件自带断言，属开发期工具，不随插件包分发），
用循环写成的暴力参考实现逐位对照相似度/预测/指标，并故意喂 NULL 目标、
重复坐标、旋转栅格、输出指向输入、取消、缺 CRS 的样点等坏数据。结果与修复：

| 测试台 | 用例 | 0.1.2 | 0.1.3 |
|---|---|---|---|
| 核心数值（独立参考实现） | 12 | 7 通过 | 12 通过 |
| 栅格 I/O 压测 | 19 | 18 通过 | 19 通过 |
| 8 个算法端到端 | 17 | 12 通过 | 17 通过 |
| 面板无头 | 9 | 6 通过 | 9 通过 |

其中三项属于"会产出错误成果或毁数据"：全部 NULL 的目标字段被当成一个类别训练出
假模型；`top_k` 的并列规则对集合不成立（预测最多偏 3.7 个目标单位）；输出路径等于
协变量路径时把原始栅格截断成 2.8 KB。细节与数字见 [CHANGELOG](CHANGELOG.md)。

诚实的对照结果（合成数据，n=800，留一交叉验证）：

| 方法 | R²（无噪声） | R²（噪声 σ=0.15） |
|---|---|---|
| 全局均值 | 0.0000 | 0.0000 |
| 最近邻 | 0.9759 | 0.9454 |
| IDW（k=12, p=2） | **0.9888** | **0.9714** |
| Geo3Law k=12（默认） | 0.9837 | 0.9661 |

**IDW 在这份平滑场上比我们的默认配置略好**（差 0.005）。原因已查明：高斯核在自动带宽下
比 IDW 的 d⁻² 更平滑。这条写在这里而不是藏起来，因为它正是"参数选择会改变结论"的证据——
换线性核或更小带宽即可到 0.986。Geo3Law 的增量价值不在最后一格小数上，
而在外推标记、邻域离散度、代表性评分与类别支持。这张表来自开发期的合成数据基准脚本
（未随插件包分发），真实数据的对照见上文的示范数据结果：同一批验证点上 IDW 0.137、
Geo3Law 0.693。

---

## 架构

```
geo3law/
├── compat.py            QGIS 3↔4 / PyQt5↔6 差异集中处（枚举、QAction、字段类型）
├── params.py            中英双语术语表——UI 文案的唯一来源
├── provider.py          Processing Provider（8 个算法）
├── plugin.py            菜单 / 工具栏 / Dock 生命周期
├── core/                纯 numpy，可脱离 QGIS 导入与测试
│   ├── similarity.py    距离、核/隶属函数、top-k、加权推断
│   ├── engine.py        拟合模型 + 分块栅格映射 + 可靠性输出
│   ├── raster.py        GDAL 窗口读 / 样点采样 / 分块写
│   ├── cv.py            留一交叉验证、敏感性网格
│   ├── design.py        代表性评分、贪心 maximin 选点
│   ├── metrics.py       RMSE / R² / κ / OA（不依赖 sklearn）
│   ├── selftest.py      19 项断言
│   ├── meta.py          溯源记录（元数据 + 旁车 + 文件内）
│   └── qgis_io.py       唯一依赖 PyQGIS 的 core 模块（读样点）
├── algorithms/          8 个 Processing 算法（薄壳：参数 → core → 输出）
└── gui/dock.py          五步引导面板（QgsTask 后台执行、可取消）
```

设计原则：**核心不认识 QGIS**。API 迁移最多影响 `compat.py` 与 `algorithms/` 两层，
不会波及算法本身——这是同类插件在 QGIS 2→3 迁移中死掉的主要原因。

---

## 方法学立场

相似度度量、隶属函数、带宽、k 的选择**会显著影响结果**，不存在唯一正确答案。
本插件不假装有，而是：

- 把两族相似度（距离核 / 逐变量隶属度）、5 种核函数、3 种聚合方式全部暴露；
- 内置敏感性分析，一次输出精度曲面与跨度，跨度 > 0.1 时直接警告；
- 在文档里公开承认局限（协变量决定上限、不是地统计模型、相似 ≠ 因果、样本密度敏感…）。

默认值（高斯核、k=12、带宽系数 1.0、尖锐度 1.0、外推阈值 0.5）是**安全起点，不是推荐值**。

---

## 引用

```bibtex
@software{geo3law2026,
  title  = {Geo3Law: similarity-based prediction, classification and
            sampling design for QGIS},
  author = {{Geo3Law Contributors}},
  year   = {2026},
  version= {0.1.3},
  doi    = {10.5281/zenodo.XXXXXXX},
  url    = {https://github.com/geo3law/geo3law}
}
```

方法学源头：

> Zhu, A.-X., Lu, G., Liu, J., Qin, C.-Z., & Zhou, C. (2018).
> Spatial prediction based on Third Law of Geography. *Annals of GIS*, 24(4), 225–240.
> https://doi.org/10.1080/19475683.2018.1534890

---

## 许可

GPL-2.0-or-later。不是偏好问题：链接 PyQGIS 的插件事实上必须与 GPL 兼容。
全文见 [LICENSE](LICENSE)。

---

## 文档

本 README 即完整的用法说明（安装、五个输出波段的含义、全部参数与字段、验证方式）。
插件的"打开文档"菜单会查找包内 `docs/index.html`；当前版本未随包分发离线文档，
该菜单会回落到本仓库的 README。

参数与字段的细节也可以直接从插件内部查看：Processing 工具箱里每个算法都带双语参数说明，
样点输出的字段含义写在 `.geo3law.json` 旁车记录里。

## 参与

最有价值的贡献不是新算法，而是**反例**：一份"你的方法在这个数据集上失效"的最小复现，
比十个 star 有用。请附协变量、样点与参数 JSON（面板 ⑤ 可直接导出）。
