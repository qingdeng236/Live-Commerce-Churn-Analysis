# 数据集说明 — Project Dataset.xlsx

## 基本信息

| 项 | 内容 |
|---|---|
| 文件名 | `Project Dataset.xlsx` |
| 规模 | 5,630 行 × 19 列（1 个用户 ID + 1 个标签 + 17 个特征） |
| 目标变量 | `Churn`（0 = 未流失，1 = 流失） |
| 流失比例 | 16.8%（948 / 5,630） |
| 缺失字段 | 7 个，缺失比例 4.46%–5.45% |
| 重复记录 | 558 行特征完全重复（9.9%），重复组内标签无冲突 |

## 来源与许可

- 来源：和鲸社区公开项目《直播电商用户流失分析与预测》（https://www.heywhale.com/mw/project/6a678117af47c691713b3c77）
- 性质：公开演示 / 练习数据集，**不是企业真实业务数据**
- 许可：版权归原发布方所有，本仓库仅用于学习与分析演示，不对此数据单独授权；如需商用请自行向原发布方确认
- 与本仓库代码的关系：`LICENSE`（MIT）仅覆盖本仓库的代码与文档，不覆盖本数据集

## 字段字典

| 字段 | 类型 | 含义 | 取值 / 单位 |
|---|---|---|---|
| CustomerID | int | 用户 ID | 唯一，不参与建模 |
| Churn | int | 是否流失（目标变量） | 0 / 1 |
| Tenure | float | 注册时长 | 月 |
| PreferredLoginDevice | object | 偏好登录设备 | Mobile Phone / Pad / Phone（后两者语义重复，未合并） |
| CityTier | int | 城市等级 | 1 / 2 / 3 |
| WarehouseToHome | float | 仓库到用户距离 | — |
| MaritalStatus | object | 婚姻状态 | Married / Single / Divorced |
| AgeGroup | int | 年龄段 | 1=10-19, 2=20-29, 3=30-39, 4=40-49, 5=50-59, 6=60+（1 与 6 为按序号推断，原字典仅举例 2:20-29） |
| Gender | object | 性别 | Male / Female |
| HourSpendOnApp | float | APP 使用时长档位 | 实际仅 0–5 共 6 个离散值，不是连续小时数 |
| OrderCount | float | 订单数 | 笔 |
| OrderAmountHikeFromlastYear | float | 订单金额同比增长 | % |
| DaySinceLastOrder | float | 距上次下单天数 | 天 |
| PreferedOrderCat | object | 偏好品类 | Laptop & Accessory / Mobile Phone / Fashion / Grocery / Household / Others |
| NumberOfStreamerFollowed | int | 关注主播数 | 个 |
| SatisfactionScore | int | 满意度评分 | 1–5 |
| Complain | int | 是否投诉 | 0 / 1 |
| CouponUsed | float | 优惠券使用次数 | 次 |
| DiscountAmount | float | 平均返现（原字典释义 "Average cashback"），本仓库沿用"折扣金额"这一译名 | 元 |

## 缺失值分布

| 字段 | 缺失数 | 缺失比例 | 缺失组流失率 | 非缺失组流失率 |
|---|---|---|---|---|
| Tenure | 264 | 4.69% | 30.68% | 16.16% |
| WarehouseToHome | 251 | 4.46% | 33.47% | 16.06% |
| HourSpendOnApp | 255 | 4.53% | 22.75% | 16.56% |
| OrderCount | 258 | 4.58% | 6.98% | 17.31% |
| OrderAmountHikeFromlastYear | 265 | 4.71% | 5.28% | 17.41% |
| DaySinceLastOrder | 307 | 5.45% | 17.59% | 16.80% |
| CouponUsed | 256 | 4.55% | 3.12% | 17.49% |

## 已知数据问题（原样保留，未修改）

原始数据自带以下瑕疵，本仓库**不修改数据**，只在此登记，避免后续解读踩坑。

| # | 问题 | 实测情况 | 本仓库的处理 |
|---|---|---|---|
| 1 | 登录设备编码不统一 | `Phone`（1,231 人）与 `Mobile Phone`（2,765 人）语义相同，却作为两个类别存在 | 保留原样不合并；解释单变量结论时注意该特征被拆分，重要性被稀释 |
| 2 | APP 使用时长并非连续值 | 实际只有 0–5 共 6 档，其中 3 档 2,687 人 | 仍按连续变量处理，缺失用中位数填充 |
| 3 | 返现 / 折扣译名偏移 | 原字典释义为 "Average cashback"（平均返现） | 不影响建模；业务解读按"返现"理解，不按折扣率理解 |
| 4 | 年龄段区间部分为推断 | 原字典仅举例 `2:20-29`，1 与 6 的区间无原文 | 解释结论时按序号表述，不断言具体年龄边界 |
| 5 | 字典 sheet 列头笔误 | `Description` 拼作 `Discerption` | 无需处理 |
| 6 | "直播"属性仅一处体现 | 仅 `NumberOfStreamerFollowed`（关注主播数）对应直播场景；仓库距离、城市等级、3C 品类（Laptop & Accessory 2,050 单）均为通用电商口径 | 项目定位为「公开项目复现与优化」，不宣称是企业直播业务数据 |

## 使用时必须知道的三件事

1. **不可外推**：该数据存在近确定性结构（深层模型可到 0.98 以上，5,630 行中 558 行重复），绝对指标不能当作真实业务水平，只能比较模型之间的相对排序。
2. **完全分离**：注册时长 ≥ 24 月的 504 名用户流失为 0，该段结论不可用于决策。
3. **列名为英文，Notebook 内部会重命名为中文**（如 `Tenure → 注册时长`），字段映射见 Notebook 第 3 个代码单元。

以上数字均由 `build_metrics.py` 重新计算，与 `metrics.json` 一致，可用 `validate.py` 复核。
