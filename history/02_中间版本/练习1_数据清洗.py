# -*- coding: utf-8 -*-
# 【归档】数据清洗练习脚本：保留决策提示，不参与主流程。
# 运行方式：在项目根目录执行 python archive/练习1_数据清洗.py
"""
练习 1：数据清洗（不看优化版 Notebook，自己决策）
================================================

规则：
1. 不要打开「直播电商用户流失分析与预测_优化版.ipynb」和「详细解释版.py」
2. 每个决策都要写一句"为什么"，写在注释里
3. 卡住了再来问，问的时候带上你已经试过的代码

任务清单：
  [ ] 1. 加载数据，找出所有含缺失值的字段及各自缺失数量
  [ ] 2. 对每个缺失字段，判断缺失的业务含义：
        - 是"没录入"（随机缺失）？
        - 还是"没发生"（比如没下单所以没有订单数）？
        提示：看字段名想业务，再看缺失用户的其他字段有没有规律
  [ ] 3. 对每个缺失字段，比较"缺失用户"和"非缺失用户"的流失率
        （缺失本身可能携带信息）
  [ ] 4. 基于 2、3，给每个字段定填充策略，写清理由。可选项：
        - 用 0 填充
        - 用中位数填充
        - 用均值填充
        - 删除这些行
        - 填充 + 额外加一列"是否缺失"标记
        - 不处理
  [ ] 5. 实现你的填充方案，输出清洗后的 df_clean
  [ ] 6. 验证：df_clean 无缺失值、行数变化符合你的预期

交付：把这个文件发我（或直接说"做完了"），我会逐字段和你的方案对照点评。
"""

import pandas as pd

# ---- 第 1 步：加载数据 ----
df = pd.read_excel('Project Dataset.xlsx')

# 你的代码从这里开始


# ---- 第 2 步：找出缺失字段 ----
# 速查：
#   df.shape                          → 行列数
#   df.isna().sum()                   → 每列缺失数量
#   df.isna().sum()[df.isna().sum() > 0]   → 只看有缺失的列
#   df['某列'].isna().sum()            → 单列缺失数量


# ---- 第 3 步：分析缺失含义与缺失用户的流失率 ----
# 核心写法：按"这一列是否为空"分组，看 Churn 的平均值
#
#   df.groupby(df['Tenure'].isna())['Churn'].agg(['mean', 'count'])
#
# mean = 该组的流失率，count = 该组人数
#
# 想一次看所有列？先把有缺失的列名存成列表，再循环：
#
#   miss_cols = df.isna().sum()[df.isna().sum() > 0].index.tolist()
#   for col in miss_cols:
#       print(col)
#       print(df.groupby(df[col].isna())['Churn'].agg(['mean', 'count']))
#
# 辅助判断"缺失是否有业务含义"：
#   df[df['某列'].isna()].describe()    → 缺失用户的整体画像


# ---- 第 4~5 步：填充策略与实现 ----
# 速查：
#   df_clean['某列'] = df_clean['某列'].fillna(0)
#   df_clean['某列'] = df_clean['某列'].fillna(df_clean['某列'].median())
#   df_clean['某列_missing'] = df_clean['某列'].isna().astype(int)   # 缺失标记（要在 fillna 之前做）
#   df_clean = df_clean.dropna(subset=['某列'])                       # 删掉该列为空的行
#   df_clean = df_clean.drop(columns=['某列'])                        # 整列删掉
#
# 注意顺序：先加 missing 标记，再 fillna，否则标记全是 0
#
df_clean = df.copy()

# 你的方案写这里


# ---- 第 6 步：验证 ----
# 速查：
#   df_clean.shape                     → 行数有没有变
#   df_clean.isna().sum().sum()        → 应该等于 0
#   df_clean.dtypes                    → 检查类型（fillna 有时会把整数列变成 float）
