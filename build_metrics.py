"""重算本项目全部关键指标，输出 metrics.json（文档唯一事实源）。

用法：
    python build_metrics.py            # 写入 metrics.json
    python build_metrics.py --print    # 同时打印摘要

约定：
- 所有数字由本脚本从 Project Dataset.xlsx 计算得出，文档只引用 metrics.json。
- 模型参数与 Notebook《直播电商用户流失分析与预测_优化版.ipynb》保持一致。
"""

import argparse
import json
import warnings
from math import log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'Project Dataset.xlsx'
OUT_PATH = ROOT / 'metrics.json'
SEED = 42

COL_MAP = {
    'CustomerID': '用户ID', 'Churn': '流失', 'Tenure': '注册时长',
    'PreferredLoginDevice': '偏好登录设备', 'CityTier': '城市等级',
    'WarehouseToHome': '仓库到家距离', 'MaritalStatus': '婚姻状态',
    'AgeGroup': '年龄段', 'Gender': '性别', 'HourSpendOnApp': 'APP使用时长',
    'OrderCount': '订单数', 'OrderAmountHikeFromlastYear': '订单金额增长',
    'DaySinceLastOrder': '距上次下单天数', 'PreferedOrderCat': '偏好品类',
    'NumberOfStreamerFollowed': '关注主播数', 'SatisfactionScore': '满意度评分',
    'Complain': '投诉', 'CouponUsed': '优惠券使用次数', 'DiscountAmount': '折扣金额',
}

MODEL_COLS = ['流失', '注册时长', '城市等级', '仓库到家距离', '婚姻状态',
              '年龄段', '性别', 'APP使用时长', '订单数',
              '订单金额增长', '距上次下单天数', '偏好品类',
              '关注主播数', '满意度评分', '投诉',
              '优惠券使用次数', '折扣金额', '偏好登录设备']
CAT_COLS = ['婚姻状态', '性别', '偏好品类', '偏好登录设备']


def r3(x):
    return round(float(x), 3)


def pct(x):
    return round(float(x) * 100, 2)


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR，返回校正后 q 值。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def load_clean():
    raw = pd.read_excel(DATA_PATH)
    df = raw.rename(columns=COL_MAP)

    miss = {}
    for col in df.columns:
        n = int(df[col].isnull().sum())
        if n:
            miss[col] = {'n_missing': n, 'pct_missing': pct(n / len(df))}

    # 缺失 vs 非缺失流失率
    miss_churn = {}
    for col in miss:
        mask = df[col].isnull()
        miss_churn[col] = {
            'churn_rate_missing': pct(df.loc[mask, '流失'].mean()),
            'n_missing': int(mask.sum()),
            'churn_rate_not_missing': pct(df.loc[~mask, '流失'].mean()),
            'n_not_missing': int((~mask).sum()),
        }

    # 主模型口径：连续变量中位数填充，订单数/优惠券用 0 填充
    for col in ['注册时长', '仓库到家距离', 'APP使用时长', '订单金额增长', '距上次下单天数']:
        df[col] = df[col].fillna(df[col].median())
    df['订单数'] = df['订单数'].fillna(0)
    df['优惠券使用次数'] = df['优惠券使用次数'].fillna(0)

    return raw, df, miss, miss_churn


def eda(df, raw):
    m = {}
    m['n_users'] = int(len(df))
    m['n_features'] = int(raw.shape[1] - 2)
    m['n_churned'] = int(df['流失'].sum())
    m['churn_rate'] = pct(df['流失'].mean())
    m['retain_rate'] = pct(1 - df['流失'].mean())

    # 注册时长分组
    bins = [0, 2, 4, 8, 12, 24, 100]
    labels = ['0-2月', '3-4月', '5-8月', '9-12月', '13-24月', '24月+']
    g = pd.cut(df['注册时长'], bins=bins, labels=labels)
    tab = df.groupby(g, observed=True)['流失'].agg(['count', 'sum', 'mean'])
    m['tenure_bins'] = {str(k): {'n': int(v['count']), 'churned': int(v['sum']),
                                 'churn_rate': pct(v['mean'])}
                        for k, v in tab.iterrows()}
    m['tenure_lt1m'] = {'n': int((df['注册时长'] < 1).sum()),
                        'churn_rate': pct(df.loc[df['注册时长'] < 1, '流失'].mean())}
    m['tenure_1_3m'] = {'n': int(df['注册时长'].between(1, 3).sum()),
                        'churn_rate': pct(df.loc[df['注册时长'].between(1, 3), '流失'].mean())}
    m['tenure_lt4m'] = {'n': int((df['注册时长'] < 4).sum()),
                        'churn_rate': pct(df.loc[df['注册时长'] < 4, '流失'].mean())}
    m['tenure_ge24m'] = {'n': int((df['注册时长'] >= 24).sum()),
                         'churned': int(df.loc[df['注册时长'] >= 24, '流失'].sum()),
                         'churn_rate': pct(df.loc[df['注册时长'] >= 24, '流失'].mean())}
    m['tenure_corr_with_churn'] = r3(df['注册时长'].corr(df['流失']))

    # 分类维度
    def group_rates(col):
        t = df.groupby(col)['流失'].agg(['count', 'mean'])
        return {str(k): {'n': int(v['count']), 'churn_rate': pct(v['mean'])}
                for k, v in t.iterrows()}

    for col in ['婚姻状态', '年龄段', '城市等级', '性别', '偏好品类', '偏好登录设备', '满意度评分', '投诉']:
        m.setdefault('group_rates', {})[col] = group_rates(col)

    m['complain_ratio'] = r3(df.loc[df['投诉'] == 1, '流失'].mean()
                             / df.loc[df['投诉'] == 0, '流失'].mean())
    m['complain_corr'] = r3(df['投诉'].corr(df['流失']))

    # 行为特征均值
    beh = {}
    for col in ['APP使用时长', '订单数', '距上次下单天数', '关注主播数', '优惠券使用次数',
                '折扣金额', '仓库到家距离', '订单金额增长']:
        beh[col] = {'mean_not_churn': round(float(df.loc[df['流失'] == 0, col].mean()), 2),
                    'mean_churn': round(float(df.loc[df['流失'] == 1, col].mean()), 2)}
    m['behavior_means'] = beh

    # 相关性（与流失）
    num_cols = ['注册时长', '城市等级', '仓库到家距离', '年龄段', 'APP使用时长', '订单数',
                '订单金额增长', '距上次下单天数', '关注主播数', '满意度评分', '投诉',
                '优惠券使用次数', '折扣金额']
    corr = df[num_cols].corrwith(df['流失']).sort_values(key=abs, ascending=False)
    m['corr_with_churn'] = {k: r3(v) for k, v in corr.items()}
    cm = df[num_cols].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(cm, 0)
    m['max_abs_feature_corr'] = r3(cm.max())
    return m


def stat_tests(df):
    rows = []
    cat_cols = ['投诉', '年龄段', '性别', '婚姻状态', '城市等级', '偏好品类',
                '偏好登录设备', '满意度评分']
    for col in cat_cols:
        chi2, p, dof, _ = chi2_contingency(pd.crosstab(df[col], df['流失']))
        rows.append({'variable': col, 'test': 'chi2', 'stat': r3(chi2), 'p': float(p)})

    cont_cols = ['注册时长', 'APP使用时长', '订单数', '仓库到家距离', '折扣金额',
                 '优惠券使用次数', '订单金额增长', '距上次下单天数', '关注主播数']
    for col in cont_cols:
        u, p = mannwhitneyu(df.loc[df['流失'] == 0, col], df.loc[df['流失'] == 1, col])
        rows.append({'variable': col, 'test': 'mannwhitneyu', 'stat': r3(u), 'p': float(p)})

    q = bh_fdr([r['p'] for r in rows])
    for r, qq in zip(rows, q):
        r['q_fdr'] = float(qq)
        r['significant_raw'] = bool(r['p'] < 0.05)
        r['significant_fdr'] = bool(qq < 0.05)
    return {
        'n_tests': len(rows),
        'n_significant_raw': sum(r['significant_raw'] for r in rows),
        'n_significant_fdr': sum(r['significant_fdr'] for r in rows),
        'not_significant': [r['variable'] for r in rows if not r['significant_raw']],
        'tests': rows,
    }


def build_model_frame(df, with_missing_flags=False):
    src = df.copy()
    if with_missing_flags:
        raw = pd.read_excel(DATA_PATH).rename(columns=COL_MAP)
        for col in ['注册时长', '仓库到家距离', 'APP使用时长', '订单金额增长']:
            src[col + '_missing'] = raw[col].isnull().astype(int).values
    cols = MODEL_COLS + ([c for c in src.columns if c.endswith('_missing')] if with_missing_flags else [])
    frame = pd.get_dummies(src[cols], columns=CAT_COLS, drop_first=True)
    for c in frame.columns:
        if frame[c].dtype == bool:
            frame[c] = frame[c].astype(int)
    X = frame.drop(columns=['流失'])
    y = frame['流失']
    return X, y


def models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)

    spw = (y_train == 0).sum() / (y_train == 1).sum()

    lr = LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced').fit(Xtr_s, y_train)
    rf = RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_leaf=20, random_state=SEED,
                                class_weight='balanced', n_jobs=-1).fit(X_train, y_train)
    xgbm = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03,
                             reg_alpha=2, reg_lambda=2, subsample=0.7, colsample_bytree=0.7,
                             min_child_weight=5, scale_pos_weight=spw, random_state=SEED,
                             eval_metric='auc').fit(X_train, y_train)

    preds = {}
    for name, model, Xtr, Xte in [('lr', lr, Xtr_s, Xte_s), ('rf', rf, X_train, X_test),
                                  ('xgb', xgbm, X_train, X_test)]:
        prob = model.predict_proba(Xte)[:, 1]
        pred = model.predict(Xte)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        pred30 = (prob >= 0.30).astype(int)
        tn3, fp3, fn3, tp3 = confusion_matrix(y_test, pred30).ravel()
        pred50 = (prob >= 0.50).astype(int)
        tn5, fp5, fn5, tp5 = confusion_matrix(y_test, pred50).ravel()
        pred60 = (prob >= 0.60).astype(int)
        tn6, fp6, fn6, tp6 = confusion_matrix(y_test, pred60).ravel()
        preds[name] = {
            'auc_test': round(float(roc_auc_score(y_test, prob)), 4),
            'brier_test': round(float(brier_score_loss(y_test, prob)), 4),
            'acc_05': round(float((pred == y_test).mean()), 4),
            'balanced_acc_05': round(float(0.5 * (tp5 / (tp5 + fn5) + tn5 / (tn5 + fp5))), 4),
            'precision_03': round(float(precision_score(y_test, pred30)), 4),
            'recall_03': round(float(recall_score(y_test, pred30)), 4),
            'f1_03': round(float(f1_score(y_test, pred30)), 4),
            'n_alert_03': int(pred30.sum()), 'tp_03': int(tp3), 'fp_03': int(fp3),
            'fn_03': int(fn3), 'tn_03': int(tn3),
            'precision_05': round(float(precision_score(y_test, pred)), 4),
            'recall_05': round(float(recall_score(y_test, pred)), 4),
            'f1_05': round(float(f1_score(y_test, pred)), 4),
            'n_alert_05': int(pred.sum()), 'tp_05': int(tp5), 'fp_05': int(fp5),
            'recall_06': round(float(recall_score(y_test, pred60)), 4),
            'f1_06': round(float(f1_score(y_test, pred60)), 4),
            'n_alert_06': int(pred60.sum()), 'tp_06': int(tp6), 'fp_06': int(fp6),
        }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cvs = {}
    # 交叉验证只在训练集内进行：测试集保持"只用一次"，避免模型选择污染留出集
    cvs['lr'] = cross_val_score(LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced'),
                                StandardScaler().fit_transform(X_train), y_train, cv=cv, scoring='roc_auc')
    cvs['rf'] = cross_val_score(RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_leaf=20,
                                                       random_state=SEED, class_weight='balanced', n_jobs=-1),
                                X_train, y_train, cv=cv, scoring='roc_auc')
    cvs['xgb'] = cross_val_score(xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03,
                                                   reg_alpha=2, reg_lambda=2, subsample=0.7,
                                                   colsample_bytree=0.7, min_child_weight=5,
                                                   scale_pos_weight=spw, random_state=SEED,
                                                   eval_metric='auc'), X_train, y_train, cv=cv, scoring='roc_auc')
    for k, v in cvs.items():
        preds[k]['cv_auc_mean'] = round(float(v.mean()), 4)
        preds[k]['cv_auc_std'] = round(float(v.std()), 4)

    return {'metrics': preds, 'n_train': int(len(X_train)), 'n_test': int(len(X_test)),
            'test_churn_rate': pct(y_test.mean()),
            'features': list(X.columns), 'n_features_model': int(X.shape[1]),
            'scale_pos_weight': round(float(spw), 2),
            'cv_scope': '训练集内 5 折分层交叉验证'}


def original_auc_check(df):
    """复算原项目口径：16 个原始特征 + 未处理不平衡的 LR + 硬标签 roc_auc_score。

    用于核实"硬标签 AUC 实际等于 balanced accuracy"这一结论，而不是凭记忆断言。
    """
    df_log = df[['流失', '注册时长', '城市等级', '仓库到家距离', '婚姻状态', '年龄段',
                 '性别', 'APP使用时长', '订单数', '订单金额增长', '距上次下单天数',
                 '偏好品类', '关注主播数', '满意度评分', '投诉', '优惠券使用次数', '折扣金额']]
    dummies = pd.get_dummies(df_log, columns=['婚姻状态', '性别', '偏好品类'], drop_first=True)
    Xo = dummies.drop(columns=['流失'])
    yo = dummies['流失']
    X_train, X_test, y_train, y_test = train_test_split(Xo, yo, test_size=0.2,
                                                        random_state=SEED, stratify=yo)
    sc = StandardScaler()
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(
        sc.fit_transform(X_train), y_train)
    pred = model.predict(sc.transform(X_test))
    prob = model.predict_proba(sc.transform(X_test))[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        'n_features': int(Xo.shape[1]),
        'hard_label_auc': round(float(roc_auc_score(y_test, pred)), 4),
        'prob_auc': round(float(roc_auc_score(y_test, prob)), 4),
        'accuracy': round(float((pred == y_test).mean()), 4),
        'balanced_accuracy': round(float(0.5 * (tp / (tp + fn) + tn / (tn + fp))), 4),
        'recall_05': round(float(recall_score(y_test, pred)), 4),
        'precision_05': round(float(precision_score(y_test, pred)), 4),
    }


def old_user_check(df, prob, tiers):
    """注册时长 ≥ 24 月用户的模型自信度检查（24 月+ 实际零流失，存在完全分离）。"""
    mask = df['注册时长'] >= 24
    d = pd.DataFrame({'p': prob[mask], '流失': df.loc[mask, '流失']})
    return {
        'n': int(mask.sum()),
        'actual_churn_rate': pct(d['流失'].mean()),
        'mean_pred_prob': pct(d['p'].mean()),
        'n_flagged_high': int((d['p'] >= 0.5).sum()),
        'n_flagged_mid': int(((d['p'] >= 0.3) & (d['p'] < 0.5)).sum()),
        'share_high_tier': pct((d['p'] >= 0.5).mean()),
    }


def calibration_check(X, y):
    """概率校准检查：未校准 vs sigmoid 校准后的 Brier、平均预测概率。"""
    from sklearn.calibration import CalibratedClassifierCV
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    base = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, reg_alpha=2,
                             reg_lambda=2, subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                             scale_pos_weight=spw, random_state=SEED, eval_metric='auc')
    base.fit(X_train, y_train)
    p_raw = base.predict_proba(X_test)[:, 1]

    cal = CalibratedClassifierCV(
        xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, reg_alpha=2,
                          reg_lambda=2, subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                          scale_pos_weight=spw, random_state=SEED, eval_metric='auc'),
        method='sigmoid', cv=3)
    cal.fit(X_train, y_train)
    p_cal = cal.predict_proba(X_test)[:, 1]

    def _snap(p):
        pred = (p >= 0.3).astype(int)
        return {'mean_pred': pct(p.mean()), 'brier': round(float(brier_score_loss(y_test, p)), 4),
                'auc': round(float(roc_auc_score(y_test, p)), 4),
                'recall_03': round(float(recall_score(y_test, pred)), 4),
                'precision_03': round(float(precision_score(y_test, pred)), 4),
                'n_alert_03': int(pred.sum())}

    return {'actual_rate': pct(y_test.mean()), 'raw': _snap(p_raw), 'sigmoid': _snap(p_cal)}


def threshold_table(y_test, prob):
    rows = []
    for t in np.round(np.arange(0.10, 0.96, 0.05), 2):
        pred = (prob >= t).astype(int)
        rows.append({'threshold': float(t),
                     'n_alert': int(pred.sum()),
                     'precision': round(float(precision_score(y_test, pred, zero_division=0)), 4),
                     'recall': round(float(recall_score(y_test, pred, zero_division=0)), 4),
                     'f1': round(float(f1_score(y_test, pred, zero_division=0)), 4)})
    best_f1 = max(rows, key=lambda r: r['f1'])
    return {'rows': rows, 'best_f1_threshold': best_f1['threshold'], 'best_f1': best_f1['f1']}


def tier_table(df, prob, y=None):
    d = pd.DataFrame({'p': prob, '流失': df['流失'].values if y is None else y.values})
    d['tier'] = pd.cut(d['p'], [-0.001, 0.3, 0.5, 1.001], labels=['低风险', '中风险', '高风险'], right=False)
    t = d.groupby('tier', observed=True).agg(n=('p', 'count'), churned=('流失', 'sum'),
                                             rate=('流失', 'mean'), mean_p=('p', 'mean'))
    return {str(k): {'n': int(v['n']), 'churned': int(v['churned']),
                     'churn_rate': pct(v['rate']), 'mean_prob': pct(v['mean_p'])}
            for k, v in t.iterrows()}


def risk_score(df):
    s = pd.Series(0, index=df.index)
    s += (df['注册时长'] < 4).astype(int) * 2
    s += (df['投诉'] == 1).astype(int) * 2
    s += (df['年龄段'] >= 6).astype(int) * 2
    s += ((df['年龄段'] >= 5) & (df['年龄段'] < 6)).astype(int) * 1
    s += (df['婚姻状态'] == 'Single').astype(int) * 1
    s += (df['折扣金额'] < df['折扣金额'].median()).astype(int) * 1
    s += (df['偏好品类'] == 'Mobile Phone').astype(int) * 1
    s += (df['偏好品类'] == 'Household').astype(int) * 1

    t = pd.DataFrame({'s': s, '流失': df['流失']}).groupby('s')['流失'].agg(['count', 'sum', 'mean'])
    dist = {int(k): {'n': int(v['count']), 'churned': int(v['sum']), 'churn_rate': pct(v['mean'])}
            for k, v in t.iterrows()}
    lvl = s.apply(lambda x: '高风险' if x >= 6 else ('中风险' if x >= 3 else '低风险'))
    tl = pd.DataFrame({'lvl': lvl, '流失': df['流失']}).groupby('lvl')['流失'].agg(['count', 'sum', 'mean'])
    tiers = {str(k): {'n': int(v['count']), 'churned': int(v['sum']), 'churn_rate': pct(v['mean'])}
             for k, v in tl.iterrows()}
    return {'score_min': int(s.min()), 'score_max': int(s.max()), 'distribution': dist, 'tiers': tiers}


def oof_probs(X, y):
    """交叉验证的袋外概率（无泄漏），用于风险分层验证。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    spw = (y == 0).sum() / (y == 1).sum()
    for tr, te in cv.split(X, y):
        m = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03,
                              reg_alpha=2, reg_lambda=2, subsample=0.7,
                              colsample_bytree=0.7, min_child_weight=5,
                              scale_pos_weight=spw, random_state=SEED, eval_metric='auc')
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def shap_rank(X, y, model):
    import shap
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    df = pd.DataFrame(sv, columns=X.columns)
    imp = df.abs().mean().sort_values(ascending=False)
    direction = {}
    for c in imp.index[:10]:
        direction[c] = round(float(np.corrcoef(X[c].values, df[c].values)[0, 1]), 3)
    return {'ranking': [{'feature': k, 'mean_abs_shap': round(float(v), 4),
                         'corr_value_shap': direction.get(k)} for k, v in imp.head(12).items()]}


def duplicate_check(X, y):
    """检查特征完全重复的样本：重复样本跨训练/测试会放大指标。"""
    keys = X.astype(str).agg('|'.join, axis=1)
    n_unique = int(keys.nunique())
    g = pd.DataFrame({'k': keys, 'y': y.values}).groupby('k')['y'].agg(['count', 'nunique'])
    return {
        'n_rows': int(len(X)),
        'n_unique_feature_rows': n_unique,
        'n_dup_rows': int(len(X) - n_unique),
        'dup_share_pct': pct((len(X) - n_unique) / len(X)),
        'max_group_size': int(g['count'].max()),
        'label_conflict_groups': int((g['nunique'] > 1).sum()),
    }


def complexity_check(df, X, y):
    """复现深层参数的高分并给出解释：对比训练/测试 AUC 与去重后的表现。"""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    spw = (ytr == 0).sum() / (ytr == 1).sum()

    def _fit_eval(model, Xa, ya, Xb, yb):
        model.fit(Xa, ya)
        return (round(float(roc_auc_score(ya, model.predict_proba(Xa)[:, 1])), 4),
                round(float(roc_auc_score(yb, model.predict_proba(Xb)[:, 1])), 4))

    loose = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              scale_pos_weight=spw, random_state=SEED, eval_metric='auc')
    final = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, reg_alpha=2,
                              reg_lambda=2, subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                              scale_pos_weight=spw, random_state=SEED, eval_metric='auc')
    mid = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, reg_alpha=1,
                            reg_lambda=1, scale_pos_weight=spw, random_state=SEED, eval_metric='auc')
    loose_tr, loose_te = _fit_eval(loose, Xtr, ytr, Xte, yte)
    mid_tr, mid_te = _fit_eval(mid, Xtr, ytr, Xte, yte)
    final_tr, final_te = _fit_eval(final, Xtr, ytr, Xte, yte)

    # 去重后同一套划分重新评估
    keys = X.astype(str).agg('|'.join, axis=1)
    keep = ~keys.duplicated()
    Xd, yd = X[keep], y[keep]
    dtr, dte, dytr, dyte = train_test_split(Xd, yd, test_size=0.2, random_state=SEED, stratify=yd)
    dspw = (dytr == 0).sum() / (dytr == 1).sum()

    def _dedup_auc(model):
        model.fit(dtr, dytr)
        return round(float(roc_auc_score(dyte, model.predict_proba(dte)[:, 1])), 4)

    dedup = {
        'n_rows': int(len(Xd)),
        'lr': _dedup_auc(LogisticRegression(max_iter=1000, random_state=SEED, class_weight='balanced')),
        'rf': _dedup_auc(RandomForestClassifier(n_estimators=50, max_depth=5, min_samples_leaf=20,
                                                random_state=SEED, class_weight='balanced', n_jobs=-1)),
        'xgb_final': _dedup_auc(xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03,
                                                  reg_alpha=2, reg_lambda=2, subsample=0.7,
                                                  colsample_bytree=0.7, min_child_weight=5,
                                                  scale_pos_weight=dspw, random_state=SEED,
                                                  eval_metric='auc')),
        'xgb_loose': _dedup_auc(xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                                  scale_pos_weight=dspw, random_state=SEED,
                                                  eval_metric='auc')),
    }
    return {
        'loose_params': {'n_estimators': 200, 'max_depth': 6, 'learning_rate': 0.1, 'reg': None,
                         'train_auc': loose_tr, 'test_auc': loose_te,
                         'gap': round(loose_te - loose_tr, 4)},
        'mid_params': {'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.05,
                       'reg_alpha': 1, 'reg_lambda': 1,
                       'train_auc': mid_tr, 'test_auc': mid_te,
                       'gap': round(mid_te - mid_tr, 4)},
        'final_params': {'n_estimators': 50, 'max_depth': 2, 'learning_rate': 0.03,
                         'reg_alpha': 2, 'reg_lambda': 2, 'min_child_weight': 5,
                         'train_auc': final_tr, 'test_auc': final_te,
                         'gap': round(final_te - final_tr, 4)},
        'dedup_test_auc': dedup,
    }


def ab_design():
    p1 = 0.70
    delta_abs = 0.05
    p2 = p1 + delta_abs
    z_a = norm.ppf(0.975)
    z_b = norm.ppf(0.80)
    pbar = (p1 + p2) / 2
    n_abs = ((z_a * sqrt(2 * pbar * (1 - pbar)) + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / delta_abs ** 2
    delta_rel = p1 * 0.05
    p2r = p1 + delta_rel
    pbar_r = (p1 + p2r) / 2
    n_rel = ((z_a * sqrt(2 * pbar_r * (1 - pbar_r)) + z_b * sqrt(p1 * (1 - p1) + p2r * (1 - p2r))) ** 2) / delta_rel ** 2

    # 模拟示例：1200/组，70% vs 75%
    n_per = 1200
    c_ret, t_ret = 840, 900
    chi2, p, dof, _ = chi2_contingency([[c_ret, n_per - c_ret], [t_ret, n_per - t_ret]])
    h = 2 * (np.arcsin(sqrt(0.75)) - np.arcsin(sqrt(0.70)))
    return {
        'baseline_retention': 70.0,
        'treatment_retention': 75.0,
        'delta_abs_pp': 5.0,
        'delta_rel_pct': round(5.0 / 70.0 * 100, 2),
        'n_per_group_abs_5pp': int(np.ceil(n_abs)),
        'n_per_group_rel_5pct': int(np.ceil(n_rel)),
        'sim_n_per_group': n_per,
        'sim_chi2': round(float(chi2), 4),
        'sim_p': round(float(p), 6),
        'cohens_h': round(abs(float(h)), 4),
        'power_used': 0.80,
        'alpha': 0.05,
        'duration_days': 30,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--print', action='store_true')
    args = ap.parse_args()

    raw, df, miss, miss_churn = load_clean()
    out = {'data': {
        'n_users': int(len(df)),
        'n_features': int(raw.shape[1] - 2),
        'n_churned': int(df['流失'].sum()),
        'churn_rate': pct(df['流失'].mean()),
        'retain_rate': pct(1 - df['流失'].mean()),
        'n_missing_fields': len(miss),
        'missing': miss,
        'missing_churn': miss_churn,
    }}

    out['eda'] = eda(df, raw)
    out['tests'] = stat_tests(df)
    out['risk_score'] = risk_score(df)

    X, y = build_model_frame(df)
    mres = models(X, y)
    out['model'] = mres

    # 阈值表（XGBoost）
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    xgbm = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, reg_alpha=2,
                             reg_lambda=2, subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                             scale_pos_weight=spw, random_state=SEED, eval_metric='auc').fit(X_train, y_train)
    prob_test = xgbm.predict_proba(X_test)[:, 1]
    out['threshold'] = threshold_table(y_test, prob_test)

    # 风险分层：样本内 vs OOF
    out['tier_in_sample'] = tier_table(df, xgbm.predict_proba(X)[:, 1])
    oof = oof_probs(X, y)
    out['tier_oof'] = tier_table(df, oof)
    out['calibration'] = calibration_check(X, y)
    out['duplicates'] = duplicate_check(X, y)
    out['complexity'] = complexity_check(df, X, y)
    out['original_repro'] = original_auc_check(df)
    out['old_user'] = old_user_check(df, oof, out['tier_oof'])

    out['shap'] = shap_rank(X_test, y_test, xgbm)

    # 缺失指示入模对比（敏感性分析，主模型不含该列；口径与 Notebook 一致）
    flag_frame = X.copy()
    raw_flag = pd.read_excel(DATA_PATH)
    for col, eng in [('注册时长', 'Tenure'), ('仓库到家距离', 'WarehouseToHome'),
                     ('APP使用时长', 'HourSpendOnApp'), ('订单金额增长', 'OrderAmountHikeFromlastYear')]:
        flag_frame[col + '_missing'] = raw_flag[eng].isnull().astype(int).values
    tr, te, ytr, yte = train_test_split(flag_frame, y, test_size=0.2, random_state=SEED, stratify=y)
    spw2 = (ytr == 0).sum() / (ytr == 1).sum()
    m2 = xgb.XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, reg_alpha=2,
                           reg_lambda=2, subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                           scale_pos_weight=spw2, random_state=SEED, eval_metric='auc').fit(tr, ytr)
    out['missing_flag_sensitivity'] = {
        'auc_with_flags': round(float(roc_auc_score(yte, m2.predict_proba(te)[:, 1])), 4),
        'auc_without_flags': out['model']['metrics']['xgb']['auc_test'],
        'n_extra_features': 4,
    }

    out['ab'] = ab_design()

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已写入 {OUT_PATH.name}')

    if args.print:
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
