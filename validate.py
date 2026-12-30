"""一致性校验脚本。

做两件事：
1. 用 build_metrics.py 的同一套逻辑重算关键指标，与 metrics.json 逐项比对；
2. 扫描文档（*.md / *.html）中的旧口径数字与失效表述，命中即失败。

用法：
    python validate.py

退出码：0 = 全部通过；1 = 存在不一致或命中黑名单。
"""

import json
import sys
from pathlib import Path

import build_metrics as B

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / 'metrics.json'

# 旧口径 / 失效表述黑名单（0.997 与 0.733 不在此列：前者已复现并作为数据质量诊断，
# 后者在文档中用于说明"实为 balanced accuracy"，两者都必须写明上下文）
BLACKLIST = [
    '53.75', '12.74', '47.4%', '0-10 分', '0–10',
    '190 个预警', '召回 85%', '85%+', '召回率 93%',
    '全量推广', '样本量少', 'Computer', '你的用户名',
    '0.895±0.009', '0.883 ± 0.005', '0.861±0.009',
    '等于 accuracy', '9 个 P', '0.733 提升至',
    '47.4（0-2月）', '三轮正则化',
]

# 文档必须出现的核心数字（防止文档悄悄漂移）
REQUIRED_TOKENS = {
    'README.md': ['0.893', '92.6%', '681', '30.68%', '0.890 ± 0.015', '0-9 分'],
    '项目报告.md': ['0.893', '92.6%', '681', '30.68%', '41.86%', '0.997'],
    '简历/作品集与求职指南.html': ['0.893', '92.6%', '0.890±0.015', '30.68%'],
    '简历/面试自述稿.html': ['0.893', '92.6%', '0.890±0.015', '30.68%'],
}

SKIP_BLOCK_START = '<!-- legacy-numbers-start -->'
SKIP_BLOCK_END = '<!-- legacy-numbers-end -->'


def check_metrics():
    metrics = json.loads(METRICS_PATH.read_text(encoding='utf-8'))
    raw, df, miss, miss_churn = B.load_clean()
    eda = B.eda(df, raw)
    tests = B.stat_tests(df)
    score = B.risk_score(df)
    X, y = B.build_model_frame(df)
    model = B.models(X, y)

    rows = []

    def add(label, actual, expected, tol=1e-9):
        ok = (abs(float(actual) - float(expected)) <= tol) if isinstance(expected, (int, float)) \
            else actual == expected
        rows.append((label, actual, expected, ok))

    add('用户数', len(df), metrics['data']['n_users'])
    add('流失率', B.pct(df['流失'].mean()), metrics['data']['churn_rate'])
    add('缺失字段数', len(miss), metrics['data']['n_missing_fields'])
    add('注册时长缺失组流失率',
        miss_churn['注册时长']['churn_rate_missing'],
        metrics['data']['missing_churn']['注册时长']['churn_rate_missing'])
    add('1-3 月流失率', eda['tenure_1_3m']['churn_rate'], metrics['eda']['tenure_1_3m']['churn_rate'])
    add('24 月+ 流失率', eda['tenure_ge24m']['churn_rate'], metrics['eda']['tenure_ge24m']['churn_rate'])
    add('单身流失率', eda['group_rates']['婚姻状态']['Single']['churn_rate'],
        metrics['eda']['group_rates']['婚姻状态']['Single']['churn_rate'])
    add('满意度 5 分流失率', eda['group_rates']['满意度评分']['5']['churn_rate'],
        metrics['eda']['group_rates']['满意度评分']['5']['churn_rate'])
    add('检验项数', tests['n_tests'], metrics['tests']['n_tests'])
    add('FDR 显著项数', tests['n_significant_fdr'], metrics['tests']['n_significant_fdr'])
    add('不显著变量', tests['not_significant'], metrics['tests']['not_significant'])
    add('规则评分上限', score['score_max'], metrics['risk_score']['score_max'])
    add('高风险层人数', score['tiers']['高风险']['n'], metrics['risk_score']['tiers']['高风险']['n'])

    for key in ['lr', 'rf', 'xgb']:
        cur, ref = model['metrics'][key], metrics['model']['metrics'][key]
        for field in ['auc_test', 'cv_auc_mean', 'recall_03', 'precision_03', 'n_alert_03',
                      'tp_03', 'fp_03', 'recall_05', 'f1_06']:
            add(f'{key}.{field}', cur[field], ref[field])

    add('训练集样本数', model['n_train'], metrics['model']['n_train'])
    add('测试集样本数', model['n_test'], metrics['model']['n_test'])
    return rows


def scan_docs():
    hits = []
    files = sorted(ROOT.glob('*.md')) + sorted(ROOT.glob('*.html')) + \
        sorted((ROOT / '简历').glob('*.html'))
    for path in files:
        text = path.read_text(encoding='utf-8')
        # 跳过"已废弃口径"对照表区块
        lines, skip = [], False
        for line in text.split('\n'):
            if SKIP_BLOCK_START in line:
                skip = True
                continue
            if SKIP_BLOCK_END in line:
                skip = False
                continue
            if not skip:
                lines.append(line)
        body = '\n'.join(lines)
        for token in BLACKLIST:
            if token in body:
                hits.append((path.relative_to(ROOT).as_posix(), token))
    return hits


def check_required_tokens():
    problems = []
    for rel, tokens in REQUIRED_TOKENS.items():
        path = ROOT / rel
        if not path.exists():
            problems.append((rel, '文件缺失'))
            continue
        text = path.read_text(encoding='utf-8')
        for token in tokens:
            if token not in text:
                problems.append((rel, token))
    return problems


def main():
    print('=' * 62)
    print('1) 重算指标并与 metrics.json 比对')
    print('=' * 62)
    rows = check_metrics()
    failed = [r for r in rows if not r[3]]
    for label, actual, expected, ok in rows:
        flag = 'OK ' if ok else 'FAIL'
        print(f'  [{flag}] {label}: 重算={actual}  metrics.json={expected}')
    print(f'  → {len(rows) - len(failed)}/{len(rows)} 项一致')

    print()
    print('=' * 62)
    print('2) 扫描文档中的旧口径与失效表述')
    print('=' * 62)
    hits = scan_docs()
    if hits:
        for rel, token in hits:
            print(f'  [HIT ] {rel}: {token}')
    else:
        print('  → 未命中黑名单')

    print()
    print('=' * 62)
    print('3) 检查文档核心数字是否出现')
    print('=' * 62)
    missing = check_required_tokens()
    if missing:
        for rel, token in missing:
            print(f'  [MISS] {rel}: {token}')
    else:
        print('  → 核心数字齐全')

    print()
    ok = not failed and not hits and not missing
    print('结论:', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
