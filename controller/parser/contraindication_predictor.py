
"""
contraindication_predictor.py — PredictorService v8

Использование:
    svc = PredictorService()
    svc.train_build_dicts(train_path, test_path)
    svc.train_build_features()
    svc.train_fit_models()
    svc.add_lgbm_model()          # pip install lightgbm
    svc.evaluate()
    svc.save('model.pkl')

    # Submission (выбери один):
    svc.predict_and_save(test_path, 'result.csv')
    svc.predict_and_save_with_ollama(test_path, 'result.csv')  # если есть Ollama
"""

import csv, json, re, pickle, warnings, os
import concurrent.futures
from pathlib import Path
from collections import defaultdict, Counter
from io import StringIO
from typing import Optional

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, average_precision_score,
)
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')


# Хелперы

def parse_conclusions(raw):
    if not raw or not str(raw).strip():
        return []
    raw = str(raw).strip()
    for strategy in [
        lambda: json.loads(raw),
        lambda: json.loads(raw[1:-1]) if len(raw) > 1 and raw[0] == raw[-1] == '"' else None,
        lambda: json.loads(raw.replace('""', '"')),
    ]:
        try:
            r = strategy()
            if isinstance(r, list):
                return r
        except Exception:
            pass
    try:
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            r = json.loads(m.group())
            if isinstance(r, list):
                return r
    except Exception:
        pass
    return []


def hg_to_num(hg):
    s = str(hg or '').strip().lower()
    if not s: return 0.0
    if '3б' in s or '3b' in s: return 3.5
    if '3а' in s or '3a' in s: return 3.0
    if '5' in s: return 5.0
    if '4' in s: return 4.0
    if '3' in s: return 3.2
    if '2' in s: return 2.0
    if '1' in s: return 1.0
    return 0.0


HIGH_RISK_CHAPTERS = set({'F','G','I','J','K','M','N','H3','H4','H5','H6'})

def mkb_risk(code):
    if not code or code in ('Z00.0','Z00',''): return 0
    c = str(code).strip().upper()
    if c[0] in HIGH_RISK_CHAPTERS: return 2
    if c[0] != 'Z': return 1
    return 0


CONTRA_KW_HARD = [
    'противопоказан', 'не годен', 'негоден',
    'ограниченно годен', 'временно не годен',
    'противопоказания выявлены', 'имеются противопоказания',
]
CONTRA_KW_SOFT = [
    'диспансерное наблюдение', 'нуждается в лечении',
    'нуждается в обследовании', 'нуждается в переводе',
    'снижение', 'нарушение функци', 'патолог',
    'хроническое заболеван', 'склероз', 'атроф', 'дистроф',
]
FIT_KW = [
    'противопоказаний не выявлено', 'противопоказания не выявлены',
    'практически здоров', 'здоров', 'без отклонен',
    'без патологий', 'норма', 'в пределах нормы',
]

def conclusion_kw_score(text):
    t = str(text).lower()
    hard = sum(1 for kw in CONTRA_KW_HARD if kw in t)
    soft = sum(1 for kw in CONTRA_KW_SOFT if kw in t)
    fit  = sum(1 for kw in FIT_KW if kw in t)
    return hard * 3 + soft * 1 - fit * 2


OLLAMA_PROMPT = """Ты врач-профпатолог. Определи: есть ли у пациента ПРОТИВОПОКАЗАНИЯ к работе с вредными факторами?

Вредные производственные факторы (коды): {factors}

Заключения специалистов:
{specialist_text}

Ответь СТРОГО одним словом: "True" (есть противопоказания) или "False" (нет противопоказаний). Без пояснений."""


def _format_for_ollama(row):
    concs = parse_conclusions(row.get('specialist_conclusions','') or '')
    lines = []
    for c in concs:
        spec  = c.get('specialist','') or ''
        hg    = c.get('health_group','') or ''
        mkb   = c.get('mkb_code','') or ''
        mkd   = c.get('mkb_description','') or ''
        concl = c.get('conclusion','') or ''
        line  = f"- {spec}: группа {hg}"
        if mkb and mkb not in ('Z00.0','Z00',''):
            line += f", МКБ {mkb} ({mkd})"
        if concl:
            line += f" | {concl}"
        lines.append(line)
    return '\n'.join(lines) if lines else '(нет данных)'


def _ask_ollama(args):
    idx, row, host = args
    try:
        prompt = OLLAMA_PROMPT.format(
            factors=row.get('assigned_harmful_factors','') or '',
            specialist_text=_format_for_ollama(row),
        )
        resp = requests.post(
            f"http://{host}/api/generate",
            json={"model":"qwen3:8b","prompt":prompt,"stream":False,
                  "options":{"temperature":0,"num_predict":10}},
            timeout=60,
        )
        resp.raise_for_status()
        answer = resp.json().get('response','').strip().lower()
        return idx, 'true' in answer, True
    except Exception:
        return idx, None, False


# PredictorService

class PredictorService:

    TEST_COLUMNS = ['exam_row_id','patient_id','consultation_date',
                    'assigned_harmful_factors','specialist_conclusions']

    KEY_SPECS = [
        'врач офтальмолог','врач терапевт','врач психиатр-нарколог',
        'врач невролог','врач кардиолог','врач хирург',
        'врач оториноларинголог','врач дерматовенеролог',
        'врач стоматолог','врач акушер-гинеколог','врач эндокринолог',
    ]

    def __init__(self):
        self.TOP_MKB = [] 
        self.MKB_IDX = {}
        self.MKB_CHAPTERS = []; self.CH_IDX = {}
        self.TOP_FACTORS = []; self.FAC_IDX = {}
        self.FAC_CATS = []; self.FAC_CAT_IDX = {}
        self.SPEC_LIST = []; self.SPEC_IDX = {}
        self.key_spec_idx = {s:i for i,s in enumerate(self.KEY_SPECS)}
        self.te_params = {}
        self.trained_models = {}
        self.oof_preds = {}
        self.tfidf_word = None
        self.tfidf_char = None
        self.scaler = None
        self.weights = None
        self.threshold = 0.5
        self.pos_rate = 0.046
        self.rm_threshold = None
        self.TOP_MKB_N = 200
        self.TOP_FAC_N = 80
        self.N_MKB_TE = 50
        self.pat_stats_test = {}
        self._pat_loo = []
        self._X_tr_scaled = None
        self._X_tr_comb = None
        self._y_train = None
        self._train_rows = None
        self._test_rows = None

    # Шаг 1

    def train_build_dicts(self, train_path, test_path=None):
        print("="*60)
        print("ШАГ 1: Загрузка и словари")
        print("="*60)
        self._train_rows = self._load_csv(train_path)
        self._y_train = np.array([
            1 if r.get('has_contraindications','').strip().lower() in ('true','1') else 0
            for r in self._train_rows
        ])
        self.pos_rate = float(self._y_train.mean())


        print(f"  Train: {len(self._train_rows)}, Positive: {self.pos_rate*100:.1f}%")
        self._test_rows = self._load_csv(test_path) if test_path else []
        self._build_dictionaries(self._train_rows, self._test_rows)
        print("  Вычисляем историю пациентов (LOO)...")
        self._compute_patient_history()
        print("  [OK] Шаг 1 завершён")
        return self

    def _compute_patient_history(self):
        pat_total = defaultdict(lambda: {'sum':0.0,'count':0})
        for row, y in zip(self._train_rows, self._y_train):
            pid = row.get('patient_id','')
            if pid:
                pat_total[pid]['sum']   += float(y)
                pat_total[pid]['count'] += 1

        SMOOTH = 5
        gm = self.pos_rate
        self.pat_stats_test = {}
        for pid, s in pat_total.items():
            cnt = s['count']
            rate = (s['sum'] + SMOOTH*gm) / (cnt + SMOOTH)
            self.pat_stats_test[pid] = {'rate':rate,'count':cnt,'ever':int(s['sum']>0)}

        self._pat_loo = []
        for row, y in zip(self._train_rows, self._y_train):
            pid = row.get('patient_id','')
            if pid and pid in pat_total:
                sm  = pat_total[pid]['sum']   - float(y)
                cnt = pat_total[pid]['count'] - 1
                rate = (sm + SMOOTH*gm) / (cnt + SMOOTH) if cnt >= 0 else gm
                self._pat_loo.append({'rate':rate,'count':cnt,'ever':int(sm>0)})
            else:
                self._pat_loo.append({'rate':gm,'count':0,'ever':0})

        n_known = sum(1 for p in self._pat_loo if p['count'] > 0)
        print(f"  Patient history: {n_known}/{len(self._pat_loo)} с историей")

    def _build_dictionaries(self, train_rows, test_rows):
        all_rows = train_rows + (test_rows or [])
        mkb_counter = Counter()
        for row in all_rows:
            for c in parse_conclusions(row.get('specialist_conclusions','') or ''):
                mkb = (c.get('mkb_code','') or '').strip()
                if mkb and mkb not in ('Z00.0','Z00',''):
                    mkb_counter[mkb] += 1
        self.TOP_MKB = [code for code,_ in mkb_counter.most_common(self.TOP_MKB_N)]
        self.MKB_IDX = {c:i for i,c in enumerate(self.TOP_MKB)}
        ch_seen = {}
        for code in mkb_counter:
            if code: ch_seen[code[0].upper()] = True
        self.MKB_CHAPTERS = sorted(ch_seen.keys())
        self.CH_IDX = {ch:i for i,ch in enumerate(self.MKB_CHAPTERS)}

        factor_counter = Counter()
        for row in all_rows:
            for f in (row.get('assigned_harmful_factors','') or '').split(';'):
                f = f.strip()
                if f: factor_counter[f] += 1
        self.TOP_FACTORS = [f for f,_ in factor_counter.most_common(self.TOP_FAC_N)]
        self.FAC_IDX = {f:i for i,f in enumerate(self.TOP_FACTORS)}
        fc_seen = {}
        for f in factor_counter:
            parts = f.strip().split('.')
            if parts and parts[0].isdigit():
                fc_seen[parts[0]] = True
        self.FAC_CATS = sorted(fc_seen.keys())
        self.FAC_CAT_IDX = {c:i for i,c in enumerate(self.FAC_CATS)}

        spec_seen = {}
        for row in all_rows:
            for c in parse_conclusions(row.get('specialist_conclusions','') or ''):
                s = (c.get('specialist','') or '').strip().lower()
                if s: spec_seen[s] = True
        self.SPEC_LIST = sorted(spec_seen.keys())
        self.SPEC_IDX = {s:i for i,s in enumerate(self.SPEC_LIST)}
        print(f"  Словари: MKB={len(self.TOP_MKB)}, Fac={len(self.TOP_FACTORS)}, "
                    f"Spec={len(self.SPEC_LIST)}, Ch={len(self.MKB_CHAPTERS)}")

    # Шаг 2


    def train_build_features(self, train_path=None):
        print("="*60)
        print("ШАГ 2: Построение признаков")
        print("="*60)
        if self._train_rows is None:
            if train_path:
                self._train_rows = self._load_csv(train_path)
                self._y_train = np.array([
                    1 if r.get('has_contraindications','').strip().lower() in ('true','1') else 0
                    for r in self._train_rows
                ])
            else:
                raise RuntimeError("Сначала вызовите train_build_dicts()")

        self._compute_target_encoding(self._train_rows, self._y_train)
        print("  Строим матрицы признаков...")
        X_tr_dense, train_texts = self._build_feature_matrices(
            self._train_rows, self._y_train, is_train=True)

        print("  TF-IDF...")
        self.tfidf_word = TfidfVectorizer(
            max_features=3000, ngram_range=(1,3), min_df=2, max_df=0.95,
            sublinear_tf=True, analyzer='word')
        self.tfidf_char = TfidfVectorizer(
            max_features=2000, ngram_range=(3,5), min_df=2, max_df=0.95,
            sublinear_tf=True, analyzer='char_wb')
        X_tr_tfidf = hstack([
            self.tfidf_word.fit_transform(train_texts),
            self.tfidf_char.fit_transform(train_texts),
        ])

        print("  Scaling...")
        self.scaler = StandardScaler()
        self._X_tr_scaled = self.scaler.fit_transform(X_tr_dense)
        self._X_tr_comb = hstack([csr_matrix(self._X_tr_scaled), X_tr_tfidf])
        print(f"  Dense: {X_tr_dense.shape[1]}, Combined: {self._X_tr_comb.shape[1]}")
        print("  [OK] Шаг 2 завершён")
        return self

    # Шаг 3

    def train_fit_models(self):
        print("="*60)
        print("ШАГ 3: Обучение моделей")
        print("="*60)
        if self._X_tr_scaled is None or self._y_train is None:
            raise RuntimeError("Сначала вызовите train_build_features()")

        y  = self._y_train
        Xs = self._X_tr_scaled
        Xc = self._X_tr_comb
        pos_ratio = (len(y) - int(y.sum())) / max(int(y.sum()), 1)
        sw = np.where(y==1, pos_ratio, 1.0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def _oof_fit(factory, X, y, sample_weight=None):
            n = len(y)
            oof = np.zeros(n)
            for tr_i, val_i in cv.split(X, y):
                m = factory()
                if sample_weight is not None:
                    m.fit(X[tr_i], y[tr_i], sample_weight=sample_weight[tr_i])
                else:
                    m.fit(X[tr_i], y[tr_i])
                oof[val_i] = m.predict_proba(X[val_i])[:,1]
            m_final = factory()
            if sample_weight is not None:
                m_final.fit(X, y, sample_weight=sample_weight)
            else:
                m_final.fit(X, y)
            return m_final, oof

        print("  [1/4] GradientBoosting #1 ...")
        m, oof = _oof_fit(lambda: GradientBoostingClassifier(
            n_estimators=800, max_depth=5, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10, random_state=42), Xs, y, sw)
        self.trained_models['gb'] = m; self.oof_preds['gb'] = oof
        print("  [1/4] GB: OK")

        print("  [2/4] RandomForest ...")
        m, oof = _oof_fit(lambda: RandomForestClassifier(
            n_estimators=800, max_depth=15,
            class_weight='balanced', random_state=42, n_jobs=-1), Xs, y)
        self.trained_models['rf'] = m; self.oof_preds['rf'] = oof
        print("  [2/4] RF: OK")


        print("  [3/4] LogisticRegression ...")
        m, oof = _oof_fit(lambda: LogisticRegression(
            C=0.5, class_weight='balanced', max_iter=3000,
            solver='saga', random_state=42), Xc, y)
        self.trained_models['lr'] = m; self.oof_preds['lr'] = oof
        print("  [3/4] LR: OK")

        print("  [4/4] GradientBoosting #2 ...")
        m, oof = _oof_fit(lambda: GradientBoostingClassifier(
            n_estimators=1000, max_depth=6, learning_rate=0.03,
            subsample=0.8, min_samples_leaf=8, max_features='sqrt',
            random_state=123), Xs, y, sw)
        self.trained_models['gb2'] = m; self.oof_preds['gb2'] = oof
        print("  [4/4] GB2: OK")

        print("  [OK] Шаг 3 завершён.")
        return self

    # LGBM (опционально)

    def add_lgbm_model(self):
        try:
            import lightgbm as lgb
        except ImportError:
            print("  pip install lightgbm  — не установлен, пропускаем")
            return self

        print("="*60)
        print("LGBM: Добавляем LightGBM")
        print("="*60)
        if self._X_tr_scaled is None or self._y_train is None:
            raise RuntimeError("Сначала вызовите train_build_features()")

        y  = self._y_train
        X  = self._X_tr_scaled
        pos_ratio = (len(y) - int(y.sum())) / max(int(y.sum()), 1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(y))

        def factory():
            return lgb.LGBMClassifier(
                n_estimators=1000, learning_rate=0.03, num_leaves=63,
                scale_pos_weight=pos_ratio, min_child_samples=10,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=0.1,
                random_state=42, n_jobs=-1, verbose=-1)

        for fold, (tr_i, val_i) in enumerate(cv.split(X, y)):
            m = factory()
            m.fit(X[tr_i], y[tr_i],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
                  eval_set=[(X[val_i], y[val_i])], eval_metric='binary_logloss')
            oof[val_i] = m.predict_proba(X[val_i])[:,1]
            print(f"  Fold {fold+1}/5 done")

        best_f1 = max(f1_score(y, oof>=t, zero_division=0) for t in np.arange(0.05,0.95,0.01))
        print(f"  LGBM best OOF F1={best_f1:.4f}")

        m_final = factory()
        m_final.fit(X, y, callbacks=[lgb.log_evaluation(-1)])
        self.trained_models['lgbm'] = m_final
        self.oof_preds['lgbm'] = oof
        print("  [OK] LGBM добавлен. Запусти evaluate().")
        return self

    # Шаг 4: Оценка

    def evaluate(self):
        print("="*60)
        print("ШАГ 4: Оценка ансамбля")
        print("="*60)
        y = self._y_train
        if y is None:
            raise RuntimeError("Нет y_train. Вызовите train_build_dicts() сначала.")
        model_names = list(self.oof_preds.keys())
        if not model_names:
            raise RuntimeError("Нет OOF. Вызовите train_fit_models().")

        model_f1s = {}
        for name in model_names:
            oof = self.oof_preds[name]
            best_f1, best_t = 0, 0.5
            for t in np.arange(0.05, 0.95, 0.005):
                s = f1_score(y, oof>=t, zero_division=0)
                if s > best_f1: best_f1, best_t = s, t
            model_f1s[name] = best_f1
            p = precision_score(y, oof>=best_t, zero_division=0)
            r = recall_score(y, oof>=best_t, zero_division=0)
            print(f"    {name}: F1={best_f1:.4f}  P={p:.3f}  R={r:.3f} @ t={best_t:.2f}")


        f1_vals = np.clip(np.array([model_f1s[n] for n in model_names]), 0.01, None)
        self.weights = f1_vals / f1_vals.sum()
        oof_ensemble = sum(w*self.oof_preds[n] for w,n in zip(self.weights, model_names))

        best_f1, best_thresh = 0, 0.5
        for t in np.arange(0.02, 0.95, 0.002):
            s = f1_score(y, oof_ensemble>=t, zero_division=0)
            if s > best_f1: best_f1, best_thresh = s, t
        self.threshold = best_thresh

        print(f"\n  Ансамбль OOF F1={best_f1:.4f}, порог={best_thresh:.3f}")
        print(f"  Веса: { {n:round(float(w),3) for n,w in zip(model_names,self.weights)} }")

        y_pred = (oof_ensemble >= self.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        prec = tp / max(tp+fp, 1)
        rec  = tp / max(tp+fn, 1)
        print(f"\n  Confusion matrix (t={self.threshold:.3f}):")
        print(f"    TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"    Precision={prec:.3f}  Recall={rec:.3f}  F1={best_f1:.4f}")
        print(f"    Predicted positive: {y_pred.sum()} ({y_pred.mean()*100:.1f}%)")
        ap = average_precision_score(y, oof_ensemble)
        print(f"  PR-AUC: {ap:.4f}")

        print(f"\n  F1 при разных порогах:")
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            yp = (oof_ensemble>=t).astype(int)
            f  = f1_score(y, yp, zero_division=0)
            p2 = precision_score(y, yp, zero_division=0)
            r2 = recall_score(y, yp, zero_division=0)
            print(f"    t={t:.1f}: F1={f:.4f}  P={p2:.3f}  R={r2:.3f}  N={yp.sum()}")

        n_pos_target = int(len(y) * self.pos_rate)
        sorted_probs = sorted(oof_ensemble, reverse=True)
        self.rm_threshold = sorted_probs[max(n_pos_target-1, 0)]
        rm_f1 = f1_score(y, oof_ensemble>=self.rm_threshold, zero_division=0)
        print(f"\n  Rate-match порог={self.rm_threshold:.4f}, F1={rm_f1:.4f}")
        print("  [OK] Шаг 4 завершён")
        return self

    # Сабмит

    def predict_and_save(self, test_path, submission_path, use_rate_matching=False):
        if not self.trained_models:
            raise RuntimeError("Модели не обучены!")
        test_rows = self._load_csv(test_path)
        raw = self._predict_rows(test_rows)
        probs = np.array([p for _,p,_,_ in raw])

        if use_rate_matching:
            n_target = max(1, int(len(raw)*self.pos_rate))
            top_idx = set(np.argsort(-probs)[:n_target].tolist())
            preds = [i in top_idx for i in range(len(raw))]
            print(f"  Rate-matching: {n_target} True")
        else:
            preds = [p >= self.threshold for _,p,_,_ in raw]
            print(f"  OOF-порог {self.threshold:.3f}: {sum(preds)} True")

        with open(submission_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['exam_row_id','has_contraindications'])
            for (eid,prob,_,_), pred in zip(raw, preds):
                w.writerow([eid, 'True' if pred else 'False'])
        print(f"  Submission: {submission_path}")

    def predict_and_save_with_ollama(
        self, test_path, submission_path,
        uncertainty_low=0.25, uncertainty_high=0.75, max_workers=4,
    ):
        ollama_host = os.environ.get('OLLAMA_HOST','localhost:11434')
        print("="*60)
        print(f"OLLAMA: уточнение ({ollama_host})")
        print("="*60)
        try:
            requests.get(f"http://{ollama_host}/api/tags", timeout=5)
            print("  Ollama: доступна")
        except Exception:
            print("  Ollama недоступна! Используем predict_and_save()")
            return self.predict_and_save(test_path, submission_path)


        test_rows = self._load_csv(test_path)
        raw = self._predict_rows(test_rows)
        probs = np.array([p for _,p,_,_ in raw])
        eids  = [eid for eid,_,_,_ in raw]

        certain_false = probs < uncertainty_low
        certain_true  = probs > uncertainty_high
        uncertain     = ~certain_false & ~certain_true
        uncertain_idx = np.where(uncertain)[0].tolist()

        print(f"  False={certain_false.sum()}, True={certain_true.sum()}, "
                    f"Неуверенных={uncertain.sum()} → Ollama")

        ollama_res = {}
        n_ok = 0
        args_list = [(idx, test_rows[idx], ollama_host) for idx in uncertain_idx]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_ask_ollama, a): a[0] for a in args_list}
            for i, fut in enumerate(concurrent.futures.as_completed(futures)):
                idx, pred, ok = fut.result()
                ollama_res[idx] = pred
                if ok: n_ok += 1
                if (i+1) % 100 == 0:
                    print(f"    {i+1}/{len(uncertain_idx)} ok={n_ok}")

        print(f"  Ollama: ok={n_ok}/{len(uncertain_idx)}")

        final_preds = np.zeros(len(test_rows), dtype=bool)
        final_preds[certain_true]  = True
        final_preds[certain_false] = False
        for idx in uncertain_idx:
            p = ollama_res.get(idx)
            final_preds[idx] = p if p is not None else (probs[idx] >= self.threshold)

        print(f"  Итого True: {final_preds.sum()}")
        with open(submission_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['exam_row_id','has_contraindications'])
            for eid, pred in zip(eids, final_preds):
                w.writerow([eid, 'True' if pred else 'False'])
        print(f"  Submission: {submission_path}")

    # Внутренние методы

    def _load_csv(self, path):
        if path is None: return []
        path = Path(path)
        if not path.exists(): return []
        with open(path, encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def _extract_features(self, row, pat_info=None):
        concs = parse_conclusions(row.get('specialist_conclusions','') or '')
        n = len(concs)
        hg_nums, mkb_codes_raw, spec_names_lower = [], [], []
        all_text_parts = []
        kw_total = 0
        spec_hg_dict = defaultdict(list)

        for c in concs:
            hg = hg_to_num(c.get('health_group',''))
            hg_nums.append(hg)
            mkb = (c.get('mkb_code','') or '').strip()
            mkb_codes_raw.append(mkb)
            spec = (c.get('specialist','') or '').strip().lower()
            spec_names_lower.append(spec)
            spec_hg_dict[spec].append(hg)
            conclusion = c.get('conclusion','') or ''
            mkb_desc   = c.get('mkb_description','') or ''
            all_text_parts += [conclusion, mkb_desc, c.get('specialist','') or '']
            kw_total += conclusion_kw_score(conclusion + ' ' + mkb_desc)

        spec_text = ' '.join(p for p in all_text_parts if p)
        max_hg  = max(hg_nums) if hg_nums else 0.0
        min_hg  = min(hg_nums) if hg_nums else 0.0
        mean_hg = float(np.mean(hg_nums)) if hg_nums else 0.0
        std_hg  = float(np.std(hg_nums)) if len(hg_nums)>1 else 0.0
        n_1   = sum(1 for h in hg_nums if h==1.0)
        n_2   = sum(1 for h in hg_nums if h==2.0)
        n_3a  = sum(1 for h in hg_nums if 2.9<=h<3.5)
        n_3b  = sum(1 for h in hg_nums if h>=3.5)
        n_4p  = sum(1 for h in hg_nums if h>=4.0)
        frac_3b  = n_3b / max(n,1)
        frac_4p  = n_4p / max(n,1)
        frac_bad = (n_3a+n_3b+n_4p) / max(n,1)


        mkb_nt   = [m for m in mkb_codes_raw if m and m not in ('Z00.0','Z00','')]
        n_diag   = len(mkb_nt)
        n_high   = sum(1 for m in mkb_nt if mkb_risk(m)>=2)
        n_mod    = sum(1 for m in mkb_nt if mkb_risk(m)==1)
        frac_h   = n_high / max(n,1)

        chapter_counts = defaultdict(int)
        for m in mkb_nt:
            ch = m[0].upper()
            if ch in self.CH_IDX: chapter_counts[ch] += 1

        spec_set = set(spec_names_lower)
        key_spec_max_hg  = np.zeros(len(self.KEY_SPECS), dtype=np.float32)
        key_spec_mean_hg = np.zeros(len(self.KEY_SPECS), dtype=np.float32)
        for spec, hg_list in spec_hg_dict.items():
            if spec in self.key_spec_idx:
                idx = self.key_spec_idx[spec]
                key_spec_max_hg[idx]  = max(hg_list)
                key_spec_mean_hg[idx] = float(np.mean(hg_list))

        harmful = row.get('assigned_harmful_factors','') or ''
        factors = [f.strip() for f in harmful.split(';') if f.strip()]
        n_factors = len(factors)
        factor_cats = set()
        for f in factors:
            parts = f.split('.')
            if parts and parts[0].isdigit():
                factor_cats.add(parts[0])

        date_str = row.get('consultation_date','') or ''
        try:
            dt = pd.to_datetime(date_str)
            month, year, dow, season = dt.month, dt.year, dt.dayofweek, (dt.month%12+3)//3
        except Exception:
            month, year, dow, season = 0, 0, 0, 0

        # Rule-based score
        rule_score = 0
        if n_4p  > 0: rule_score += 5
        if n_3b  > 0: rule_score += 3
        if n_3b >= 2: rule_score += 3
        if n_3a+n_3b >= 3: rule_score += 2
        hard_kw = sum(1 for kw in CONTRA_KW_HARD if kw in spec_text.lower())
        rule_score += hard_kw * 4
        if max_hg >= 3.5 and n_factors >= 3: rule_score += 3
        if max_hg >= 3.0 and n_factors >= 5: rule_score += 2
        if max_hg >= 4.0 and n_factors >= 1: rule_score += 3
        if n_high > 0 and n_factors >= 2:    rule_score += 2
        if n_diag >= 3: rule_score += 1
        if 'психиатр' in spec_set and max_hg >= 3.0: rule_score += 2
        if 'нарколог' in spec_set and max_hg >= 3.0: rule_score += 2
        if 'кардиолог' in spec_set and max_hg >= 3.0: rule_score += 1

        # Patient history
        if pat_info is not None:
            pat_rate  = pat_info.get('rate',  self.pos_rate)
            pat_count = pat_info.get('count', 0)
            pat_ever  = pat_info.get('ever',  0)
        else:
            pat_rate, pat_count, pat_ever = self.pos_rate, 0, 0

        num = [
            max_hg, min_hg, mean_hg, std_hg,
            n_1, n_2, n_3a, n_3b, n_4p,
            frac_3b, frac_4p, frac_bad,
            int(n_3b>0), int(n_4p>0),
            int(n_3a>0), int(n_1==n),
            n_diag, n_high, n_mod, frac_h,
            int(n_high>0), int(n_diag>=3),
            n, kw_total, int(kw_total>0), int(kw_total>5),
            int(kw_total>10), int(kw_total>15), len(spec_set),
            n_factors, len(factor_cats),
            int(n_factors>=3), int(n_factors>=5),
            month, year, dow, season,
            max_hg*n_factors, max(0,max_hg-2.0)*n_factors,
            n_3b*n_factors, n_4p*n_factors,
            n_high*n_factors, int(max_hg>=3.5)*n_factors,
            int(max_hg>=4.0)*n_factors, kw_total*n_factors,
            max_hg*n_diag, max(0,max_hg-2.0)*n_diag,
            rule_score, int(rule_score>=10),
            int(rule_score>=7), int(rule_score>=5),
            # Patient history (4 признака)
            pat_rate, float(pat_count),
            float(pat_ever), int(pat_rate>0.3),
        ]

        spec_vec = np.zeros(len(self.SPEC_LIST), dtype=np.float32)
        for s in spec_set:
            if s in self.SPEC_IDX: spec_vec[self.SPEC_IDX[s]] = 1.0


        mkb_vec = np.zeros(len(self.TOP_MKB), dtype=np.float32)
        for m in mkb_nt:
            if m in self.MKB_IDX: mkb_vec[self.MKB_IDX[m]] = 1.0

        ch_vec = np.zeros(len(self.MKB_CHAPTERS), dtype=np.float32)
        for ch, cnt in chapter_counts.items():
            if ch in self.CH_IDX: ch_vec[self.CH_IDX[ch]] = cnt

        fac_vec = np.zeros(len(self.TOP_FACTORS), dtype=np.float32)
        for f in factors:
            if f in self.FAC_IDX: fac_vec[self.FAC_IDX[f]] = 1.0

        fcat_vec = np.zeros(len(self.FAC_CATS), dtype=np.float32)
        for fc in factor_cats:
            if fc in self.FAC_CAT_IDX: fcat_vec[self.FAC_CAT_IDX[fc]] = 1.0

        dense = np.concatenate([
            np.array(num, dtype=np.float32),
            spec_vec, key_spec_max_hg, key_spec_mean_hg,
            mkb_vec, ch_vec, fac_vec, fcat_vec,
        ])
        return dense, spec_text, rule_score

    def _build_feature_matrices(self, rows, y_train=None, is_train=False):
        dense_list, text_list = [], []
        use_loo = is_train and self._pat_loo
        for i, row in enumerate(rows):
            if use_loo and i < len(self._pat_loo):
                pat_info = self._pat_loo[i]
            else:
                pat_info = self.pat_stats_test.get(row.get('patient_id',''), None)
            dense, text, _ = self._extract_features(row, pat_info=pat_info)
            dense_list.append(dense)
            text_list.append(text)
        X_dense = np.array(dense_list, dtype=np.float32)
        te_cols = self._compute_te_columns(rows, y_train=y_train, is_train=is_train)
        return np.column_stack([X_dense, te_cols]), text_list

    def _predict_rows(self, rows):
        if not self.trained_models:
            raise RuntimeError("Модели не загружены!")
        dense_list, text_list, rule_scores = [], [], []
        for row in rows:
            pat_info = self.pat_stats_test.get(row.get('patient_id',''), None)
            dense, text, rs = self._extract_features(row, pat_info=pat_info)
            dense_list.append(dense); text_list.append(text); rule_scores.append(rs)

        X_dense = np.array(dense_list, dtype=np.float32)
        te_cols = self._compute_te_columns(rows)
        X_dense = np.column_stack([X_dense, te_cols])
        X_scaled = self.scaler.transform(X_dense)
        X_tfidf  = hstack([self.tfidf_word.transform(text_list),
                           self.tfidf_char.transform(text_list)])
        X_comb   = hstack([csr_matrix(X_scaled), X_tfidf])

        model_names = list(self.trained_models.keys())
        test_probs  = {}
        for name, model in self.trained_models.items():
            test_probs[name] = model.predict_proba(X_comb if name=='lr' else X_scaled)[:,1]

        ensemble = sum(
            self.weights[model_names.index(name)] * test_probs[name]
            for name in model_names)

        return [(row.get('exam_row_id',str(i)), float(ensemble[i]),
                 ensemble[i]>=self.threshold, rule_scores[i])
                for i, row in enumerate(rows)]

    def _compute_target_encoding(self, train_rows, y_train):
        gm = self.pos_rate
        SMOOTH = 20
        
        # Вспомогательная функция ДО её использования
        def _te(values, y):
            stats = defaultdict(lambda: [0.0, 0])
            for val, yi in zip(values, y):
                stats[val][0] += yi
                stats[val][1] += 1
            return dict(stats)
        
        rows_data = []
        for row in train_rows:
            concs = parse_conclusions(row.get('specialist_conclusions', '') or '')
            hg_nums = [hg_to_num(c.get('health_group', '')) for c in concs]
            max_hg = max(hg_nums) if hg_nums else 0.0
            factors = [f.strip() for f in (row.get('assigned_harmful_factors', '') or '').split(';') if f.strip()]
            mkb_codes = set(
                (c.get('mkb_code', '') or '').strip() for c in concs
                if (c.get('mkb_code', '') or '').strip() not in ('Z00.0', 'Z00', '')
            )
            rows_data.append({
                'max_hg': max_hg,
                'n_factors': len(factors),
                'mkb_key': ','.join(list(mkb_codes)),
                'fac_key': ','.join(list(set(factors))),
            })
        
        hg_bins = [f"hg_{int(d['max_hg'] * 2)}" for d in rows_data]
        nf_bins = [f"nf_{min(d['n_factors'], 10)}" for d in rows_data]
        hgnf_bins = [f"{h}_{nf}" for h, nf in zip(hg_bins, nf_bins)]
        
        self.te_params = {
            'global_mean': gm,
            'smooth': SMOOTH,
            'hg_stats': _te(hg_bins, y_train),
            'nf_stats': _te(nf_bins, y_train),
            'hgnf_stats': _te(hgnf_bins, y_train),
            'mkb_stats': _te([d['mkb_key'] for d in rows_data], y_train),
            'fac_stats': _te([d['fac_key'] for d in rows_data], y_train),
            'per_mkb_stats': {},
        }
        
        n_mkb_te = min(self.N_MKB_TE, len(self.TOP_MKB))
        for j in range(n_mkb_te):
            code = self.TOP_MKB[j]
            vals = [1 if code in d['mkb_key'] else 0 for d in rows_data]
            self.te_params['per_mkb_stats'][code] = _te(vals, y_train)



    def _compute_te_columns(self, rows, y_train=None, is_train=False):
        n = len(rows)
        gm = self.te_params.get('global_mean', 0.046)
        SMOOTH = self.te_params.get('smooth', 20)
        n_mkb_te = min(self.N_MKB_TE, len(self.TOP_MKB))

        te_hg    = np.full(n, gm, dtype=np.float32)
        te_nf    = np.full(n, gm, dtype=np.float32)
        te_hgnf  = np.full(n, gm, dtype=np.float32)
        te_mkb   = np.full(n, gm, dtype=np.float32)
        te_fac   = np.full(n, gm, dtype=np.float32)
        te_per_mkb = np.zeros((n, n_mkb_te), dtype=np.float32)

        def _get(key, stats):
            if key in stats:
                s, c = stats[key]
                if c >= 3:
                    return (s + SMOOTH*gm) / (c + SMOOTH)
            return gm

        for i, row in enumerate(rows):
            concs = parse_conclusions(row.get('specialist_conclusions','') or '')
            hg_nums = [hg_to_num(c.get('health_group','')) for c in concs]
            max_hg  = max(hg_nums) if hg_nums else 0.0
            factors = [f.strip() for f in (row.get('assigned_harmful_factors','') or '').split(';') if f.strip()]
            mkb_codes = set(
                (c.get('mkb_code','') or '').strip() for c in concs
                if (c.get('mkb_code','') or '').strip() not in ('Z00.0','Z00','')
            )
            hg_bin   = f"hg_{int(max_hg*2)}"
            nf_bin   = f"nf_{min(len(factors),10)}"
            hgnf_bin = f"{hg_bin}_{nf_bin}"
            mkb_key  = ','.join(list(mkb_codes))
            fac_key  = ','.join(list(set(factors)))

            te_hg[i]   = _get(hg_bin,   self.te_params.get('hg_stats',{}))
            te_nf[i]   = _get(nf_bin,   self.te_params.get('nf_stats',{}))
            te_hgnf[i] = _get(hgnf_bin, self.te_params.get('hgnf_stats',{}))
            te_mkb[i]  = _get(mkb_key,  self.te_params.get('mkb_stats',{}))
            te_fac[i]  = _get(fac_key,  self.te_params.get('fac_stats',{}))

            for j in range(n_mkb_te):
                code = self.TOP_MKB[j]
                pm   = self.te_params.get('per_mkb_stats',{}).get(code,{})
                te_per_mkb[i,j] = _get('1' if code in mkb_codes else '0', pm)

        return np.column_stack([te_hg, te_nf, te_hgnf, te_mkb, te_fac, te_per_mkb])

    # Фронтенд

    def predict_csv_string(self, csv_string: str) -> list:
        reader = csv.DictReader(StringIO(str(csv_string)))


        rows = list(reader)
        if not rows: return []
        raw = self._predict_rows(rows)
        results = []
        for (eid, prob, pred, rs), row in zip(raw, rows):
            concs   = parse_conclusions(row.get('specialist_conclusions','') or '')
            hg_nums = [hg_to_num(c.get('health_group','')) for c in concs]
            max_hg  = max(hg_nums) if hg_nums else 0.0
            risk    = 'high' if prob>=0.5 else ('medium' if prob>=0.2 else 'low')
            results.append({
                'exam_row_id': eid,
                'patient_id': row.get('patient_id',''),
                'has_contraindications': bool(pred),
                'probability': round(prob, 4),
                'rule_score': rs,
                'risk_level': risk,
                'max_specialist_hg': max_hg,
                'n_specialists': len(concs),
            })
        return results

    def predict_single(self, csv_row_string: str) -> dict:
        line = str(csv_row_string).strip()
        if not line: return None
        first = line.split(',')[0].strip()
        header = ','.join(self.TEST_COLUMNS)
        csv_str = line if first.lower()=='exam_row_id' else header+'\n'+line
        results = self.predict_csv_string(csv_str)
        return results[0] if results else None

    # Сохранение / загрузка

    def save(self, path):
        artifact = {
            'TOP_MKB': self.TOP_MKB, 'MKB_IDX': self.MKB_IDX,
            'MKB_CHAPTERS': self.MKB_CHAPTERS, 'CH_IDX': self.CH_IDX,
            'TOP_FACTORS': self.TOP_FACTORS, 'FAC_IDX': self.FAC_IDX,
            'FAC_CATS': self.FAC_CATS, 'FAC_CAT_IDX': self.FAC_CAT_IDX,
            'SPEC_LIST': self.SPEC_LIST, 'SPEC_IDX': self.SPEC_IDX,
            'trained_models': self.trained_models,
            'oof_preds': self.oof_preds,
            'tfidf_word': self.tfidf_word,
            'tfidf_char': self.tfidf_char,
            'scaler': self.scaler,
            'weights': self.weights,
            'threshold': self.threshold,
            'pos_rate': self.pos_rate,
            'te_params': self.te_params,
            'rm_threshold': self.rm_threshold,
            'pat_stats_test': self.pat_stats_test,
            'TOP_MKB_N': self.TOP_MKB_N,
            'TOP_FAC_N': self.TOP_FAC_N,
            'N_MKB_TE': self.N_MKB_TE,
        }
        with open(path, 'wb') as f:
            pickle.dump(artifact, f)
        print(f"Модель сохранена: {path}")

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            artifact = pickle.load(f)
        svc = cls()
        for key in ['TOP_MKB','MKB_IDX','MKB_CHAPTERS','CH_IDX',
                     'TOP_FACTORS','FAC_IDX','FAC_CATS','FAC_CAT_IDX',
                     'SPEC_LIST','SPEC_IDX']:
            setattr(svc, key, artifact[key])
        svc.trained_models  = artifact['trained_models']
        svc.oof_preds       = artifact.get('oof_preds', {})
        svc.tfidf_word      = artifact['tfidf_word']
        svc.tfidf_char      = artifact['tfidf_char']
        svc.scaler          = artifact['scaler']
        svc.weights         = artifact['weights']
        svc.threshold       = artifact['threshold']
        svc.pos_rate        = artifact['pos_rate']
        svc.te_params       = artifact['te_params']
        svc.rm_threshold    = artifact.get('rm_threshold', None)
        svc.pat_stats_test  = artifact.get('pat_stats_test', {})
        svc.TOP_MKB_N       = artifact.get('TOP_MKB_N', 200)
        svc.TOP_FAC_N       = artifact.get('TOP_FAC_N', 80)
        svc.N_MKB_TE        = artifact.get('N_MKB_TE', 50)
        print(f"Модель загружена: {path}")
        return svc


    def train(self, train_path, test_path=None, save_path=None):
        self.train_build_dicts(train_path, test_path)
        self.train_build_features()
        self.train_fit_models()
        self.evaluate()
        if save_path:
            self.save(save_path)
        if test_path:
            submission = str(Path(save_path).parent / 'result.csv') if save_path else 'result.csv'
            self.predict_and_save(test_path, submission)
        return self