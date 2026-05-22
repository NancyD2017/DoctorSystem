"""
predictor_service.py - Service for medical contraindication predictions.

Provides model training, saving, loading, and prediction functionality
for the occupational health examination dataset.
"""

import csv, json, re, pickle, warnings, sys, subprocess
from pathlib import Path
from collections import defaultdict, Counter
from io import StringIO
from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, confusion_matrix
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')

# Парсинг specialist_conclusions

def parse_conclusions(raw: str) -> list:
    """Parse specialist_conclusions JSON with multiple fallback strategies."""
    if not raw or not raw.strip():
        return []
    raw = raw.strip()
    for strategy in [
        lambda: json.loads(raw),                                  # direct
        lambda: json.loads(raw[1:-1]) if len(raw) > 1 and raw[0] == raw[-1] and raw[0] == '"' else None,  # strip quotes
        lambda: json.loads(raw.replace('""', '"')),              # escaped quotes
    ]:
        try:
            r = strategy()
            if isinstance(r, list):
                return r
        except:
            pass
    try:
        m = re.search(r'\[.*\]', raw, re.DOTALL)
        if m:
            r = json.loads(m.group())
            if isinstance(r, list):
                return r
    except:
        pass
    return []


# Хелперы признаков

def hg_to_num(hg):
    s = (hg or '').strip().lower()
    if not s: return 0.0
    if '3б' in s or '3b' in s: return 3.5
    if '3а' in s or '3a' in s: return 3.0
    if '5'  in s: return 5.0
    if '4'  in s: return 4.0
    if '3'  in s: return 3.2
    if '2'  in s: return 2.0
    if '1'  in s: return 1.0
    return 0.0

HIGH_RISK_CHAPTERS = set({'F','G','I','J','K','M','N','H3','H4','H5','H6'})

def mkb_risk(code):
    if not code or code in ('Z00.0','Z00',''): return 0
    c = code.strip().upper()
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
    'хроническое заболеван', 'деградац', 'ухудшен',
    'склероз', 'атроф', 'дистроф',
]
FIT_KW = [
    'противопоказаний не выявлено', 'противопоказания не выявлены',
    'практически здоров', 'здоров', 'без отклонен', 'без патологий',
    'норма', 'в пределах нормы',
]

def conclusion_kw_score(text):
    t = text.lower()
    hard = sum(1 for kw in CONTRA_KW_HARD if kw in t)
    soft = sum(1 for kw in CONTRA_KW_SOFT if kw in t)
    fit  = sum(1 for kw in FIT_KW if kw in t)
    return hard * 3 + soft * 1 - fit * 2


# PredictorService

class PredictorService:
    """
    Сервис для предсказания противопоказаний.

    Поддерживает два режима работы:
      1. Обучение с последующим сохранением (train + save)
      2. Загрузка готовой модели и предсказание (load + predict)
    """

    # Требуемые колонки в тестовом CSV
    TEST_COLUMNS = ['exam_row_id', 'patient_id', 'consultation_date',
                    'assigned_harmful_factors', 'specialist_conclusions']

    def __init__(self):
        # Словари признаков (заполняются при обучении)
        self.TOP_MKB = []
        self.MKB_IDX = {}
        self.MKB_CHAPTERS = []
        self.CH_IDX = {}
        self.TOP_FACTORS = []
        self.FAC_IDX = {}
        self.FAC_CATS = []
        self.FAC_CAT_IDX = {}
        self.SPEC_LIST = []
        self.SPEC_IDX = {}
        self.KEY_SPECS = [
            'врач офтальмолог', 'врач терапевт', 'врач психиатр-нарколог',
            'врач невролог', 'врач кардиолог', 'врач хирург',
            'врач оториноларинголог', 'врач дерматовенеролог',
            'врач стоматолог', 'врач акушер-гинеколог', 'врач эндокринолог',
        ]
        self.key_spec_idx = {s: i for i, s in enumerate(self.KEY_SPECS)}

        # Target encoding параметры
        self.te_params = {}  # stored during train, used during predict

        # Patient history (для тестовых пациентов)
        self.pat_stats_test = {}

        # Обученные модели и трансформеры
        self.models = {}       # name -> model
        self.tfidf_word = None
        self.tfidf_char = None
        self.scaler = None
        self.weights = None    # ensemble weights
        self.threshold = 0.5   # ensemble threshold
        self.pos_rate = 0.046  # global positive rate
        self.TOP_MKB_N = 200
        self.TOP_FAC_N = 80
        self.N_MKB_TE = 50

    # Обучение

    def train(self, train_path, test_path=None, save_submission_path=None):
        """Обучает модели на train.csv."""
        print("=" * 60)
        print("ОБУЧЕНИЕ PredictorService")
        print("=" * 60)

        # Загрузка train
        train_rows = self._load_csv(train_path)
        y_train = np.array([
            1 if r.get('has_contraindications','').strip().lower() in ('true','1') else 0
            for r in train_rows
        ])
        self.pos_rate = y_train.mean()
        print(f"  Train: {len(train_rows)}, Positive rate: {self.pos_rate*100:.1f}%")

        # Строим словари
        self._build_dictionaries(train_rows, test_rows=self._load_csv(test_path) if test_path else [])

        # Target encoding
        self._compute_target_encoding(train_rows, y_train)

        # Patient history
        self._compute_patient_history(train_rows, y_train)

        # Строим матрицы признаков
        print("  Строим матрицы признаков...")
        X_tr_dense, train_texts = self._build_feature_matrices(train_rows, y_train, is_train=True)

        # TF-IDF
        self.tfidf_word = TfidfVectorizer(
            max_features=3000, ngram_range=(1,3), min_df=2, max_df=0.95,
            sublinear_tf=True, analyzer='word',
        )
        self.tfidf_char = TfidfVectorizer(
            max_features=2000, ngram_range=(3,5), min_df=2, max_df=0.95,
            sublinear_tf=True, analyzer='char_wb',
        )
        X_tr_tfidf_w = self.tfidf_word.fit_transform(train_texts)
        X_tr_tfidf_c = self.tfidf_char.fit_transform(train_texts)
        X_tr_tfidf = hstack([X_tr_tfidf_w, X_tr_tfidf_c])

        # Scale dense
        self.scaler = StandardScaler()
        X_tr_scaled = self.scaler.fit_transform(X_tr_dense)
        X_tr_comb = hstack([csr_matrix(X_tr_scaled), X_tr_tfidf])

        print(f"  Dense: {X_tr_dense.shape[1]}, Combined: {X_tr_comb.shape[1]}")

        # Обучаем модели
        self._train_models(X_tr_scaled, X_tr_comb, y_train)

        # Оценка на OOF
        self._evaluate_oof(X_tr_scaled, X_tr_comb, y_train)

        # Submission если нужно
        if test_path and save_submission_path:
            test_rows = self._load_csv(test_path)
            self.predict_and_save(test_rows, save_submission_path)

    def _load_csv(self, path):
        if path is None:
            return []
        path = Path(path)
        if not path.exists():
            return []
        with open(path, encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def _build_dictionaries(self, train_rows, test_rows):
        """Строит словари MKB, факторов, специалистов."""
        all_rows = train_rows + test_rows

        # MKB
        mkb_counter = Counter()
        for row in all_rows:
            for c in parse_conclusions(row.get('specialist_conclusions','') or ''):
                mkb = (c.get('mkb_code','') or '').strip()
                if mkb and mkb not in ('Z00.0','Z00',''):
                    mkb_counter[mkb] += 1
        self.TOP_MKB = [code for code, _ in mkb_counter.most_common(self.TOP_MKB_N)]
        self.MKB_IDX = {c: i for i, c in enumerate(self.TOP_MKB)}
        _ch_seen = {}
        for code in mkb_counter:
            if code:
                _ch_seen[code[0].upper()] = True
        self.MKB_CHAPTERS = list(_ch_seen.keys())
        self.MKB_CHAPTERS.sort()
        self.CH_IDX = {ch: i for i, ch in enumerate(self.MKB_CHAPTERS)}

        # Factors
        factor_counter = Counter()
        for row in all_rows:
            for f in (row.get('assigned_harmful_factors','') or '').split(';'):
                f = f.strip()
                if f:
                    factor_counter[f] += 1
        self.TOP_FACTORS = [f for f, _ in factor_counter.most_common(self.TOP_FAC_N)]
        self.FAC_IDX = {f: i for i, f in enumerate(self.TOP_FACTORS)}
        _fc_seen = {}
        for f in factor_counter:
            parts = f.strip().split('.')
            if parts and parts[0].isdigit():
                _fc_seen[parts[0]] = True
        self.FAC_CATS = list(_fc_seen.keys())
        self.FAC_CATS.sort()
        self.FAC_CAT_IDX = {c: i for i, c in enumerate(self.FAC_CATS)}

        # Specialists
        _spec_seen = {}
        for row in all_rows:
            for c in parse_conclusions(row.get('specialist_conclusions','') or ''):
                s = (c.get('specialist','') or '').strip().lower()
                if s:
                    _spec_seen[s] = True
        self.SPEC_LIST = list(_spec_seen.keys())
        self.SPEC_LIST.sort()
        self.SPEC_IDX = {s: i for i, s in enumerate(self.SPEC_LIST)}

        print(f"  Словари: MKB={len(self.TOP_MKB)}, Factors={len(self.TOP_FACTORS)}, "
                     f"Specs={len(self.SPEC_LIST)}, Chapters={len(self.MKB_CHAPTERS)}")

    def _compute_target_encoding(self, train_rows, y_train):
        """Вычисляет target encoding параметры для train."""
        global_mean = self.pos_rate
        SMOOTH = 20

        # Собираем per-row значения
        rows_data = []
        for row in train_rows:
            concs = parse_conclusions(row.get('specialist_conclusions','') or '')
            hg_nums = [hg_to_num(c.get('health_group','')) for c in concs]
            max_hg = max(hg_nums) if hg_nums else 0.0
            factors = [f.strip() for f in (row.get('assigned_harmful_factors','') or '').split(';') if f.strip()]
            n_factors = len(factors)
            mkb_codes = set(m for m in (
                (c.get('mkb_code','') or '').strip() for c in concs
            ) if m and m not in ('Z00.0','Z00',''))
            fac_set = set(factors)
            rows_data.append({
                'max_hg': max_hg, 'n_factors': n_factors,
                'mkb_key': ','.join(list(mkb_codes)),
                'fac_key': ','.join(list(fac_set)),
            })

        def _te_encode(values, y, smooth=SMOOTH):
            stats = defaultdict(lambda: [0.0, 0])
            for val, yi in zip(values, y):
                stats[val][0] += yi
                stats[val][1] += 1
            return dict(stats)

        hg_bins = [f"hg_{int(d['max_hg']*2)}" for d in rows_data]
        nf_bins = [f"nf_{min(d['n_factors'], 10)}" for d in rows_data]
        hgnf_bins = [f"{h}_{n}" for h, n in zip(hg_bins, nf_bins)]

        self.te_params = {
            'global_mean': global_mean,
            'smooth': SMOOTH,
            'hg_stats': _te_encode(hg_bins, y_train),
            'nf_stats': _te_encode(nf_bins, y_train),
            'hgnf_stats': _te_encode(hgnf_bins, y_train),
            'mkb_stats': _te_encode([d['mkb_key'] for d in rows_data], y_train),
            'fac_stats': _te_encode([d['fac_key'] for d in rows_data], y_train),
            'per_mkb_stats': {},
        }

        # Per-top-MKB target encoding
        for j in range(min(self.N_MKB_TE, len(self.TOP_MKB))):
            mkb_code = self.TOP_MKB[j]
            vals = [1 if mkb_code in d['mkb_key'] else 0 for d in rows_data]
            self.te_params['per_mkb_stats'][mkb_code] = _te_encode(vals, y_train)

    def _compute_patient_history(self, train_rows, y_train):
        """Вычисляет статистику по пациентам."""
        pat_total = defaultdict(lambda: {'sum': 0, 'count': 0})
        for row, yi in zip(train_rows, y_train):
            d = pat_total[row['patient_id']]
            d['sum'] += yi
            d['count'] += 1

        self.pat_stats_test = {}
        for pid, d in pat_total.items():
            self.pat_stats_test[pid] = {
                'rate': d['sum'] / d['count'],
                'count': d['count'],
                'ever': int(d['sum'] > 0),
                'max_hg': 0.0,
                'mean_hg': 0.0,
            }

    def _get_te_value(self, key, stats_dict, default=None):
        """Получает smoothed target encoding значение."""
        if default is None:
            default = self.te_params.get('global_mean', 0.046)
        SMOOTH = self.te_params.get('smooth', 20)
        if key in stats_dict:
            s, c = stats_dict[key]
            if c >= 3:
                return (s + SMOOTH * default) / (c + SMOOTH)
        return default

    def _build_feature_matrices(self, rows, y_train=None, is_train=False):
        """Строит dense матрицу признаков + список текстов для TF-IDF."""
        dense_list = []
        text_list = []

        for i, row in enumerate(rows):
            loo_y = y_train[i] if (y_train is not None and is_train) else None
            dense, text, _ = self._extract_features(row, loo_y=loo_y)
            dense_list.append(dense)
            text_list.append(text)

        X_dense = np.array(dense_list, dtype=np.float32)

        # Добавляем target encoding признаки
        te_cols = self._compute_te_columns(rows, y_train=y_train, is_train=is_train)
        X_dense = np.column_stack([X_dense, te_cols])

        return X_dense, text_list

    def _compute_te_columns(self, rows, y_train=None, is_train=False):
        """Вычисляет target encoding колонки для набора строк."""
        n = len(rows)
        global_mean = self.te_params.get('global_mean', 0.046)

        # Инициализируем колонки
        te_hg = np.full(n, global_mean, dtype=np.float32)
        te_nf = np.full(n, global_mean, dtype=np.float32)
        te_hgnf = np.full(n, global_mean, dtype=np.float32)
        te_mkb = np.full(n, global_mean, dtype=np.float32)
        te_fac = np.full(n, global_mean, dtype=np.float32)
        te_per_mkb = np.zeros((n, min(self.N_MKB_TE, len(self.TOP_MKB))), dtype=np.float32)

        for i, row in enumerate(rows):
            concs = parse_conclusions(row.get('specialist_conclusions','') or '')
            hg_nums = [hg_to_num(c.get('health_group','')) for c in concs]
            max_hg = max(hg_nums) if hg_nums else 0.0
            factors = [f.strip() for f in (row.get('assigned_harmful_factors','') or '').split(';') if f.strip()]
            n_factors = len(factors)
            mkb_codes = set(m for m in (
                (c.get('mkb_code','') or '').strip() for c in concs
            ) if m and m not in ('Z00.0','Z00',''))

            hg_bin = f"hg_{int(max_hg*2)}"
            nf_bin = f"nf_{min(n_factors, 10)}"
            hgnf_bin = f"{hg_bin}_{nf_bin}"
            mkb_key = ','.join(list(mkb_codes))
            fac_key = ','.join(list(set(factors)))

            te_hg[i] = self._get_te_value(hg_bin, self.te_params.get('hg_stats', {}))
            te_nf[i] = self._get_te_value(nf_bin, self.te_params.get('nf_stats', {}))
            te_hgnf[i] = self._get_te_value(hgnf_bin, self.te_params.get('hgnf_stats', {}))
            te_mkb[i] = self._get_te_value(mkb_key, self.te_params.get('mkb_stats', {}))
            te_fac[i] = self._get_te_value(fac_key, self.te_params.get('fac_stats', {}))

            for j in range(min(self.N_MKB_TE, len(self.TOP_MKB))):
                mkb_code = self.TOP_MKB[j]
                if mkb_code in mkb_codes:
                    pm_stats = self.te_params.get('per_mkb_stats', {}).get(mkb_code, {})
                    val = self._get_te_value('1', pm_stats)
                    te_per_mkb[i, j] = val

        return np.column_stack([te_hg, te_nf, te_hgnf, te_mkb, te_fac, te_per_mkb])

    def _extract_features(self, row, loo_y=None):
        """Извлекает dense-вектор признаков + текст из строки."""
        concs = parse_conclusions(row.get('specialist_conclusions','') or '')
        n = len(concs)

        hg_nums = []
        mkb_codes_raw = []
        spec_names_lower = []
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
            mkb_desc = c.get('mkb_description','') or ''
            all_text_parts.append(conclusion)
            all_text_parts.append(mkb_desc)
            all_text_parts.append(c.get('specialist','') or '')
            kw_total += conclusion_kw_score(conclusion + ' ' + mkb_desc)

        spec_text = ' '.join(p for p in all_text_parts if p)

        max_hg = max(hg_nums) if hg_nums else 0.0
        min_hg = min(hg_nums) if hg_nums else 0.0
        mean_hg = float(np.mean(hg_nums)) if hg_nums else 0.0
        std_hg = float(np.std(hg_nums)) if len(hg_nums) > 1 else 0.0

        n_1 = sum(1 for h in hg_nums if h == 1.0)
        n_2 = sum(1 for h in hg_nums if h == 2.0)
        n_3a = sum(1 for h in hg_nums if 2.9 <= h < 3.5)
        n_3b = sum(1 for h in hg_nums if h >= 3.5)
        n_4plus = sum(1 for h in hg_nums if h >= 4.0)

        frac_3b = n_3b / max(n, 1)
        frac_4plus = n_4plus / max(n, 1)
        frac_bad = (n_3a + n_3b + n_4plus) / max(n, 1)

        mkb_nontrivial = [m for m in mkb_codes_raw if m and m not in ('Z00.0','Z00','')]
        n_diag = len(mkb_nontrivial)
        n_high_risk = sum(1 for m in mkb_nontrivial if mkb_risk(m) >= 2)
        n_moderate = sum(1 for m in mkb_nontrivial if mkb_risk(m) == 1)
        frac_high = n_high_risk / max(n, 1)

        chapter_counts = defaultdict(int)
        for m in mkb_nontrivial:
            ch = m[0].upper()
            if ch in self.CH_IDX:
                chapter_counts[ch] += 1

        spec_set = set(spec_names_lower)

        key_spec_max_hg = np.zeros(len(self.KEY_SPECS), dtype=np.float32)
        key_spec_mean_hg = np.zeros(len(self.KEY_SPECS), dtype=np.float32)
        for spec, hg_list in spec_hg_dict.items():
            if spec in self.key_spec_idx:
                idx = self.key_spec_idx[spec]
                key_spec_max_hg[idx] = max(hg_list)
                key_spec_mean_hg[idx] = float(np.mean(hg_list))

        harmful = row.get('assigned_harmful_factors','') or ''
        factors = [f.strip() for f in harmful.split(';') if f.strip()]
        n_factors = len(factors)

        factor_cats_present = set()
        for f in factors:
            parts = f.split('.')
            if parts and parts[0].isdigit():
                factor_cats_present.add(parts[0])

        date_str = row.get('consultation_date','') or ''
        try:
            dt = pd.to_datetime(date_str)
            month, year, dow, season = dt.month, dt.year, dt.dayofweek, (dt.month % 12 + 3) // 3
        except:
            month, year, dow, season = 0, 0, 0, 0

        # Patient history
        pid = row.get('patient_id','')
        ps = self.pat_stats_test.get(pid, {'rate':0,'count':0,'ever':0,'max_hg':0,'mean_hg':0})
        pat_rate, pat_count, pat_ever = ps['rate'], ps['count'], ps['ever']
        pat_max_hg, pat_mean_hg = ps['max_hg'], ps['mean_hg']

        if loo_y is not None and pid in self.pat_stats_test:
            cnt2 = pat_count - 1
            sm = pat_rate * pat_count - loo_y
            pat_rate = sm / cnt2 if cnt2 > 0 else 0.0
            pat_count = cnt2
            pat_ever = int(sm > 0)

        # Rule-based score
        rule_score = 0
        if n_4plus > 0: rule_score += 5
        if n_3b > 0: rule_score += 3
        if n_3b >= 2: rule_score += 3
        if n_3a + n_3b >= 3: rule_score += 2
        hard_kw = sum(1 for kw in CONTRA_KW_HARD if kw in spec_text.lower())
        rule_score += hard_kw * 4
        if max_hg >= 3.5 and n_factors >= 3: rule_score += 3
        if max_hg >= 3.0 and n_factors >= 5: rule_score += 2
        if max_hg >= 4.0 and n_factors >= 1: rule_score += 3
        if n_high_risk > 0 and n_factors >= 2: rule_score += 2
        if n_diag >= 3: rule_score += 1
        if 'психиатр' in spec_set and max_hg >= 3.0: rule_score += 2
        if 'нарколог' in spec_set and max_hg >= 3.0: rule_score += 2
        if 'кардиолог' in spec_set and max_hg >= 3.0: rule_score += 1

        # Numeric features
        num = [
            max_hg, min_hg, mean_hg, std_hg,
            n_1, n_2, n_3a, n_3b, n_4plus,
            frac_3b, frac_4plus, frac_bad,
            int(n_3b > 0), int(n_4plus > 0),
            int(n_3a > 0), int(n_1 == n),
            n_diag, n_high_risk, n_moderate, frac_high,
            int(n_high_risk > 0), int(n_diag >= 3),
            n, kw_total, int(kw_total > 0), int(kw_total > 5),
            int(kw_total > 10), int(kw_total > 15), len(spec_set),
            n_factors, len(factor_cats_present),
            int(n_factors >= 3), int(n_factors >= 5),
            month, year, dow, season,
            pat_rate, pat_count, pat_ever, pat_max_hg, pat_mean_hg,
            int(pat_count > 0),
            max_hg * n_factors, max(0, max_hg - 2.0) * n_factors,
            n_3b * n_factors, n_4plus * n_factors,
            n_high_risk * n_factors, int(max_hg >= 3.5) * n_factors,
            int(max_hg >= 4.0) * n_factors, kw_total * n_factors,
            max_hg * n_diag, max(0, max_hg - 2.0) * n_diag,
            rule_score, int(rule_score >= 10),
            int(rule_score >= 7), int(rule_score >= 5),
        ]

        # One-hot vectors
        spec_vec = np.zeros(len(self.SPEC_LIST), dtype=np.float32)
        for s in spec_set:
            if s in self.SPEC_IDX:
                spec_vec[self.SPEC_IDX[s]] = 1.0

        mkb_vec = np.zeros(self.TOP_MKB_N, dtype=np.float32)
        for m in mkb_nontrivial:
            if m in self.MKB_IDX:
                mkb_vec[self.MKB_IDX[m]] = 1.0

        ch_vec = np.zeros(len(self.MKB_CHAPTERS), dtype=np.float32)
        for ch, cnt in chapter_counts.items():
            if ch in self.CH_IDX:
                ch_vec[self.CH_IDX[ch]] = cnt

        fac_vec = np.zeros(self.TOP_FAC_N, dtype=np.float32)
        for f in factors:
            if f in self.FAC_IDX:
                fac_vec[self.FAC_IDX[f]] = 1.0

        fcat_vec = np.zeros(len(self.FAC_CATS), dtype=np.float32)
        for fc in factor_cats_present:
            if fc in self.FAC_CAT_IDX:
                fcat_vec[self.FAC_CAT_IDX[fc]] = 1.0

        dense = np.concatenate([
            np.array(num, dtype=np.float32),
            spec_vec, key_spec_max_hg, key_spec_mean_hg,
            mkb_vec, ch_vec, fac_vec, fcat_vec,
        ])

        return dense, spec_text, rule_score

    def _train_models(self, X_tr_scaled, X_tr_comb, y_train):
        """Обучает все модели ансамбля."""
        pos_ratio = (len(y_train) - int(y_train.sum())) / max(int(y_train.sum()), 1)
        sw = np.where(y_train == 1, pos_ratio, 1.0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def _oof_fit(name, factory, X, y, sample_weight=None):
            oof = np.zeros(len(y))
            for tr_i, val_i in cv.split(X, y):
                m = factory()
                if sample_weight is not None:
                    m.fit(X[tr_i], y[tr_i], sample_weight=sample_weight[tr_i])
                else:
                    m.fit(X[tr_i], y[tr_i])
                oof[val_i] = m.predict_proba(X[val_i])[:, 1]
            m_final = factory()
            if sample_weight is not None:
                m_final.fit(X, y, sample_weight=sample_weight)
            else:
                m_final.fit(X, y)
            return m_final, oof

        # GB
        self.models['gb'] = _oof_fit(
            "GB", lambda: GradientBoostingClassifier(
                n_estimators=800, max_depth=5, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=10, random_state=42,
            ), X_tr_scaled, y_train, sw)
        print("  GB: обучена")

        # RF
        self.models['rf'] = _oof_fit(
            "RF", lambda: RandomForestClassifier(
                n_estimators=800, max_depth=15,
                class_weight='balanced', random_state=42, n_jobs=-1,
            ), X_tr_scaled, y_train)
        print("  RF: обучена")

        # LogReg
        self.models['lr'] = _oof_fit(
            "LR", lambda: LogisticRegression(
                C=0.5, class_weight='balanced', max_iter=3000,
                solver='saga', random_state=42,
            ), X_tr_comb, y_train)
        print("  LR: обучена")

        # GB extra
        self.models['gb2'] = _oof_fit(
            "GB2", lambda: GradientBoostingClassifier(
                n_estimators=1000, max_depth=6, learning_rate=0.03,
                subsample=0.8, min_samples_leaf=8, max_features='sqrt',
                random_state=123,
            ), X_tr_scaled, y_train, sw)
        print("  GB2: обучена")

    def _evaluate_oof(self, X_tr_scaled, X_tr_comb, y_train):
        """Оценивает ансамбль на OOF и подбирает веса/порог."""
        print("\n  Оценка ансамбля...")

        model_f1s = {}
        for name, (model, oof) in self.models.items():
            best_f1, best_t = 0, 0.5
            for t in np.arange(0.05, 0.95, 0.005):
                s = f1_score(y_train, oof >= t, zero_division=0)
                if s > best_f1:
                    best_f1, best_t = s, t
            model_f1s[name] = best_f1
            print(f"    {name}: OOF F1 = {best_f1:.4f} @ t = {best_t:.2f}")

        f1_vals = np.array(list(model_f1s.values()))
        self.weights = f1_vals / f1_vals.sum()

        oof_list = [oof for _, (_, oof) in self.models.items()]
        oof_ensemble = sum(w * o for w, o in zip(self.weights, oof_list))

        best_thresh, best_f1 = 0.5, 0.0
        for t in np.arange(0.05, 0.95, 0.002):
            s = f1_score(y_train, oof_ensemble >= t, zero_division=0)
            if s > best_f1:
                best_f1, best_t2 = s, t

        self.threshold = best_t2 if best_f1 > 0 else 0.5
        print(f"    Ансамбль: F1={best_f1:.4f}, порог={self.threshold:.4f}")

    # Предсказание

    def _predict_rows(self, rows):
        """Предсказывает для списка словарей (строк CSV)."""
        if not self.models:
            raise RuntimeError("Модель не загружена! Вызовите train() или load()")

        # Dense features
        dense_list, text_list = [], []
        for row in rows:
            dense, text, rs = self._extract_features(row)
            dense_list.append(dense)
            text_list.append(text)

        X_dense = np.array(dense_list, dtype=np.float32)
        te_cols = self._compute_te_columns(rows)
        X_dense = np.column_stack([X_dense, te_cols])
        X_scaled = self.scaler.transform(X_dense)

        # TF-IDF
        X_tfidf_w = self.tfidf_word.transform(text_list)
        X_tfidf_c = self.tfidf_char.transform(text_list)
        X_tfidf = hstack([X_tfidf_w, X_tfidf_c])
        X_comb = hstack([csr_matrix(X_scaled), X_tfidf])

        # Ensemble predictions
        test_probs = {}
        for name, (model, _) in self.models.items():
            if name == 'lr':
                test_probs[name] = model.predict_proba(X_comb)[:, 1]
            else:
                test_probs[name] = model.predict_proba(X_scaled)[:, 1]

        ensemble = sum(w * test_probs[name] for name, w in zip(test_probs.keys(), self.weights))

        results = []
        for i, row in enumerate(rows):
            eid = row.get('exam_row_id', str(i))
            prob = float(ensemble[i])
            pred = prob >= self.threshold
            _, _, rs = self._extract_features(row)
            results.append((eid, prob, pred, rs))

        return results

    # Публичные методы для фронта

    def predict_csv_string(self, csv_string: str) -> List[Dict[str, Any]]:
        """Принимает CSV-строку и возвращает массив предсказаний."""
        # Парсим CSV строку
        reader = csv.DictReader(StringIO(csv_string))
        rows = list(reader)

        if not rows:
            return []

        # Предсказываем
        raw_results = self._predict_rows(rows)

        # Формируем ответ
        results = []
        for (eid, prob, pred, rs), row in zip(raw_results, rows):
            concs = parse_conclusions(row.get('specialist_conclusions','') or '')
            hg_nums = [hg_to_num(c.get('health_group','')) for c in concs]
            max_hg = max(hg_nums) if hg_nums else 0.0

            # Определяем уровень риска
            if prob >= 0.5:
                risk_level = 'high'
            elif prob >= 0.2:
                risk_level = 'medium'
            else:
                risk_level = 'low'

            # Определяем основную причину
            reason = self._get_top_reason(concs, hg_nums, row)

            results.append({
                'exam_row_id': eid,
                'patient_id': row.get('patient_id', ''),
                'has_contraindications': bool(pred),
                'probability': round(prob, 4),
                'rule_score': rs,
                'risk_level': risk_level,
                'max_specialist_hg': max_hg,
                'n_specialists': len(concs),
                'top_contraindication_reason': reason,
            })

        return results

    def predict_single(self, csv_row_string: str) -> Optional[Dict[str, Any]]:
        """Предсказание для одной строки CSV (без заголовка)."""
        # Добавляем заголовок если его нет
        line = csv_row_string.strip()
        if not line:
            return None

        # Определяем, есть ли заголовок
        first_field = line.split(',')[0].strip()
        if first_field.lower() in ('exam_row_id',):
            # Заголовок уже есть, используем как есть
            csv_with_header = line
        else:
            csv_with_header = ','.join(self.TEST_COLUMNS) + '\n' + line

        results = self.predict_csv_string(csv_with_header)
        return results[0] if results else None

    def predict_exam_objects(self, exam_objects: list) -> List[Dict[str, Any]]:
        """Предсказание для списка объектов Exam (нужны атрибуты exam_row_id, patient_id, consultation_date, assigned_harmful_factors, specialist_conclusions_raw)."""
        rows = []
        for exam in exam_objects:
            rows.append({
                'exam_row_id': exam.exam_row_id,
                'patient_id': exam.patient_id,
                'consultation_date': exam.consultation_date.isoformat(sep=' ', timespec='milliseconds')
                                    if hasattr(exam.consultation_date, 'isoformat')
                                    else str(exam.consultation_date),
                'assigned_harmful_factors': exam.assigned_harmful_factors,
                'specialist_conclusions': exam.specialist_conclusions_raw,
            })
        return self.predict_csv_string(','.join(self.TEST_COLUMNS) + '\n' +
                                        '\n'.join(
                                            ','.join(str(v) if not isinstance(v, str) or ',' not in v
                                                     else f'"{v}"'
                                                     for v in [r['exam_row_id'], r['patient_id'],
                                                               r['consultation_date'],
                                                               r['assigned_harmful_factors'],
                                                               r['specialist_conclusions']])
                                            for r in rows
                                        ) if rows else '')

    def predict_and_save(self, rows, submission_path):
        """Предсказывает и сохраняет result.csv."""
        raw_results = self._predict_rows(rows)
        with open(submission_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['exam_row_id', 'has_contraindications'])
            for eid, prob, pred, rs in raw_results:
                writer.writerow([eid, 'True' if pred else 'False'])
        print(f"  Submission: {submission_path}")

    @staticmethod
    def _get_top_reason(concs, hg_nums, row):
        """Определяет основную причину противопоказания."""
        reasons = []

        n_3b = sum(1 for h in hg_nums if h >= 3.5)
        n_4plus = sum(1 for h in hg_nums if h >= 4.0)

        if n_4plus > 0:
            reasons.append("Группа здоровья 4+ у специалиста")
        if n_3b > 0:
            reasons.append(f"Группа здоровья 3б у {n_3b} специалистов")

        # Проверяем текст заключений
        for c in concs:
            text = (c.get('conclusion','') or '').lower()
            if 'противопоказан' in text:
                reasons.append(f"{c.get('specialist','')}: противопоказан")
            elif 'не годен' in text:
                reasons.append(f"{c.get('specialist','')}: не годен")
            elif 'ограниченно годен' in text:
                reasons.append(f"{c.get('specialist','')}: ограниченно годен")

        # Проверяем вредные факторы
        factors = [f.strip() for f in (row.get('assigned_harmful_factors','') or '').split(';') if f.strip()]
        if n_3b > 0 and len(factors) >= 3:
            reasons.append(f"Неблагоприятная HG + {len(factors)} вредных факторов")

        return '; '.join(reasons) if reasons else None

    # Сохранение / загрузка

    def save(self, path):
        """Сохраняет весь пайплайн в .pkl файл."""
        artifact = {
            'models': self.models,
            'tfidf_word': self.tfidf_word,
            'tfidf_char': self.tfidf_char,
            'scaler': self.scaler,
            'weights': self.weights,
            'threshold': self.threshold,
            'pos_rate': self.pos_rate,
            'pat_stats_test': self.pat_stats_test,
            'te_params': self.te_params,
            'TOP_MKB': self.TOP_MKB,
            'MKB_IDX': self.MKB_IDX,
            'MKB_CHAPTERS': self.MKB_CHAPTERS,
            'CH_IDX': self.CH_IDX,
            'TOP_FACTORS': self.TOP_FACTORS,
            'FAC_IDX': self.FAC_IDX,
            'FAC_CATS': self.FAC_CATS,
            'FAC_CAT_IDX': self.FAC_CAT_IDX,
            'SPEC_LIST': self.SPEC_LIST,
            'SPEC_IDX': self.SPEC_IDX,
            'TOP_MKB_N': self.TOP_MKB_N,
            'TOP_FAC_N': self.TOP_FAC_N,
            'N_MKB_TE': self.N_MKB_TE,
        }
        with open(path, 'wb') as f:
            pickle.dump(artifact, f)
        print(f"Модель сохранена: {path}")

    @classmethod
    def load(cls, path):
        """Загружает пайплайн из .pkl файла."""
        with open(path, 'rb') as f:
            artifact = pickle.load(f)

        svc = cls()
        svc.models = artifact['models']
        svc.tfidf_word = artifact['tfidf_word']
        svc.tfidf_char = artifact['tfidf_char']
        svc.scaler = artifact['scaler']
        svc.weights = artifact['weights']
        svc.threshold = artifact['threshold']
        svc.pos_rate = artifact['pos_rate']
        svc.pat_stats_test = artifact['pat_stats_test']
        svc.te_params = artifact['te_params']
        svc.TOP_MKB = artifact['TOP_MKB']
        svc.MKB_IDX = artifact['MKB_IDX']
        svc.MKB_CHAPTERS = artifact['MKB_CHAPTERS']
        svc.CH_IDX = artifact['CH_IDX']
        svc.TOP_FACTORS = artifact['TOP_FACTORS']
        svc.FAC_IDX = artifact['FAC_IDX']
        svc.FAC_CATS = artifact['FAC_CATS']
        svc.FAC_CAT_IDX = artifact['FAC_CAT_IDX']
        svc.SPEC_LIST = artifact['SPEC_LIST']
        svc.SPEC_IDX = artifact['SPEC_IDX']
        svc.TOP_MKB_N = artifact['TOP_MKB_N']
        svc.TOP_FAC_N = artifact['TOP_FAC_N']
        svc.N_MKB_TE = artifact['N_MKB_TE']

        print(f"Модель загружена: {path}")
        return svc

    # Статистика и диагностика

    def get_model_info(self) -> Dict[str, Any]:
        """Возвращает информацию о загруженной модели."""
        return {
            'n_models': len(self.models),
            'model_names': list(self.models.keys()),
            'threshold': self.threshold,
            'pos_rate': self.pos_rate,
            'weights': dict(zip(self.models.keys(), self.weights)) if self.weights is not None else None,
            'n_patients_in_history': len(self.pat_stats_test),
            'feature_dims': {
                'mkb_codes': len(self.TOP_MKB),
                'factors': len(self.TOP_FACTORS),
                'specialists': len(self.SPEC_LIST),
                'mkb_chapters': len(self.MKB_CHAPTERS),
            }
        }
