# DoctorSystem — Система предсказания медицинских противопоказаний

## Обзор

Проект разработан в рамках хакатона **DataHackDay** и реализует систему предсказания медицинских противопоказаний для работников, подверженных вредным производственным факторам, в соответствии с Приказом Минздрава РФ от 28.01.2021 № 29н.

Система анализирует данные медицинских осмотров — включая заключения профильных врачей, коды МКБ-10, группы здоровья и назначенные вредные факторы — для предсказания наличия противопоказаний к определённым видам вредных работ. Предсказание выполняется ансамблем моделей машинного обучения (GradientBoosting, RandomForest, LogisticRegression, LightGBM) в сочетании с правиловой оценкой, target encoding и TF-IDF текстовыми признаками.

## Структура проекта

```
DoctorSystem/
├── main.py                          # Точка входа приложения (веб-интерфейс Dash)
├── predictor_service.py             # PredictorService для веб-фронтенда
├── main_debug.ipynb                 # Jupyter-ноутбук для отладки
├── employeeUI/
│   ├── application.py               # Веб-приложение Dash (интерфейс медосмотров)
│   └── application_debug.ipynb      # Ноутбук отладки интерфейса
├── controller/
│   ├── parser/
│   │   ├── contraindication_predictor.py  # Расширенный PredictorService v8
│   │   └── parser.ipynb                   # Ноутбук парсера
│   └── viewParser/
│       └── examPreview.ipynb              # Ноутбук предпросмотра осмотров
├── model/
│   └── ViewModels/
│       ├── Exam.py                  # Модель данных осмотра (dataclass)
│       ├── Person.py                # Модель пациента с поиском по CSV
│       ├── HarmfullFactorClass.py   # Поиск описаний вредных факторов
│       └── Test/                    # Тестовые ноутбуки для моделей
├── imports/
│   └── classificators/             # Справочные данные (CSV-словари)
├── .gitignore                       # Правила игнорирования Git
├── README.md                        # Выбор языка
├── README.en.md                     # Документация на английском
└── README.ru.md                     # Этот файл
```

## Возможности

- **Бинарная классификация**: Предсказание `has_contraindications` (True/False) для каждой записи профосмотра
- **Многометочная классификация**: Определение конкретных противопоказанных вредных факторов
- **Ансамблевый ML-пайплайн**: Комбинация GradientBoosting, RandomForest, LogisticRegression и опционального LightGBM с оптимизированными порогами
- **Инженерия признаков**:
  - Статистика групп здоровья (макс, мин, среднее, стд, количество по группам)
  - One-hot кодирование кодов МКБ-10 и категоризация рисков
  - Кодирование типов специалистов
  - Правиловая оценка на основе ключевых слов (жёсткие/мягкие индикаторы противопоказаний)
  - Target encoding для групп здоровья, факторов и кодов МКБ
  - Признаки истории пациентов (leave-one-out)
  - TF-IDF векторизация медицинских заключений (словесные + символьные n-граммы)
- **Интеграция с Ollama**: Опциональное уточнение неуверенных предсказаний с помощью LLM-модели qwen3:8b
- **Веб-интерфейс**: Интерактивное Dash-приложение для просмотра, согласования и формирования отчётов по медосмотрам

## Установка

### Требования

- Python 3.11+
- Пакеты pip: `numpy`, `pandas`, `scikit-learn`, `scipy`, `dash`, `requests`
- Опционально: `lightgbm` (для улучшения ансамбля), `ollama` (для LLM-уточнения)

### Установка зависимостей

```bash
pip install numpy pandas scikit-learn scipy dash requests
pip install lightgbm  # опционально
```

## Использование

### Обучение модели

```python
from controller.parser.contraindication_predictor import PredictorService

svc = PredictorService()
svc.train_build_dicts('train.csv', 'test.csv')
svc.train_build_features()
svc.train_fit_models()
svc.add_lgbm_model()      # опционально
svc.evaluate()
svc.save('model.pkl')
```

### Генерация предсказаний

```python
# Стандартное предсказание
svc.predict_and_save('test.csv', 'result.csv')

# С уточнением через Ollama (требуется Ollama с qwen3:8b)
svc.predict_and_save_with_ollama('test.csv', 'result.csv')
```

### Запуск веб-приложения

```bash
python main.py
```

Веб-интерфейс Dash предоставляет:
- **Режим массового согласования**: Выбор нескольких сотрудников, согласование/отклонение и массовая генерация PDF-отчётов
- **Режим детального просмотра**: Просмотр данных отдельного сотрудника, заключений врачей и результатов медосмотра
- **Генерация PDF**: Скачивание оформленных заключений по медосмотрам в формате HTML/PDF

### Использование PredictorService (API фронтенда)

```python
from predictor_service import PredictorService

svc = PredictorService.load('model.pkl')

# Предсказание из CSV-строки
results = svc.predict_csv_string(csv_data)

# Предсказание для одного осмотра
result = svc.predict_single(csv_row)

# Каждый результат содержит:
# - exam_row_id, patient_id
# - has_contraindications (bool)
# - probability (float)
# - risk_level ('low', 'medium', 'high')
# - top_contraindication_reason
```

## Формат данных

### Входные данные (train.csv / test.csv)

| Колонка | Описание |
|---------|----------|
| `exam_row_id` | Уникальный идентификатор строки осмотра |
| `medical_exam_id` | Идентификатор медосмотра |
| `patient_id` | Идентификатор пациента |
| `consultation_date` | Дата/время осмотра |
| `assigned_harmful_factors` | Коды вредных факторов (через точку с запятой) |
| `specialist_conclusions` | JSON-массив заключений специалистов |
| `has_contraindications` | Целевая переменная: True при наличии противопоказаний (только train) |
| `contraindicated_factors` | Конкретные противопоказанные факторы (только train) |

### Выходные данные (submission)

```csv
exam_row_id,has_contraindications
1014653918,True
1014644548,False
```

## Публикация в GitHub

Запустите нужный скрипт:

- **Английский**: Двойной клик по `publish_en.cmd`
- **Русский**: Двойной клик по `publish_ru.cmd`

Скрипт выполнит:
1. Инициализацию git-репозитория (если ещё не создан)
2. Добавление всех файлов с учётом `.gitignore`
3. Фиксацию изменений
4. Запрос URL вашего GitHub-репозитория
5. Отправку в ветку `main`

## Лицензия

Проект разработан для хакатона DataHackDay.
