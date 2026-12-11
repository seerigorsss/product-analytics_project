# KKBox: продуктовая аналитика подписочного стриминга — PA-S1, PA-S2, PA-S3

Командный проект по дисциплине «Продуктовая аналитика» (МГТУ им. Н.Э. Баумана, осень 2026), трек А, команда **Bauman Analytics**.

**Задача первой сдачи (PA-S1):** зафиксировать продукт, данные и измерительную систему. В ноутбуке `pa_s1_kkbox.ipynb` проверяется качество данных, задаются определения (активный пользователь, конверсия, удержание, когорта, отток), строится пирамида метрик (North Star, две диагностические и одна риск-метрика), описывается план трекинга, проходится этический чек-лист и выполняются первые расчёты: DAU/WAU/MAU, когортный retention, LTV и LTV/CAC.

**Задача второй сдачи (PA-S2):** A/B-тестирование. Ноутбук `pa_s2_ab.ipynb` — сценарий В (симуляция): напоминание о продлении за 3 дня до окончания периода при ручной оплате. Группы назначаются хешем `uid` на реальной истории KKBox, эффект +2 п.п. к доле продлений задаётся искусственно. Внутри: диагностика дизайна, гипотеза, размер выборки и мощность, OEC и связь с North Star, guardrails (отмены, переход на автопродление), z-тест и бутстрап, A/A и Монте-Карло, SRM, анализ чувствительности, альтернативные объяснения и решение. Как запустить — раздел [PA-S2](#pa-s2--ab-тестирование).

**Задача третьей сдачи (PA-S3), трек А:** модели оттока и прогноз. Пайплайн `pipeline/` (extract → validate → transform → model → forecast → report, с кэшем этапов) и ноутбук `pa_s3_churn_forecast.ipynb`. Отток: на 1-е число месяца по данным до среза предсказываем, кто из пользователей с окончанием подписки в этом месяце не продлит её 30 дней (официальная метка KKBox). Модели — два baseline (самый частый класс и правило «ручная оплата / отмена»), логистическая регрессия, случайный лес и XGBoost. Обучение на метках февраля 2017 г., оценка на отложенном марте: ROC-AUC с интервалами DeLong, precision/recall при пороге, калибровка, важность признаков. Порог выбирается по цене ошибки. Прогноз DAU и North Star (EPS) — Prophet против наивных baseline на отложенном квартале. Решение о retention-кампании и её A/B-проверке. Весь расчёт пересобирается в Docker одной командой. Как запустить — раздел [PA-S3](#pa-s3--модели-оттока-и-прогноз).

**Данные:** [WSDM — KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data) — профили, транзакции подписки и дневные логи прослушиваний музыкального сервиса KKBox за 2015-01 — 2017-03.

---

## Что в репозитории

```
kkbox-product-analytics/
├── pa_s1_kkbox.ipynb        ноутбук PA-S1 (выполняется от начала до конца)
├── pa_s2_ab.ipynb           ноутбук PA-S2: A/B-тест (работает на рабочем слое PA-S1)
├── pa_s3_churn_forecast.ipynb  ноутбук PA-S3: модели оттока и прогноз (показывает результаты пайплайна)
├── pipeline/                пайплайн PA-S3: config, cache, extract, validate, transform, model, forecast, report, plots
├── Dockerfile               образ с окружением проекта
├── docker-compose.yml       запуск пайплайна и ноутбука PA-S3 одной командой
├── README.md
├── requirements.txt         зафиксированные версии библиотек
├── .env.example             шаблон параметров запуска (копируется в .env)
├── scripts/
│   ├── download_data.py     загрузка и распаковка данных Kaggle в data/raw/
│   └── make_fake_data.py    демо-данные со схемой KKBox для быстрой проверки окружения
├── data/                    НЕ в git: raw/ (CSV), processed/ (Parquet + work.duckdb + s3/ — кэш этапов PA-S3), tmp/, fake/
└── reports/                 summary_*.json (PA-S1), summary_s2_*.json (PA-S2), summary_s3_*.json + pa_s3_report_*.md + s3_*/ (PA-S3) — только агрегаты
```

## Быстрый старт

```bash
git clone https://github.com/<team>/kkbox-product-analytics.git && cd kkbox-product-analytics
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/make_fake_data.py && cp .env.example .env           # 1) в .env раскомментировать KKBOX_DATA=fake
jupyter lab                                                       #    Run All — проверка за пару минут
python scripts/download_data.py                                   # 2) настоящие данные; в .env закомментировать KKBOX_DATA
```

---

## Пошаговая настройка

### Шаг 0. Что нужно заранее

| | Минимум | Рекомендуется |
|---|---|---|
| Python | 3.13 | 3.13 (под эту версию зафиксированы пины) |
| Свободное место | 50 ГБ | 60+ ГБ на SSD |
| Оперативная память | 8 ГБ | 16 ГБ |
| Прочее | Git, аккаунт Kaggle | 7-Zip: Windows — [7-zip.org](https://www.7-zip.org), macOS — `brew install sevenzip`, Ubuntu — `sudo apt install p7zip-full` |

Откуда берётся место на диске: архивы соревнования весят несколько гигабайт, распакованные CSV — больше 30 ГБ (почти всё приходится на `user_logs.csv`), рабочий слой Parquet — несколько гигабайт, временные файлы DuckDB на тяжёлых шагах — ещё до 10 ГБ. После сборки Parquet CSV можно удалить (шаг 7).

### Шаг 1. Клонировать репозиторий

```bash
git clone https://github.com/<team>/kkbox-product-analytics.git
cd kkbox-product-analytics
```

Все команды ниже выполняются **из корня репозитория**.

### Шаг 2. Создать виртуальное окружение

macOS / Linux:
```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows (командная строка `cmd` или PowerShell):
```bat
py install 3.13                 :: если 3.13 ещё не установлен (Python Install Manager); иначе — установщик с python.org
py -3.13 -m venv .venv
.venv\Scripts\activate.bat      :: в PowerShell: .venv\Scripts\Activate.ps1
python --version                :: должно быть 3.13.x
```

Если PowerShell блокирует активацию, один раз выполните `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` и повторите.

### Шаг 3. Установить зависимости и зарегистрировать ядро

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name kkbox --display-name "Python (kkbox)"
pip freeze > requirements.lock      # полный снимок окружения — закоммитьте его
```

В Jupyter или VS Code выберите ядро **Python (kkbox)**: так ноутбук гарантированно запускается в этом окружении.

### Шаг 4. Проверить окружение на демо-данных (2–3 минуты)

Демо-данные повторяют схему KKBox и содержат те же типы дефектов, но **это не данные KKBox**. Они нужны, чтобы убедиться, что всё установлено и ноутбук проходит от начала до конца, ещё до скачивания 30 ГБ.

```bash
python scripts/make_fake_data.py
```

Скрипт пишет в `data/fake/raw/` проекта, из какой бы папки его ни запустили.

**Как указать ноутбуку режим — через файл `.env`.** Это самый надёжный способ: он одинаково работает в VS Code, Jupyter Lab, `cmd` и PowerShell. Переменные окружения из терминала ядро VS Code не видит, а файл видит всегда.

1. Скопируйте `.env.example` в `.env` (в корне проекта, рядом с `requirements.txt`):
   ```bat
   copy .env.example .env
   ```
   macOS / Linux: `cp .env.example .env`.
2. Откройте `.env` и раскомментируйте строку `KKBOX_DATA=fake` (уберите `#` в начале).
3. В ноутбуке перезапустите ядро (*Restart*) и выполните *Run All*. Первая ячейка напечатает `Данные: fake …` и `Параметры из .env: {'KKBOX_DATA': 'fake'}`.

`.env` не коммитится (он в `.gitignore`), у каждого участника он свой. Переменная окружения, если задана, важнее строки в `.env`.

<details><summary>Альтернатива: переменные окружения в терминале</summary>

```bash
KKBOX_DATA=fake jupyter lab                      # macOS / Linux
```
```bat
set KKBOX_DATA=fake
jupyter lab                                      :: Windows, командная строка cmd
```
```powershell
$env:KKBOX_DATA = "fake"; jupyter lab            # Windows PowerShell
```

В `cmd` — `set ИМЯ=значение`, в PowerShell — `$env:ИМЯ = "значение"`. Переменная действует только в этом окне. VS Code её увидит, только если его запустить из этого окна командой `code .`, предварительно закрыв все окна VS Code.
</details>

Откройте `pa_s1_kkbox.ipynb` → *Run → Run All Cells*. В начале ноутбука появится плашка «Демо-данные». Если какая-то ячейка падает, исправьте до перехода к настоящим данным: на 30 ГБ ошибка будет стоить дороже.

### Шаг 5. Доступ к Kaggle

1. Войдите на kaggle.com → профиль → **Settings** → раздел **API** → создайте токен. Сохраните его так, как подскажет Kaggle: файл `kaggle.json` в `~/.kaggle/` (Windows: `C:\Users\<имя>\.kaggle\`) или переменные окружения. Токен — секрет, в репозиторий его не кладём (`kaggle.json` уже в `.gitignore`).
2. Откройте [правила соревнования](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/rules) и примите их. Без этого API вернёт ошибку 403. Каждый участник команды принимает правила сам.

### Шаг 6. Скачать данные

```bash
python scripts/download_data.py
```

Скрипт скачивает архив соревнования, распаковывает `.zip` и `.7z`, складывает нужные CSV в `data/raw/` и удаляет архивы (флаг `--keep-archives` оставит их). Если удобнее скачать архив в браузере (*Data → Download All*), положите его в `data/raw/` и выполните `python scripts/download_data.py --extract-only`.

В конце скрипт печатает список из 7 файлов: `members_v3.csv`, `transactions.csv`, `transactions_v2.csv`, `user_logs.csv`, `user_logs_v2.csv`, `train.csv`, `train_v2.csv`.

### Шаг 7. Первый запуск на полных данных

Проверьте, что в `data/raw/` лежат все 7 CSV из шага 6. Затем в `.env` закомментируйте строку `KKBOX_DATA=fake` (поставьте `#` в начале) и задайте лимит памяти около 60–70 % RAM:

```
# KKBOX_DATA=fake
KKBOX_MEMORY_LIMIT=10GB       # для 16 ГБ RAM; для 8 ГБ — 5GB
```

Перезапустите ядро (*Restart*). Первая ячейка должна напечатать `Данные: kkbox · выборка 100%`.

*Run All*. Первый запуск один раз собирает рабочий слой `data/processed/kkbox_p100/`. Самый долгий шаг — проход по `user_logs.csv`; ориентировочно это десятки минут на ноутбуке с SSD. Повторные запуски пропускают готовые шаги и занимают минуты.

Запуск без интерфейса, например на сервере:
```bash
jupyter nbconvert --to notebook --execute --inplace pa_s1_kkbox.ipynb --ExecutePreprocessor.timeout=-1
```

После успешной сборки CSV можно удалить, чтобы освободить около 30 ГБ: `data/raw/*.csv`. Ноутбук работает от Parquet.

### Шаг 8. Отладка на выборке

Для итераций над кодом не нужен полный объём: параметр `KKBOX_SAMPLE_PCT` берёт детерминированную долю пользователей (через `hash(msno)`). Каждая выборка собирается в свою папку `data/processed/kkbox_p<N>/` и не мешает полному прогону. Добавьте в `.env` строку `KKBOX_SAMPLE_PCT=5` и перезапустите ядро.

Доли и средние на выборке — несмещённые оценки, абсолютные числа пересчитываются ×(100/N). **Сдаётся прогон на 100 %**.

### Шаг 9. Перед сдачей

- [ ] Ноутбук выполнен целиком с `KKBOX_DATA=kkbox` и `KKBOX_SAMPLE_PCT=100` (режим напечатан в первой ячейке), сохранён **с выводами**.
- [ ] В титульной ячейке — ссылка на репозиторий и заполненная таблица вклада участников.
- [ ] Выводы, сформированные кодом (`say(...)`), перечитаны; где нужно, добавлена своя интерпретация.
- [ ] Закоммичены `pa_s1_kkbox.ipynb`, `requirements.lock`, `reports/summary_kkbox_p100.json`; раздел «Что получилось» ниже заполнен.
- [ ] Ограничение по CAC (в данных нет маркетинговых расходов) согласовано с преподавателем.

---

## PA-S2 · A/B-тестирование

Ноутбук `pa_s2_ab.ipynb` не пересобирает данные. Он открывает `data/processed/<режим>/work.duckdb` из PA-S1 **только на чтение** и берёт оттуда `tx`, `expiry_events`, `members`, `user_log_stats`, а также дневные логи `user_daily`. Поэтому определения те же, что в PA-S1.

1. PA-S1 должен быть выполнен в том же режиме, что и PA-S2: те же `KKBOX_DATA` и `KKBOX_SAMPLE_PCT` в `.env`. Для сдачи — `kkbox`, 100 %.
2. Закройте ядро ноутбука PA-S1 (*Kernel → Shut Down*): DuckDB не открывает файл, пока его держит другой процесс.
3. Откройте `pa_s2_ab.ipynb` → *Restart* → *Run All*. На полных данных расчёт занимает минуты: самое тяжёлое — подсчёт активности участников по логам за ~4 месяца.
4. Ключевые числа прогона сохраняются в `reports/summary_s2_kkbox_p100.json`. Закоммитьте его вместе с ноутбуком, сохранённым с выводами.

Без интерфейса:
```bash
jupyter nbconvert --to notebook --execute --inplace pa_s2_ab.ipynb --ExecutePreprocessor.timeout=-1
```

Параметры эксперимента (α, мощность, соль хеша, заложенный эффект, пороги guardrails, число повторов Монте-Карло) зафиксированы в первой ячейке ноутбука **до** расчёта эффекта.

Новых зависимостей нет: статистика (z-тест, бутстрап, χ², мощность) написана на `numpy` и стандартной библиотеке.

---

## PA-S3 · Модели оттока и прогноз

Расчёт PA-S3 — пайплайн в пакете `pipeline/`. Ноутбук `pa_s3_churn_forecast.ipynb` его запускает (готовые этапы берутся из кэша) и показывает результаты с интерпретацией по пунктам тикета.

| Этап | Что делает | Результат в `data/processed/<режим>/s3/<этап>/` |
|---|---|---|
| `extract` | CSV → рабочий слой Parquet. Код сборки — из PA-S1 без изменений; готовый слой PA-S1 переиспользуется, CSV не читаются | `members`, `transactions`, `labels`, `user_logs`, `user_daily` (в `data/processed/<режим>/`) |
| `validate` | проверки данных: строки, коллизии `uid`, покрытие окна, метки; критическая ошибка останавливает пайплайн | `validation.json` |
| `transform` | очистка по правилам PA-S1; признаки на дату среза (только данные до неё); ряды DAU и EPS | `features_2017-02.parquet`, `features_2017-03.parquet`, `dau.parquet`, `monthly.parquet` |
| `model` | baseline, LogReg, Random Forest, XGBoost; метрики на отложенной выборке, калибровка, важность, порог по цене ошибки | `metrics.json`, прогнозы, модели `models/*.joblib` |
| `forecast` | Prophet и наивные прогнозы DAU (по дням) и EPS (по месяцам), ошибки на отложенном квартале, прогноз на апрель–июнь 2017 | `forecast.json`, прогнозы |
| `report` | графики, сводка, краткий отчёт, сверка базы EPS и DAU со сводкой PA-S1 | `reports/summary_s3_<режим>_p<доля>.json`, `reports/pa_s3_report_*.md`, `reports/s3_*/*.png` |

**Кэш.** У этапа есть отпечаток — хеш его кода, параметров и отпечатков входных этапов (`_stage.json` в папке этапа). Если отпечаток не изменился и файлы на месте, этап пропускается. Правка параметров модели пересчитает только `model` и `report`, правка признаков — `transform` и всё после него.

### Запуск в Docker (одной командой, без ручной установки)

```bash
docker compose up --build                       # режим из .env; по умолчанию — настоящие данные (data/raw или готовый слой PA-S1)
KKBOX_DATA=fake docker compose up --build       # демо-данные генерируются сами — проверка за пару минут
```

В Windows PowerShell: `$env:KKBOX_DATA = "fake"; docker compose up --build`.

- В контейнер монтируется папка проекта, поэтому готовый слой PA-S1, кэш этапов и результаты остаются на диске. В конце контейнер выполняет `pa_s3_churn_forecast.ipynb` и сохраняет его с выводами.
- Если нет ни слоя, ни CSV, этап `extract` скачает данные с Kaggle — передайте токен: `KAGGLE_API_TOKEN=<токен> docker compose up --build`.
- Сначала запустите Docker Desktop и дождитесь статуса *Engine running*; иначе `docker compose` ответит `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`.
- Контейнер видит не всю память компьютера, а память виртуальной машины WSL2 (по умолчанию около половины RAM). Пайплайн сам снижает лимит DuckDB до 65 % доступной памяти и пишет об этом в журнал, поэтому `KKBOX_MEMORY_LIMIT=10GB` из `.env` контейнер не уронит. Временные файлы DuckDB в контейнере лежат в `/tmp/duckdb`, а не на диске Windows. Чтобы дать больше памяти, создайте `C:\Users\<имя>\.wslconfig` с секцией `[wsl2]` и строкой `memory=12GB`, затем выполните `wsl --shutdown`.
- Чтение 5+ ГБ Parquet с диска Windows через Docker медленнее, чем без Docker. Для расчёта на полных данных быстрее `python -m pipeline --notebook` в venv, а `docker compose up --build` после этого возьмёт готовые этапы из кэша.
- В Linux файлы, созданные контейнером, принадлежат root. Вернуть себе: `sudo chown -R $USER data reports pa_s3_churn_forecast.ipynb`.

### Запуск без Docker

```bash
pip install -r requirements.txt               # добавились scikit-learn, xgboost, prophet
python -m pipeline                            # все этапы; готовые — из кэша
python -m pipeline --notebook                 # то же + выполнить ноутбук PA-S3 и сохранить с выводами
python -m pipeline --force model              # пересчитать модели и всё, что от них зависит
python -m pipeline --stages forecast          # только прогноз (и его входы)
```

Или откройте `pa_s3_churn_forecast.ipynb` → *Run All*: первая ячейка сама вызовет пайплайн. Ноутбуки PA-S1 и PA-S2 при этом можно не закрывать: пайплайн не открывает `work.duckdb`, а читает Parquet.

**Время на полных данных.** Если слой PA-S1 уже собран, первый прогон занимает десятки минут: технические аккаунты по всем логам, признаки за полгода логов, обучение трёх моделей на ~800 тыс. строк, Prophet. Повторные прогоны берут готовые этапы из кэша. Для отладки — `KKBOX_SAMPLE_PCT=5`, как в PA-S1.

Параметры PA-S3 зафиксированы в `pipeline/config.py` до обучения: сид, разбиение 80/20, срезы меток, гиперпараметры, допущения о цене ошибки (ARPPU, маржа, скидка, доля «спасённых»), горизонты прогноза.

### Перед сдачей PA-S3

- [ ] Пайплайн выполнен с `KKBOX_DATA=kkbox` и `KKBOX_SAMPLE_PCT=100`: `docker compose up --build` или `python -m pipeline --notebook`.
- [ ] `pa_s3_churn_forecast.ipynb` сохранён **с выводами**, без плашки «Демо-данные». Тексты «Вывод» написаны по прогону `kkbox_p100`: после перезапуска на других данных их нужно переписать.
- [ ] В §6 ноутбука — «Ряды пайплайна совпадают с PA-S1»: база EPS и DAU те же, что в `reports/summary_kkbox_p100.json`.
- [ ] Закоммичены `pa_s3_churn_forecast.ipynb`, `reports/summary_s3_kkbox_p100.json`, `reports/pa_s3_report_kkbox_p100.md`, `reports/s3_kkbox_p100/`.

---

## Как быстро делать свои запросы

Рабочий слой — обычные Parquet-файлы, их можно читать DuckDB из любого Python-скрипта или отдельного ноутбука, не трогая основной:

```python
import duckdb

db = duckdb.connect()   # отдельное подключение в памяти — не конфликтует с ноутбуком
P = "data/processed/kkbox_p100"

db.sql(f"""
    SELECT payment_plan_days, COUNT(*) AS n
    FROM '{P}/transactions.parquet'
    GROUP BY ALL ORDER BY n DESC LIMIT 10
""").show()

# логи «пользователь × день» только за 2017 год: читаются лишь нужные месячные файлы
df = db.sql(f"""
    SELECT log_date, COUNT(*) AS dau
    FROM '{P}/user_daily/ym=2017-*/*.parquet'
    GROUP BY ALL ORDER BY 1
""").df()
```

Что где лежит:

| Путь | Содержимое |
|---|---|
| `members.parquet` | профиль: `uid`, `city`, `bd`, `gender`, `registered_via`, `registration_date` |
| `transactions.parquet` | транзакции v1+v2: даты как `DATE`, `expire_date`, метка файла `src` |
| `labels.parquet` | официальные метки оттока: `uid`, `is_churn`, `label_month` |
| `user_logs/ym=YYYY-MM/` | сырые строки логов по месяцам |
| `user_daily/ym=YYYY-MM/` | очищенные «пользователь × день»: без дублей, частичные строки сложены |
| `work.duckdb` | производные таблицы ноутбука: `tx`, `members`, `bad_users`, `paid_coverage`, `user_month_activity`, `expiry_events`, `new_payers` |

Производные таблицы удобно смотреть, когда ноутбук закрыт: `duckdb.connect("data/processed/kkbox_p100/work.duckdb", read_only=True)`. Пока ядро ноутбука запущено, файл занят. Так устроен DuckDB: один процесс на запись.

Почему DuckDB, а не pandas: `user_logs.csv` (~30 ГБ, сотни миллионов строк) не помещается в память. DuckDB читает Parquet колонками и потоком, работает на всех ядрах и при нехватке памяти выгружает промежуточные данные в `data/tmp`. В pandas попадают только агрегаты.

## Параметры запуска

Задаются строками в `.env` (шаблон — `.env.example`) или переменными окружения; переменная окружения важнее файла. После изменения перезапустите ядро.

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `KKBOX_DATA` | `kkbox` | `kkbox` — данные из `data/raw`; `fake` — демо-данные из `data/fake/raw` |
| `KKBOX_SAMPLE_PCT` | `100` | доля пользователей, % (1–100) |
| `KKBOX_MEMORY_LIMIT` | `6GB` | лимит памяти DuckDB, ≈ 60–70 % RAM |
| `KKBOX_THREADS` | все ядра | число потоков DuckDB (и моделей PA-S3) |
| `KKBOX_FAKE_USERS` | `5000` | PA-S3: сколько пользователей сгенерировать, если демо-данных ещё нет |
| `KAGGLE_API_TOKEN` | — | PA-S3 в Docker: токен Kaggle, если данных нет и их нужно скачать |
| `KKBOX_TMP_DIR` | `data/tmp` | PA-S3: папка для временных файлов DuckDB (в Docker — `/tmp/duckdb` внутри контейнера) |

Параметры анализа (окно, правило оттока, порог вовлечённости, маржа) зафиксированы в первой ячейке ноутбука и в следующих сдачах не меняются.

## Работа в команде

- Данные каждый участник скачивает и собирает у себя: передавать их через git, облако или чаты нельзя по правилам соревнования.
- Разрабатывайте на `KKBOX_SAMPLE_PCT=5`. Финальный прогон на 100 % делает один человек и коммитит ноутбук с выводами.
- `.ipynb` плохо сливается в git. Договоритесь, кто правит ноутбук в каждый момент, работайте в отдельных ветках через pull request. Для просмотра изменений удобен `pip install nbdime` и `nbdiff-web`.
- В git попадают только код, ноутбук, `requirements*.txt/.lock` и агрегаты в `reports/`.

## Откуда данные и на каких условиях

- **Источник:** Kaggle, WSDM Cup 2018 — KKBox's Churn Prediction Challenge; данные предоставлены KKBox.
- **Условия:** правила соревнования (вкладка *Rules*), которые каждый участник принимает сам. Данные используются в учебных целях и третьим лицам не передаются, поэтому в репозитории их нет, а есть скрипт загрузки. Перед использованием сверьтесь с актуальным текстом правил.
- **Версия:** обновлённый релиз соревнования — `members_v3`, `transactions` + `transactions_v2`, `user_logs` + `user_logs_v2`, метки `train` (февраль 2017) и `train_v2` (март 2017).

## Что получилось

*Заполнить после прогона на 100 % — числа из таблицы §9 ноутбука или из `reports/summary_kkbox_p100.json`.*

| Показатель | Значение |
|---|---|
| North Star — вовлечённые платящие подписчики в месяц (база) | |
| D1 — доля продлений · D2 — активные дни на платящего | |
| Риск — доля отмен | |
| DAU / WAU / MAU · stickiness | |
| Удержание M1 / M3 / M6 / M12 | |
| LTV₁₂ · CAC-промо · LTV/CAC | |
| Совпадение правила оттока с официальной меткой | |

## Частые проблемы

| Симптом | Что делать |
|---|---|
| `403` при скачивании | Не приняты правила соревнования или нет токена (шаг 5) |
| `Нет файла … в …\data\raw` при запуске на демо-данных | Ноутбук не видит режим `fake`: добавьте `KKBOX_DATA=fake` в `.env` (шаг 4) и перезапустите ядро. Первая ячейка должна печатать `Данные: fake` |
| `Нет файла … в …\data\raw` на настоящих данных | Не выполнен шаг 6 или он завершился с ошибкой: в конце `download_data.py` должен перечислить 7 файлов. Проверить: `dir data\raw` |
| Для `.7z` нужен 7-Zip | Установите 7-Zip (шаг 0) или `pip install py7zr` |
| Ядро падает или «Out of Memory» | Уменьшите `KKBOX_MEMORY_LIMIT` и `KKBOX_THREADS`, закройте другие программы; на 8 ГБ RAM — `5GB` и 2–4 потока |
| Закончилось место во время сборки | Освободите место (временные файлы — в `data/tmp`) и перезапустите: готовые шаги пропустятся, прерванный пересоберётся |
| `Could not set lock on file … work.duckdb` | Ноутбук открыт в другом ядре: закройте его или перезапустите ядро |
| `pip` не находит версию пакета или падает на `metadata-generation-failed` / `meson setup` при установке pandas | Окружение создано не на Python 3.13 (часто на 3.15): pip пытается собрать pandas из исходников. Пересоздайте `.venv` на 3.13 (шаг 2) |
| Нужно пересобрать рабочий слой с нуля | Удалите `data/processed/kkbox_p100/` и выполните ноутбук заново |
| PA-S3: `ValidationError: Проверки данных не пройдены` | Этап `validate` нашёл критическую проблему; список проверок — в журнале и в `data/processed/<режим>/s3/validate/validation.json` |
| PA-S3: нужно пересчитать этап, хотя кэш считает его готовым | `python -m pipeline --force <этап>` (`--force all` — всё) или удалите `data/processed/<режим>/s3/<этап>/` |
| PA-S3 в Docker: `Killed`, код выхода 137 или `Cannot allocate memory` | Контейнеру не хватило памяти: дайте WSL2 больше памяти (`.wslconfig`, см. раздел PA-S3) или уменьшите `KKBOX_MEMORY_LIMIT` и `KKBOX_THREADS` (например, `4GB` и `4`); либо считайте без Docker: `python -m pipeline --notebook` |
| `docker compose`: `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified` | Не запущен Docker Desktop: запустите его и дождитесь *Engine running*, проверка — `docker info` |

## Удаление данных после курса

```bash
rm -rf data/raw/*.csv data/processed/* data/tmp/* data/fake/*      # macOS / Linux
```
```powershell
Remove-Item -Recurse -Force data\raw\*.csv, data\processed\*, data\tmp\*, data\fake\*   # Windows
```
