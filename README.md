<p align="center">
  <img src="assets/sun.jpg" width="380" alt="Корональная дыра на снимке SDO/AIA">
  <br>
  <sub>PIA21067 «Earth-Directed Coronal Hole», NASA/SDO. Источник: <a href="https://photojournal.jpl.nasa.gov/catalog/PIA21067">NASA Photojournal</a></sub>
</p>

<h1 align="center">Шумные каталоги как разметка</h1>


# SunObjectDetection
Обучение модели на классических каталогах данных с солнца с шумной целевой переменной

<p align="center">
  <img src="https://img.shields.io/badge/статус-чекпоинт_4-e08a1e?style=for-the-badge">
  <img src="https://img.shields.io/badge/данные-SDO_|_SOHO_|_LASCO_|C2 C3-b8650f?style=for-the-badge">
</p>

_**Состав команды:**_
1) Калюжный Арсений
2) Ряжапов Айдар
3) Семина Евгения

_**Куратор:**_ Хабарова Ольга

## Идея
Классические алгоритмы (SPOCA, CACTus) дают много бесплатной, но неточной разметки. Мы учимся на ней как на шумных метках и проверяем, может ли модель превзойти алгоритм, который эти метки создал.

## Данные и разметка
SDO/AIA — EUV, 193Å для корональных дыр, активных областей
SDO/HMI — магнитограммы для физических проверок
SOHO/LASCO C2/C3 - коронограммы для корональных выбросов масс (CME)

## Материалы проекта

- [Чекпоинт 2. Разведочный анализ](https://github.com/OlgaKhabarova17/SunObjectDetection/tree/main/EDA)
- [Чекпоинт 3. Сегментация корональных дыр](https://github.com/OlgaKhabarova17/SunObjectDetection/blob/main/ML.ipynb) · [Повторный запуск](checkpoint3/README.md)

## Чекпоинт 4. Сервис сегментации

**Solar Lab** выделяет корональные дыры по паре кадров SDO/AIA. В интерфейсе можно проверить четыре модели, сопоставить контуры с рисунками NOAA SWPC и сравнить семь методов. Веса ONNX и данные для проверки входят в репозиторий. Для работы достаточно CPU.

По умолчанию в интерфейсе выбрана **SolarNet Compact**. На 58 тестовых датах её средний IoU равен 0,446 при seed 13. Для U-Net с тем же seed он равен 0,417. [Как устроены модели и что показали измерения](coronal/README.md).

![Анализ снимка SDO/AIA за 7 декабря 2024 года](assets/solar-lab.png)

### Запуск

В корне репозитория выполните команду ниже. Нужны Python 3 для генерации локальных секретов и Docker с Compose. При первой сборке нужен интернет для загрузки образов и зависимостей.

```sh
./scripts/start.sh
```

Скрипт один раз создаёт закрытый файл `.env` по структуре [.env.example](.env.example) и запускает `docker compose up --build -d --wait`. Если на Mac установлен только Colima с плагином внутри виртуальной машины, скрипт обращается к Compose через `colima ssh`. При старте API применяет миграции Alembic и добавляет в PostgreSQL недостающие записи исходного эксперимента.

Откройте [интерфейс](http://127.0.0.1:8000/) или [Swagger UI](http://127.0.0.1:8000/docs). На экране анализа уже выбран снимок за 7 декабря 2024 года. Для входа используйте `ADMIN_USER` и `ADMIN_PASSWORD` из локального `.env`. В Swagger нажмите **Authorize** и укажите те же значения в полях username и password. Токен действует 30 минут. Для просмотра и расчёта маски вход не требуется.

### Проверка через терминал

```sh
base=http://127.0.0.1:8000
curl -fsS "$base/health"
curl -fsS "$base/models/compare?metric=mean_iou&split=test"
curl -fsS -F day=2024-12-07 -F model=unet "$base/forward" -o prediction.json
python3 -c 'import json; d=json.load(open("prediction.json")); print(d["regions"], d["area_pct"], d["iou"])'
```

API при пропущенном поле `model` сохраняет прежний выбор `unet`. Для новой модели укажите `model=compact`, для ансамбля `model=scale`. В примере выше для U-Net ожидаются 4 области, около 5,67% площади рабочей области и IoU 0,660. В `prediction.json` поле `mask` содержит бинарную маску 128 × 128 с севером вверху. В интерфейсе её можно скачать как PNG.

Для загрузки своего снимка нужен один файл NumPy v1 с массивом `float32` в порядке C и формой `(2, 128, 128)`. Первый канал соответствует 193 Å, второй 211 Å. Входные кадры совмещены, север внизу, радиус Солнца равен 0,45 ширины, центр лежит между центральными пикселями. На диске не должно быть пропусков. Подготовка описана в [коде чекпоинта 3](checkpoint3/prepare.py). Пример для проверки загрузки можно получить через API.

```sh
curl -fsS "$base/observations/2024-12-07" -o aia.npy
curl -fsS -F file=@aia.npy -F model=dilated -F threshold=0.75 "$base/forward" -o uploaded.json
```

В одном запросе укажите только `file` или только `day`. Для загруженного файла сервер не знает эталонной маски, поэтому `reference`, `iou` и `dice` равны `null`.

### Эксперимент с другим порогом

В интерфейсе откройте **Эксперименты → Проверить порог**. Эксперимент выполняет новый инференс на 55 валидационных парах, сохраняет результат отдельно и не меняет тестовый рейтинг. Тот же сценарий для автоматически созданного `.env` можно запустить из терминала.

```sh
base=http://127.0.0.1:8000
. ./.env
token=$(curl -fsS --data-urlencode "username=$ADMIN_USER" --data-urlencode "password=$ADMIN_PASSWORD" "$base/token" | python3 -c 'import sys,json; print(json.load(sys.stdin)["access_token"])')
curl -fsS -H "Authorization: Bearer $token" -H 'Content-Type: application/json' \
  -d '{"model":"dilated","threshold":0.65}' "$base/experiments"
curl -fsS "$base/experiments?kind=threshold&limit=5"
unset token ADMIN_PASSWORD JWT_SECRET POSTGRES_PASSWORD
```

### Разработка

Для изолированной проверки API и тестов подойдёт Python 3.12. Команды выполняются из корня проекта в отдельном окружении. Для локального запуска без Docker после установки примените `alembic upgrade head` и запустите `uvicorn app.main:app --port 8001`. При отсутствии переменной `DATABASE_URL` сервис использует файл SQLite.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install '.[dev]'
python scripts/init_env.py
ruff check .
mypy .
pytest -q
```

Остановка контейнеров командой `docker compose down` сохраняет данные в именованном томе. Для Colima без плагина на хосте используйте `colima ssh -- docker compose down` из корня проекта.

[Устройство сервиса, метрики и результаты проверки](CHECKPOINT4.md)

## Что получится в итоге
Итоговый продукт - небольшая веб-платформа.

**План работы**
Пока предварительный и точно поменяется по ходу. Выражаем надежды, что не все будет в последний месяц

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#ffd8a8','primaryTextColor':'#000000','lineColor':'#e08a1e','sectionBkgColor2':'#fff4e6'}}}%%
gantt
    dateFormat X
    axisFormat %s
    section Подготовка
    Погружение     :0, 3
    Данные         :3, 6
    section Модели
    Борьба с шумом :6, 9
    Физика         :9, 12
    section Продукт
    Платформа      :10, 14
    Финал          :14, 16
```

| Недели | Этап | Что делаем | Результат |
|:---:|---|---|---|
| конец сентября-ноябрь | Погружение | Читаем статьи, делимся в чате и на созвонах, осваиваем SunPy | Общие заметки |
| ноябрь-декабрь | Данные | Собираем AIA и HMI, достаём разметку SPOCA, сами размечаем контрольный набор | Пайплайн данных, тестовый набор |
| декабрь-март | Борьба с шумом | U-Net «в лоб», затем устойчивые лоссы и co-teaching | Таблица сравнения методов |
| март-апрель | Физика | Полярность по HMI, согласованность соседних кадров | Лучшая модель |
| апрель-май| Платформа | Просмотр снимков и масок, карта неуверенности, CME при наличии времени | Рабочий сайт |
| май-июнь | Финал | Убедиться, что все работает и все ок | Защита |
