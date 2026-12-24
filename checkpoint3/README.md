# Чекпоинт 3. Сегментация корональных дыр

[ML.ipynb](https://github.com/OlgaKhabarova17/SunObjectDetection/blob/main/ML.ipynb) содержит эксперименты и выводы. В ноутбуке сохранены результаты выполненных ячеек. Следующие команды пересобирают таблицы и графики из сохранённых результатов. Выполняйте их из корня репозитория.

```sh
python -m pip install -r checkpoint3/requirements.txt
python -m checkpoint3.make_notebook
```

## Повторное обучение

Подготовка проверена на Python 3.12. Скачайте `tool_selections.tar.gz`, `drawings.tar.gz` и `aia.tar.gz` из папки авторов в `tmp/checkpoint3/`. Скрипт берёт из архивов рисунки SWPC и кадры 193/211 Å за 2024 год. [Архивы CHASM-SWPC](https://drive.google.com/drive/folders/1HcbX_G91m1sqw7f6UuFHxQvkNFEf_p1t) · [Описание разметки](https://arxiv.org/abs/2511.14044)

```sh
python -m checkpoint3.prepare \
  --archives tmp/checkpoint3 --years 2024 --size 128 --maximum-gap 900 \
  --out results/checkpoint3/chasm_2024.npz
OPENBLAS_NUM_THREADS=1 python -m checkpoint3.benchmark \
  --data results/checkpoint3/chasm_2024.npz --out results/checkpoint3/reproduced \
  --epochs 24 --device cpu
```

Для GPU укажите `--device cuda`. На `node2` с настроенным окружением Slurm доступен [run.sbatch](run.sbatch). Основной прогон выполнен на RTX 3060, номер задания 572, seed 13, 37 и 73. При повторном обучении метрики отдельных запусков могут немного различаться.

## Файлы эксперимента

| Файл | Содержимое |
|---|---|
| [metrics.csv](../results/checkpoint3/metrics.csv) | Метрики по моделям и seed на валидации и тесте |
| [per_day.csv](../results/checkpoint3/per_day.csv) | Метрики и элементы матрицы ошибок по каждой дате |
| [training.json](../results/checkpoint3/training.json) | История обучения, кривая объёма данных и проверка аугментаций |
| [config.json](../results/checkpoint3/config.json) | Настройки прогона и сетка порогов SPoCA |
| [split.csv](../results/checkpoint3/split.csv) | Разбиение по датам |
| [chasm_2024.json](../results/checkpoint3/chasm_2024.json) | Соответствие кадров AIA и рисунков SWPC, причины исключений после отбора разметки |

Команда повторного обучения сохраняет модельные веса, маски и таблицы в указанную папку `--out`. Ноутбук использует результаты основного прогона из `results/checkpoint3/`.
