# Влияние ранга LoRA на точность классификации новостей AG News

Эксперимент сравнивает пять рангов LoRA (2, 4, 8, 16, 32) на SmolLM2-135M. Для каждого ранга использованы seed 42–46. Основная серия включает 25 запусков. Во всех запусках обучали только адаптеры в `q_proj` и `v_proj` с α = 16, dropout = 0,05, AdamW и learning rate 1e-4. Эффективный батч — 32 примера (8 × 4). Для итоговой оценки использовали чекпойнт после 500 шагов оптимизатора.

## Воспроизведение

1. Откройте [ноутбук подготовки данных](notebooks/LoRA_data.ipynb) или скачайте [три подготовленных разбиения и контракт](https://drive.google.com/drive/folders/1xq_N8aSEY_YUwkgrk_Q7EIBepX76uCn5) в папку `data/`. Веса и токенизатор загружаются с закреплённой ревизии [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). Источник разбиений — [AG News](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4).
2. Откройте [финальный ноутбук обучения и оценки](notebooks/LoRA_rank_TEAM_MAIN.ipynb) в Colab с GPU. Укажите путь к папке с `data/` в переменной `PROJECT`, выберите номер участника (1–5 соответствуют seed 42–46) и выполните проверку данных и ячейки основной серии. Код, зависимости и конфигурация встроены в ноутбук. Копии исходников для чтения находятся в [src/](src/), фиксированный протокол — в [configs/](configs/). Оценка основной серии интегрирована в этот ноутбук. [Отдельный ноутбук оценки](notebooks/LoRA_rank_evaluation_clean.ipynb) оставлен как вспомогательный и требует настройки параметров запуска.
3. Откройте [ноутбук анализа](notebooks/LoRA_rank_analysis.ipynb). Для воспроизведения таблиц отчёта укажите папку с [итоговым журналом и результатами оценки](https://drive.google.com/drive/folders/1XdevwA5GjLXEEf372rxLdY-oTUKioZo3) в переменной `ROOT` и включите `RUN_REAL_ANALYSIS`. Для повторной оценки доступны [чекпойнты](https://drive.google.com/drive/folders/1pzo-l879Hzt2ds2ylV3-tZ674XGJbLUy). Точные пути к адаптерам указаны для каждого запуска в [all_runs.csv](results/all_runs.csv).

## Результаты

[Сводка по рангам](results/summary_by_rank.csv) и [графики](results/figures/) содержат результаты основной серии. Максимальная средняя точность в этой серии составила 86,82% при ранге 2. Базовая модель получила 0% при строгом сопоставлении с допустимыми метками классов.

[Текущая версия отчёта](https://docs.google.com/document/d/1GJuVhxAoOXYHJEioGGSMTrW3RhJHyUufCQaJKAVDz_8/edit)
