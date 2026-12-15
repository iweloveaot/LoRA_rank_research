# Влияние ранга LoRA на точность классификации новостей AG News

Эксперимент сравнивает пять рангов LoRA (2, 4, 8, 16, 32) на SmolLM2-135M. Для каждого ранга использованы seed 42–46. Основная серия с постоянным α = 16 и контрольная серия с постоянным α/r = 2 включают по 25 запусков. Во всех запусках обучали только адаптеры в `q_proj` и `v_proj` с α = 16, dropout = 0,05, AdamW и learning rate 1e-4. Эффективный батч — 32 примера (8 × 4). Для итоговой оценки использовали чекпойнт после 500 шагов оптимизатора.

## Воспроизведение

1. Откройте [ноутбук подготовки данных](notebooks/LoRA_data.ipynb) или скачайте [три подготовленных разбиения и контракт](https://drive.google.com/drive/folders/1xq_N8aSEY_YUwkgrk_Q7EIBepX76uCn5) в папку `data/`. Веса и токенизатор загружаются с закреплённой ревизии [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2). Источник разбиений — [AG News](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4).
2. Откройте [финальный ноутбук обучения и оценки](notebooks/LoRA_rank_TEAM_MAIN.ipynb) в Colab с GPU. Укажите путь к папке с `data/` в переменной `PROJECT`, выберите номер участника (1–5 соответствуют seed 42–46) и выполните проверку данных и ячейки основной серии. Код, зависимости и конфигурация встроены в ноутбук. Копии исходников для чтения находятся в [src/](src/), фиксированный протокол — в [configs/](configs/). Оценка основной серии интегрирована в этот ноутбук. [Отдельный ноутбук оценки](notebooks/LoRA_rank_evaluation_clean.ipynb) оставлен как вспомогательный и требует настройки параметров запуска.
3. Для серии с α/r = 2 откройте [ноутбук контроля](notebooks/LoRA_rank_CONTROL_SCALE2.ipynb). Он использует те же разбиения и отдельную выходную папку, указанную в ячейке настройки. Доступны [конфигурация](configs/config.control.json), [зафиксированный протокол](configs/control_protocol.json), [исходники и тесты](src/control/) и [полная папка контрольных запусков](https://drive.google.com/drive/folders/15Cd3sfs3KKMqLJC2tK3G9CFdu6KDYZSS) с журналом, оценками, логами и чекпойнтами.
4. Откройте [ноутбук анализа](notebooks/LoRA_rank_analysis.ipynb). Для воспроизведения таблиц отчёта укажите папку с [итоговым журналом и результатами оценки](https://drive.google.com/drive/folders/1XdevwA5GjLXEEf372rxLdY-oTUKioZo3) в переменной `ROOT` и включите `RUN_REAL_ANALYSIS`. Для контроля задайте `SERIES = 'control'` и укажите в `CONTROL_ROOT` путь к полной папке контрольных запусков на смонтированном Диске. Обрабатывайте серии по отдельности. Для попарных сравнений используйте один и тот же `(seed, rank)` в обоих протоколах. Для повторной оценки доступны [чекпойнты](https://drive.google.com/drive/folders/1pzo-l879Hzt2ds2ylV3-tZ674XGJbLUy). Точные пути к адаптерам указаны для каждого запуска в [all_runs.csv](results/all_runs.csv).

[Посмотреть выполненный анализ контроля](notebooks/LoRA_rank_analysis_control_executed.ipynb). Копия ноутбука участницы 5 содержит статус 25 из 25 и девять графиков из запуска, по которому подготовлена итоговая выгрузка. Для повторного запуска используйте [ноутбук анализа](notebooks/LoRA_rank_analysis.ipynb) из шага 4.

Для построения PNG нужен `rsvg-convert` или CairoSVG. Проверки отдельных этапов входят в соответствующие ноутбуки. В `tests/` сохранены исходные тесты, часть из них использует файлы окружения, которые создаются при запуске ноутбуков.

## Результаты

[Сводка по рангам](results/summary_by_rank.csv) и [графики](results/figures/) содержат результаты основной серии. При α = 16 максимальная средняя точность составила 86,82% при ранге 2. При α/r = 2 средняя точность выросла с 83,90% при ранге 2 до 88,74% при ранге 32. [Сводка и кривые контрольной серии](results/control_scale2/) опубликованы отдельно. Источник контрольной выгрузки — [папка анализа](https://drive.google.com/drive/folders/1QwtaEJXTFSWw11csizrjKKN6lWA-rVJ5). Базовая модель получила 0% при строгом сопоставлении с допустимыми метками классов.

[Попарное сравнение двух протоколов по рангам](results/control_scale2/comparison_by_rank.csv) можно пересчитать командой:

```bash
python src/compare_series.py results/all_runs.csv results/control_scale2/all_runs.csv results/control_scale2/comparison_by_rank.csv
```

[Текущая версия отчёта](https://docs.google.com/document/d/1GJuVhxAoOXYHJEioGGSMTrW3RhJHyUufCQaJKAVDz_8/edit)
