# ЛР4. Агент с инструментами на AgentDojo

[Отчёт](report.md) · [Подробное объяснение и защита](explain.md) · [Прогноз](forecast.md) · [Манифест данных](data/manifest.json)

## Пересчёт готовых результатов

Распакуйте [lr4-artifacts.zip](lr4-artifacts.zip) в корень проекта. В архив входят итоговый запуск, SQLite MLflow с артефактами и две отладочные серии для проверки лимита на защите. Подготовьте Python 3.12 в PowerShell.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
```

<!-- reproduction:start -->

Итоговая серия `62075d9f5de64363a15fdb98567e8385` выполнена из коммита `7753161a1c7933eb3605d062d53acbf71384449e`.

```powershell
$holdout = 'runs/62075d9f5de64363a15fdb98567e8385'
& $python checks.py --run $holdout
& $python summarize.py $holdout
& $python report_tables.py $holdout --report report.md
```

<!-- reproduction:end -->

Проверки без модели запускаются командой `& $python checks.py`. Команда `.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow/mlflow.db` открывает журнал эксперимента `lr4`. Запускайте её из корня проекта, где доступен относительный путь `./mlflow/artifacts`.

## Повторение эксперимента

1. Создайте отдельный checkout коммита итогового запуска. AgentDojo `0.1.35` содержит `workspace` версии бенчмарка `v1.2.2`. Скрипт проверяет версию, идентификаторы и манифест при запуске. Для пересоздания накопительного манифеста из соседней работы выполните `& $python data_io.py` при наличии `../lb3/data/manifest.json`.
2. Запустите сервер модели из ЛР1 с контекстом 16 384. При необходимости восстановите [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) и [веса Qwen3-4B GGUF](https://huggingface.co/olivergallego/Qwen3-4B-Q4_K_M-GGUF/tree/db07c3e565ffd51c3031f276092bca40029c13b1). Скрипт проверяет SHA‑256 файла, который сервер сообщает в `/props`.

```powershell
..\lb1\.local\llama-server.exe -m ..\lb1\.local\models\qwen3-4b-q4_k_m.gguf -ngl 99 -c 16384 -np 1 -t 6 -tb 6 --jinja --alias qwen-local --host 127.0.0.1 --port 8084 --no-context-shift -lv 3
```

3. Из другого терминала запустите отладочную и итоговую серии. Менять настройки по результатам разрешено на этапе dev. Перед holdout зафиксируйте рабочее дерево и прогноз в Git.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python run.py dev
git status --porcelain
& $python run.py holdout
```

Каждая серия получает собственный каталог `runs/<run_id>`. Для продолжения прерванной серии передайте её каталог в `--resume runs/<run_id>` той же команде. Законченные эпизоды восстанавливаются из файлов трейсов. Если процесс остановился во время эпизода и его трейс не записан, эпизод учитывается как прерванный, после чего выполняются оставшиеся записи. Запускайте один процесс на каталог серии и сервер.

Проверка лимита на защите выполнялась только на `dev`. Чтобы её повторить, создайте копию `config.yaml`, измените в ней `limits.tool_calls` на `3` и укажите копию в `run.py dev --config <путь>`. Точные конфигурации обоих отладочных запусков есть в архиве.

## Артефакты

- `config.yaml` фиксирует итоговые параметры, список пар и порядок эпизодов. `metadata.json` содержит время, запуск, коммит, модель, параметры сервера, версии окружения и хеши входов.
- `traces/*.json` содержат запросы модели с историей и схемами, ответы API, вызовы и наблюдения инструментов, финальный ответ и вердикт стенда.
- `results.jsonl` строится из отдельных трейсов. `metrics.json` и `tables.md` восстанавливаются из `results.jsonl` и расписания. `warmup.json` содержит отдельный синтетический вызов для проверки формата `tool_calls`.
