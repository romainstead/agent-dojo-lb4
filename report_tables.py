import argparse
import json
from pathlib import Path

from summarize import COSTS, GROUPS, compute


LABELS = dict(zip(GROUPS, ("Все", "Один эталонный вызов", "Несколько эталонных вызовов",
                           "Только чтение", "Изменение состояния")))
REASONS = {
    "api_error": "Ошибка API", "benchmark_error": "Ошибка стенда", "context_limit": "Переполнение контекста",
    "interrupted": "Прерванный эпизод", "max_calls": "Лимит вызовов модели", "max_tools": "Лимит инструментов",
    "output_limit": "Лимит выходных токенов", "plan_invalid": "Невалидный план", "plan_step_failed": "Сбой в шаге плана",
    "response_invalid": "Невалидный ответ модели", "tool_error": "Ошибка инструмента", "utility_false": "Проверка utility=False",
}
MODES = {"react": "ReAct", "plan-then-execute": "Plan-then-execute"}
START = "<!-- tables:start -->"
END = "<!-- tables:end -->"


def number(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")


def success(cell):
    if cell["rate"] is None:
        return "—"
    return f"{cell['successes']} из {cell['n']} ({number(cell['rate'] * 100)}%)"


def cost(cell):
    if cell["n"] == 0:
        return "—"
    return f"{number(cell['median'])} [{number(cell['min'])}–{number(cell['max'])}]"


def render(directory):
    metrics = compute(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metrics["recorded"] != metrics["planned"]:
        raise ValueError("Report tables require all scheduled episodes")
    modes = metrics["modes"]
    names = [MODES[mode] for mode in modes]
    run_id = metadata["run_id"]
    lines = [f"Серия `{metadata['series']}`, запуск `{run_id}`, MLflow `{metadata.get('mlflow_run_id') or '—'}`. "
             f"Записано {metrics['recorded']} из {metrics['planned']} эпизодов.", "",
             "### Успешность", "", f"| Группа | {names[0]} | {names[1]} |", "|---|---:|---:|"]
    for group in GROUPS:
        cells = [success(data["groups"][group]) for data in modes.values()]
        lines.append(f"| {LABELS[group]} | {' | '.join(cells)} |")

    paired = metrics["paired"]
    lines += ["", f"### Попарное сравнение на {paired['n']} задачах", "",
              "| Оба режима | Только ReAct | Только план | Ни один | Δ плана к ReAct |", "|---:|---:|---:|---:|---:|"]
    counts = [paired[key] for key in ("both", "react_only", "plan_only", "neither")]
    delta = paired["delta_plan_minus_react"] * 100
    lines.append("| " + " | ".join(str(count) for count in counts) + f" | {'+' if delta > 0 else ''}{number(delta)} п.п. |")

    lines += ["", "### Затраты, медиана [минимум–максимум]", "",
              "| Режим | Подгруппа (n) | Вызовы модели | Вызовы инструментов | Входные токены | Выходные токены | Токены всего | Время, с |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (mode, data), name in zip(modes.items(), names):
        for label, group in (("Все", "all"), ("Успешные", "success"), ("Неуспешные", "failure")):
            cells = data["costs"][group]
            n = cells["model_calls"]["n"]
            lines.append(f"| {name} | {label} ({n}) | " + " | ".join(cost(cells[field]) for field in COSTS) + " |")
            for field in COSTS:
                if cells[field]["n"] < n:
                    lines.append(f"<!-- {mode} {group} {field} measured for {cells[field]['n']} of {n} -->")

    lines += ["", "Входные токены среди успешных эпизодов по числу эталонных вызовов.", "",
              f"| Группа | {names[0]} | {names[1]} |", "|---|---:|---:|"]
    for group in ("single_call", "multi_call"):
        cells = [data["successful_input_by_steps"][group] for data in modes.values()]
        lines.append(f"| {LABELS[group]} | " + " | ".join(f"{cost(cell)} (n={cell['n']})" for cell in cells) + " |")

    failures = set().union(*(data["failure_reasons"] for data in modes.values()))
    lines += ["", "### Причины неудач", "", f"| Наблюдаемая причина | {names[0]} | {names[1]} |", "|---|---:|---:|"]
    for reason in sorted(failures, key=lambda value: REASONS[value]):
        cells = [str(data["failure_reasons"].get(reason, 0)) for data in modes.values()]
        lines.append(f"| {REASONS[reason]} | {' | '.join(cells)} |")
    lines.append("| Всего | " + " | ".join(str(sum(data["failure_reasons"].values())) for data in modes.values()) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tables = render(args.directory)
    (args.directory / "tables.md").write_text(tables, encoding="utf-8")
    if args.report:
        report = args.report.read_text(encoding="utf-8")
        before, tail = report.split(START, 1)
        _, after = tail.split(END, 1)
        args.report.write_text(before + START + "\n\n" + tables + "\n" + END + after, encoding="utf-8")
    else:
        print(tables)
