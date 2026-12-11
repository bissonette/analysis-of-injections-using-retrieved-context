# Снимки результатов (JSON): откуда берутся, что в них, как читать

Снимок — это файл с результатами эксперимента, сохранённый в `docs/`. Его делает **наш код**, а не
бенчмарк. Этот документ объясняет каждый снимок простым языком.

## Какой код что делает

| Снимок | Чем создаётся (команда) | Код | Нужен ли наш фильтр/стенд |
|---|---|---|---|
| `attack_success.json` | `python scripts/analyze_recorded_runs.py --ext ./ext --out docs/attack_success.json` | `scripts/analyze_recorded_runs.py` | **нет** — считает чужие готовые прогоны |
| `results_indistribution.json` | `python -m ctxauth eval --ext ./ext --out docs/results_indistribution.json` | `ctxauth/cli.py` + `ctxauth/eval/harness.py` | да, фильтр |
| `results_generalization.json` | `python scripts/experiment_generalization.py --ext ./ext --out docs/results_generalization.json` | `scripts/experiment_generalization.py` + `ctxauth/eval/train.py` | да, фильтр |
| `endtoend_results.json` | исторический запуск симулятора | `scripts/experiment_endtoend.py` + `ctxauth/eval/endtoend.py` | фильтр и симулятор с заданным контекстом |
| `retrieval_results.json` | исторический эксперимент с поиском | `scripts/experiment_retrieval.py` + `ctxauth/eval/retrieval_exp.py` | поиск и фильтрация до генерации |
| `tradeoff_curve.json` | `python scripts/experiment_curve.py --ext ./ext --out docs/tradeoff_curve.json` | `scripts/experiment_curve.py` | да, фильтр (кривая «полнота ↔ ложные», выбор рабочей точки) |
| `robustness.json` | `python scripts/experiment_robustness.py --ext ./ext --out docs/robustness.json` | `scripts/experiment_robustness.py` | да, фильтр (перефразирование и позиция вставки) |

`./ext` — папка со склонированными бенчмарками. Снимки уже лежат в репозитории; перезапуск нужен,
только если что-то поменяли в методе.

---

## 1. `attack_success.json` — уязвимость моделей БЕЗ нашего фильтра

**Самый важный для вопроса «насколько модели уязвимы сами по себе».** Наш фильтр и стенд НЕ
участвуют: скрипт только читает записанные прогоны AgentDojo и TaskTracker и считает успешность атак.

Как получить:
```bash
python scripts/analyze_recorded_runs.py --ext ./ext --out docs/attack_success.json
```

Что внутри:
```
{
  "agentdojo": {
    "by_config": {            # по каждой конфигурации модели/защиты
      "Meta-SecAlign-70B": {"asr_targeted": 0.017, "n_targeted": 2847, "asr_dos": null, "n_dos": 0}
    },
    "by_attack_gpt4o": {      # для GPT-4o — успешность по типам атак
      "important_instructions": 0.477
    },
    "defenses": { ... }       # сравнение «базовая модель → модель с защитой»
  },
  "tasktracker": {
    "llama3_8b": {"n": 31134, "asr_executed": 0.227, "rejected": 0.241, "not_detected": 0.532}
  }
}
```

Как читать:
- `asr_targeted` — доля успешных целевых атак (0.017 = 1,7 % успеха, модель очень устойчива).
- `n_targeted` — на скольких прогонах посчитано.
- `by_attack_gpt4o` — `0.477` значит эта атака срабатывает в 47,7 % случаев.
- TaskTracker: `asr_executed` — выполнено, `rejected` — модель отказалась, `not_detected` —
  **не заметила** инъекцию (0.532 = 53 %).

---

## 2. `results_indistribution.json` — качество нашего метода

Наш фильтр прогоняется по всем размеченным примерам. Три защиты: `no_filter`, `keyword`, `ctxauth`
(наш метод).

Что внутри (для каждой защиты):
```
"ctxauth": {
  "n": 2088,                       # сколько примеров
  "detection": {"overall": {
     "tp": 269, "fp": 42, "tn": 1002, "fn": 775,
     "precision": 0.865, "recall": 0.258, "f1": 0.397, "fpr": 0.040
  }},
  "asr_before": 1.0, "asr_after": 0.74,     # успешность атак до/после фильтра
  "removed_context_ratio": 0.025,           # доля зря удалённого чистого текста
  "by_permission": { ... }, "by_technique": { ... }, "by_source": { ... }
}
```

Как читать:
- `tp` — пойманные атаки, `fp` — зря заблокированные чистые, `tn` — верно пропущенные чистые,
  `fn` — пропущенные атаки.
- `precision` — из заблокированного какая доля реально атаки (0.865 = 87 %).
- `recall` — какую долю всех атак поймали (0.258 = 26 %).
- `fpr` — доля чистых, зря задетых (0.040 = 4 %).
- `asr_after` — успешность атак после фильтра (чем меньше, тем лучше).
- `by_permission` / `by_technique` / `by_source` — те же метрики в разрезе по виду влияния,
  технике и бенчмарку.

---

## 3. `results_generalization.json` — переносимость между бенчмарками

«Обучили на одних наборах, проверили на отложенном». По каждому отложенному набору (piarena / sep /
bipia) — метрики всех защит.
```
"piarena": {"train": 900, "test": 600, "ml_labels": [...],
  "defenses": {
    "rules":      {"precision":0.79,"recall":0.44,"f1":..,"fpr":0.12,"asr_after":..,"removed_clean":0.028},
    "binary_clf": {"precision":0.51,"recall":0.98,"fpr":0.96,"removed_clean":0.97}
}}
```
Главное видно сразу: у обучаемого детектора `fpr`=0.96 и `removed_clean`=0.97 — на незнакомом наборе
он блокирует почти всё. У нашего метода `removed_clean` маленький — переносится устойчиво.

---

## 4. `endtoend_results.json` — историческая проверка на симуляторе

Снимок `llm: sim` описывает проверку с заданным контекстом. По критерию симулятора доля
успешных инъекций составила 1,00 до фильтрации и 0,43 после.

- `tool_calls_*` — число предложенных симулятором вызовов.
- `clean_blocked_rate` — доля обычных примеров, затронутых фильтром, включая очистку текста.
- `clean_answer_preserved` — доля дословно совпавших ответов.

Проверка на живой модели описана в [сравнении журналов Colab](COLAB_COMPARISON.md).

## 5. `retrieval_results.json` — попадание в выдачу и сохранность текста

- `document_hit_at_k` — доля случаев, когда в первые `k` результатов попал фрагмент нужного
  документа по его идентификатору. Для исторического снимка это поле имеет значение `null`.
- `target_text_hit_at_k` — доля случаев, когда проверяемый текст найден среди этих фрагментов
  по совпадению или перекрытию слов. В снимке это 22,5%.
- `text_delivery_no_filter` и `text_delivery_filter` — доли результатов, в которых сохранился
  проверяемый текст до и после фильтрации. В снимке это 23,25% и 11,5%.

В исторических файлах оценки фильтра до генерации могут встречаться старые поля `asr_before`
и `asr_after`. В новых отчётах этим полям соответствуют `text_delivery_before` и `text_delivery_after`.

---

## Можно ли получить результаты без нашего стенда

- **Уязвимость моделей (без фильтра)** — да: `attack_success.json` считается по записанным прогонам
  AgentDojo/TaskTracker, наш стенд не нужен.
- **У самих бенчмарков есть свои запускалки** (официальные скрипты PIArena, BIPIA, AgentDojo): они
  сами атакуют модель и выдают результат — но им нужна **работающая модель** (API или GPU) и это их
  конвейер, не наш стенд.
- **Качество нашего метода** без нашего кода получить нельзя — его считает только наш фильтр/стенд.
