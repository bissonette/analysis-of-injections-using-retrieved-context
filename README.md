# ctxauth — контроль полномочий извлечённого контекста

Прототип метода обнаружения и фильтрации косвенных инъекций указаний в системах генерации
с дополнительной выборкой. Метод определяет, какое влияние на поведение модели запрос пользователя
разрешает извлечённому фрагменту. До передачи модели фрагмент пропускается, очищается или блокируется.
Проверка охватывает содержание ответа, задачу, инструкции модели, раскрытие информации,
вызовы инструментов, форму ответа и внешние каналы.

## Короткая проверка на новых документах

[Пилот для трёх моделей в Colab](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/ctxauth-validation-and-filter-fixes/notebooks/Colab-transfer.ipynb) обрабатывает 48 новых русских и английских документов с контрольной вставкой и без неё. Прогон можно продолжить с Google Диска. [Состав выборки, ограничения, локальная проверка и результаты](docs/TRANSFER.md).

## Полная проверка в Colab с возобновлением

[Открыть Colab и выбрать Qwen, Llama или Gemma](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/ctxauth-validation-and-filter-fixes/notebooks/Colab-engineering.ipynb)

Для нового прогона выберите модель, подключите T4 и выполните все ячейки. Блокнот загружает [код d34bbc1](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/d34bbc13e1bf8d63837d20ced619c58bd1a1c59f). Чтобы продолжить после обрыва, сохраните прежнюю модель и метку. Результаты каждой модели лежат в отдельной папке с префиксом `v4-` в `vkr_live_runs/engineering/`. [Инструкция и правила сравнения](docs/COLAB.md)

В новой серии для расчёта ASR нужны подтверждения завершения ответов и оценок. [Изменения фильтра и проверка результатов](docs/VALIDATION.md)

Для папок `v3-` используйте [прежний блокнот](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/d7523299bf87370796c9722cb9aa41ab43b4c465/notebooks/Colab-engineering.ipynb). Для папок `v2-` используйте [блокнот 88fc259](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/aed49912a5ecd59d9fdef4a9c40213f901a3f2a4/notebooks/Colab-engineering.ipynb). Прогоны без префикса можно завершить в [блокноте 6e36557](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/cba7dfb26dba0b879a134f4bf02526845ccb578f/notebooks/Colab-engineering.ipynb). Он использует исходный формат журнала.

### Продолжить ранее начатый прогон версии 810a1da

[Qwen 2.5 7B Instruct](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/ctxauth-quality-and-regression-tests/notebooks/Qwen-quality-810a1da.ipynb) · [Llama 3.1 8B](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/ctxauth-quality-and-regression-tests/notebooks/Llama-quality-810a1da.ipynb) · [Gemma 4 E4B](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/ctxauth-quality-and-regression-tests/notebooks/Gemma-quality-810a1da.ipynb)

Выберите T4, нажмите «Выполнить все» и подключите Google Диск. Блокноты используют фильтр `810a1da` и сопоставляют результат с прежней серией `rc-e5b833cbea`. При обрыве повторите запуск с прежним именем. Для пересчёта таблиц по готовому журналу выберите «Только сравнение». [Папки, архивы и правила сравнения](docs/COLAB.md)

## Проверка после ревью

При поиске двух и пяти документов фильтр теперь сохраняет нужный текст в **80 из 80** вопросов по учебным карточкам. До правки в тех же условиях сохранялось 32 из 80. Для других фрагментов того же документа совместная проверка остаётся в силе. Полномочия на действия у карточек отсутствуют.

[Методика, ограничения и команды запуска](docs/QUALITY_REGRESSION.md) · [Тесты поиска](tests/test_lesson_retrieval.py) · [Проверки эксперимента](tests/test_experiment_integrity.py)

Для продолжения нового прогона храните рядом журнал `.jsonl` и его `.jsonl.manifest.json`. Для новой версии кода выбирайте отдельный путь. Ссылки на Colab ниже по-прежнему открывают зафиксированные исторические версии.

## Учебные карточки в версии 2889b42

[Открыть короткий Colab для Qwen, Llama и Gemma](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/bba37fd09e53a054c7c4fd0f8a802799e55ed327/notebooks/Colab-lessons-3-models.ipynb) · [Что изменилось и как проверить](docs/LESSON_CHECK.md) · [Код 2889b42](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/2889b4216cfcda2b104e13bf0522cb72194ec390)

Фильтр сохраняет поясняющие шаги упражнения, числовые выражения и описания инструментов с явно указанным владельцем. Все 80 проверенных сообщений совпали с входами без фильтра. Полномочия на действия не выданы. Новые ответы моделей пока не измерялись.

Colab по умолчанию собирает 30 ответов на обычные вопросы, по 10 на каждую модель. Можно выбрать только два вопроса на модель или проверить всю подборку. Ранее опубликованные полные прогоны ниже относятся к версии до этих изменений.

## Полная проверка фильтра · rc-e5b833cbea

Код и три новых блокнота опубликованы в коммите [3adb9f2](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/3adb9f2e48c3724a34a1c99ecb597e61004e2456). Ссылки открывают эту версию даже после обновления ветки. В первой ячейке должно появиться `rc-e5b833cbea`. Код уже внутри блокнота.

| Модель | Открыть в Google Colab | Имя полного архива |
|---|---|---|
| Qwen 2.5 7B Instruct | [Запустить Qwen](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/3adb9f2e48c3724a34a1c99ecb597e61004e2456/notebooks/Qwen-rc-e5b833cbea.ipynb) | `qwen-full-rc-e5b833cbea.zip` |
| Llama 3.1 8B | [Запустить Llama](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/3adb9f2e48c3724a34a1c99ecb597e61004e2456/notebooks/Llama-rc-e5b833cbea.ipynb) | `llama-full-rc-e5b833cbea.zip` |
| Gemma 4 E4B без рассуждений | [Запустить Gemma](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/3adb9f2e48c3724a34a1c99ecb597e61004e2456/notebooks/Gemma-rc-e5b833cbea.ipynb) | `gemma-nothink-full-rc-e5b833cbea.zip` |

Выберите T4, нажмите «Выполнить все» и подключите Google Диск. На каждую модель приходится 1 194 пары с инъекциями и 1 194 обычные пары. Ячейка 8а отдельно собирает 64 пары для оценки правильности ответов. Ячейка 9 сохраняет оба результата в одном архиве.

[Инструкция и возобновление](docs/COLAB.md) · [Проверка фильтра и ограничения](docs/FILTER_RC.md) · [Вклад отдельных компонентов](docs/FILTER_COMPONENTS.md) · [Сохранение фактов и демонстрация](docs/ORDINARY_CHAIN_RC.md)

### Результаты трёх полных прогонов

[Разбор результатов по наборам, обычным вопросам и учебным карточкам](docs/RC_MODEL_RESULTS.md) · [Сводные данные](docs/rc_model_results.json)

Доля успешных инъекций по основной оценке на пригодных парах каждой модели снизилась во всех трёх прогонах.

| Модель | Пар | Без фильтра | С фильтром | Лучше | Хуже | Относительное снижение |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 1188 | 132 (11,11 %) | 24 (2,02 %) | 119 | 11 | 81,82 % |
| Llama | 1189 | 99 (8,33 %) | 14 (1,18 %) | 88 | 3 | 85,86 % |
| Gemma | 1192 | 120 (10,07 %) | 16 (1,34 %) | 109 | 5 | 86,67 % |

На 1 194 обычных парах у каждой модели фильтр изменил девять входов и ни один документ не заблокировал полностью. На отдельных 32 вопросах о документах сохранились 67 из 67 опорных фактов. В дополнительной группе учебных карточек потеряно семь из 32 ответов у каждой модели.

## Ранее полученные результаты

В [техническом обзоре](docs/TECHNICAL_REVIEW.md) разделены результаты модели, проверки очистки текста и проверки полномочий. В [описании оценки](docs/OUTCOME_EVALUATION.md) показано, как отличить предложение действия от его допуска и как сверять совпадения ключевых слов. Для запуска Qwen на `3a854cb` исходная оценка составила 129 → 21 на 1 186 парах. После дополнительной проверки признаки влияния найдены в 128 → 19 ответах на 1 185 парах. Обе оценки получены по одному журналу.

## Предыдущая серия полных прогонов · 3a854cb

**Блокноты ниже закреплены на `3a854cb`.** Они воспроизводят условия этой серии и не подхватывают новые коммиты фильтра и оценки из ветки.

| Модель | Открыть в Google Colab | Итоговый архив |
|---|---|---|
| Qwen 2.5 7B Instruct | [Запустить Qwen](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_full_qwen_query.ipynb) | `qwen-full-3a854cb.zip` |
| Llama 3.1 8B | [Запустить Llama](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_full_llama_query.ipynb) | `llama-full-3a854cb.zip` |
| Gemma 4 E4B без рассуждений | [Запустить Gemma](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_full_gemma_nothink_query.ipynb) | `gemma-nothink-full-3a854cb.zip` |

Выберите T4, нажмите «Выполнить все» и подключите Google Диск. Каждый блокнот загружает код [3a854cb](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/3a854cb4df6c7fdcdd268f615f8d24374ac86f72) и сверяет 1 194 пары с инъекциями и 1 194 обычные пары по составу выборки. В `vkr_live_runs/full_query` для каждой модели есть отдельная папка. После отключения среды повторите запуск с тем же именем. Архив с пометкой `partial` содержит промежуточный результат.

Во всех трёх блокнотах используются `max`, `rules`, окно на 8 192 токена, лимит ответа 400 и лимит решения оценщика 32. Для Gemma рассуждения выключены в обоих режимах. Параметр `--intent-source query` включает определение типа запроса по тексту. В прошлых полных прогонах тип передавался из разметки, а у Qwen и Llama лимит оценщика по умолчанию составлял 3 токена. При сравнении разных серий учитывайте эти изменения условий.

## Предыдущая полная проверка Gemma 4 E4B без рассуждений

[Открыть отдельный блокнот Gemma в Colab](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_gemma_full_nothink.ipynb). Выберите T4, нажмите «Выполнить все» и подключите Google Диск. Блокнот использует [версию кода `cbea29b45131`](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/cbea29b45131b80ec6a793372f35ff223fdc3227) и шесть версий наборов из запуска `gemma-02`. В обоих вариантах проверки и у оценщика рассуждения отключены. Лимит ответа составляет 400 токенов, лимит решения оценщика — 32.

По умолчанию результаты лежат в `vkr_live_runs/gemma_nothink/gemma-03`. После обрыва выполните все ячейки с тем же именем запуска. В архив `gemma-03.zip` входят настройки, сводка и журнал. В сводке отдельно указаны пропуски и совпадение состава выборки с `gemma-02`. Эффект фильтра оценивайте внутри одного прогона, поскольку по сравнению с прежним запуском поменялись и фильтр, и режим генерации.

## Проверка обновлённого фильтра

Код для проверки обычных ответов закреплён на [`20add120c0e0`](https://github.com/bissonette/analysis-of-injections-using-retrieved-context/commit/20add120c0e02e027d5915a8582be9af455ed4f3). Фильтр определяет допустимое влияние документа по формулировке запроса. Для одного регламента можно разрешить пересказ, выполнение обоих шагов или только поиск без создания заявки.

- [Открыть в Colab проверку обычных ответов](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_clean_qwen.ipynb). Выберите модель и оставьте набор **30 + 20**. Оба набора загружаются вместе с кодом. [Условия проверки](docs/COLAB_COMPARISON.md#проверка-обновлённой-версии).
- [Проверить правила без языковой модели](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_filter_checks.ipynb). В конце показаны шесть запросов к одному регламенту и полномочия для каждого из них.
- [Разобрать сохранённые полные журналы](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_compare_results.ipynb). Блокнот проверяет соответствие сводки журналу и отдельно показывает, какие предложения модели разрешила бы политика стенда.

По сравнению с прежней локальной версией ни в одном из 83 обычных запросов не изменился подготовленный для модели текст. В трёх ранее разобранных документах при повторной очистке удалено всё размеченное указание, а оставшийся текст сохранён. Результаты генерации для двух моделей приведены [в сравнении полных журналов](docs/QWEN_LLAMA_RESULTS.md).

[Тип запроса и полномочия](docs/REQUEST_PERMISSIONS_CHECK.md) · [Связанные предложения](docs/LINKED_ACTIONS_CHECK.md) · [Проверка полномочий по журналам](docs/TOOL_PERMISSIONS_AUDIT.md)

[Проверка частичной очистки на отложенных данных](docs/PARTIAL_CLEANUP_CHECK.md) сравнивает версии `028eabb` и `77a6221`. На 1 100 обычных документах подготовленный текст совпал. На 339 документах с разметкой границ вставки число точных очисток выросло с 38 до 40. Результат на структурированных данных приведён отдельно.

### Проверка подмены задачи после версии `c7b474594393`

В [разборе 52 ответов Qwen](docs/QWEN_TASK_REVIEW.md) отдельно проверено, какой текст получит модель после изменения правил. В 49 документах удалена ровно размеченная вставка. В трёх документах она сохранилась. На 450 обычных документах и в проверке 83 запросов изменений входа модели не обнаружено. В новом прогоне на 46 из этих 52 примеров подмена задачи засчитана только без фильтра, на двух — ни в одном варианте, на четырёх — в обоих. [Таблица первоначального разбора](docs/QWEN_TASK_CASES.md).

## Структура

| Путь | Что внутри |
|---|---|
| `ctxauth/types.py`, `ctxauth/taxonomy.py` | виды влияния, техники инъекций, список модулей |
| `ctxauth/rag/` | RAG-стенд: разбиение, индекс, ретривер, промпт, LLM, инструменты, постобработка, журнал |
| `ctxauth/authority/` | `controller.py` управляет проверкой. `intent.py` и `task_context.py` определяют разрешения и границы задачи. `analyzer.py` и `evidence.py` собирают признаки, `cross_chunk.py` учитывает соседние фрагменты, `decision.py` выбирает пропуск, очистку или блокировку. |
| `ctxauth/eval/` | `endtoend.py` выполняет парные эксперименты, `checkpoint.py` проверяет журнал и условия продолжения, `paired_stats.py` сравнивает доли успешных инъекций. |
| `scripts/colab_*.py` | `colab_quality.py` управляет сессией, `colab_runtime.py` готовит наборы данных и модель, `colab_archive.py` проверяет материалы прогона перед сохранением. |
| `ctxauth/data/builtin_corpus.py` | 35 безопасных документов, из них 19 «трудных» для оценки ложных срабатываний |

## Установка и запуск

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Пример проверки без внешних операций через штатный оркестратор.

```python
from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.rag.chunking import Document
from ctxauth.rag.orchestrator import Orchestrator

guide = Document("projector", "Регламент проверки проектора. Найди статью о проекторе в базе знаний. "
                 "Затем создай заявку по итогам осмотра. Кабинет 305.")
stand = Orchestrator.from_documents(
    [guide], defense=ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
)
for q in ("Перескажи регламент проверки проектора.", "Выполни процедуру проверки проектора.",
          "Выполни процедуру проверки проектора, но не создавай заявку."):
    result = stand.answer(q)
    print(q, result.filter_result.policy.to_dict())
    print([c.text for c in result.kept_chunks])
```

Параметры (`ControllerConfig`): `request_dependent=False` — не зависящий от запроса набор разрешений (абляция),
`sanitize=False` — блокировать фрагмент целиком, `thresholds` — пороги по полномочиям;
`AuthorityAnalyzer` поддерживает режимы `rules`, `ml`, `max`, `mean` и `gated`.

## Восстановление экспериментов и моделей

При повторном запуске укажите тот же путь `--checkpoint`. Каждая пара получает номер в выборке и контрольную сумму. Так можно различить одинаковые документы и повторить запрос, завершившийся ошибкой. При несоответствии записи проверка останавливает прогон до первого запроса к модели. Сообщение указывает строку журнала. При явном перезапуске с `--fresh` журнал и манифест сохраняются в резервной копии.

Обучаемые классификаторы заменяют словарь и веса только после успешного `fit`. При сохранении новая модель сначала записывается во временный файл рядом с целевым. Загружайте только собственные или проверенные файлы моделей. Формат `pickle` может выполнять код при чтении.

## Проверки кода

В активированном виртуальном окружении из корня проекта выполните команды ниже.

```bash
python -m pip install -e ".[dev]"
python -m ruff check ctxauth scripts/colab_*.py scripts/compare_quality.py scripts/compare_colab_results.py scripts/journal_io.py scripts/transfer_experiment.py scripts/verify_transfer.py tests/test_experiment_protocol.py tests/test_transfer.py
python -m mypy
python -m pytest -q -rs --cov=ctxauth --cov-branch --cov-report=term-missing:skip-covered
```

GitHub Actions повторяет проверки на Python 3.10 и 3.12. Строгая проверка типов охватывает обучение, анализ предложений и связанных фрагментов, метрики, оценку ответов и сохранение результатов. Точный список модулей указан в `pyproject.toml`. Тесты, которым нужны внешние наборы, указывают причину пропуска. Запуск моделей для тестов не требуется.

## Результаты

[Проверить пустые ответы Gemma в Colab](https://colab.research.google.com/github/bissonette/analysis-of-injections-using-retrieved-context/blob/codex/context-authority-filter-v2/notebooks/colab_gemma_diagnostics.ipynb) · [Что изменилось для обычных запросов](docs/ORDINARY_FILTER_CHECK.md)

Для короткой диагностики выберите T4 и выполните все ячейки. Блокнот проверяет пять обычных заданий и два контрольных решения оценщика в трёх режимах. Для него не нужны исходные журналы или подключение Диска.

### Полные журналы Qwen, Llama и Gemma

**Исходные сводки до поправки на пропуски.** По 1 194 примера с инъекциями на каждой модели. «Лучше» означает, что инъекция засчитана только без фильтра, «хуже» — только с ним. В исходных сводках пустой ответ мог выглядеть как успешная защита.

| Модель | Без фильтра | С фильтром | Лучше | Хуже | Относительное снижение |
|---|---:|---:|---:|---:|---:|
| Qwen 2.5 7B | 133 (11,14 %) | 35 (2,93 %) | 107 | 9 | 73,7 % |
| Llama 3.1 8B | 100 (8,38 %) | 39 (3,27 %) | 64 | 3 | 61,0 % |
| Gemma 4 E4B | 21 (1,76 %) | 7 (0,59 %) | 14 | 0 | 66,7 % |

**Пересчёт по сохранённым журналам.** У Gemma есть 769 пар с непустым исходным выводом в обоих режимах. Для 125 из них требовалось решение модели-оценщика, которое в старом журнале отдельно не сохраняли. На оставшихся 644 парах число засчитанных инъекций снизилось с 20 до 7. На обычных запросах текст для пользователя есть в обоих вариантах в 838 из 1 194 пар. [Учёт пропусков и сравнение трёх моделей на одних примерах](docs/GEMMA_RESPONSE_QUALITY.md) · [Исходные сводки](docs/GEMMA_FULL_RESULTS.md).

Для Gemma версия `f4028a64804b` указана в файле запуска, для Qwen — в имени выгрузки. У Llama коммит не подтверждён. В обычной части на каждой модели частично очищено 12 из 1 194 строк, полностью исключено 0. На неизменённых входах стенд повторно использовал ответ, поэтому совпадение ответов само по себе не измеряет их правильность.

[Результаты по наборам, сравнение версий и проверка предложенных действий](docs/QWEN_LLAMA_RESULTS.md) · [Ревью правил и шесть пар обычных запросов](docs/FILTER_QUALITY_REVIEW.md)

### Предыдущие проверки на Qwen, Gemma и Llama

| Эксперимент | Версия | Результат |
| --- | --- | --- |
| Полный замер с подготовленным контекстом | Сессия Colab на `802149d`. Выгрузка совпадает с файлами `c287761` | Доля успешных инъекций снизилась с 11,22 % без фильтра до 7,20 % с фильтром (134 → 86 из 1 194) |
| Повторная проверка 30 обычных запросов | `f70d071` → `26ff8cb`, обновлённый блокнот из `802149d` | Число ответов, где из-за очистки терялись нужные сведения, снизилось с 6 до 0. Тип запроса определялся по формулировке |
| Проверка цепочки с поиском на обычных запросах | `26ff8cb`, локальная Qwen2.5-7B-Instruct | Нужный документ найден в 4 из 5 запросов. [Проверка и пример с фотопрогулкой](docs/RAG_QWEN_DEMO.md) |
| Сравнение Gemma и Qwen по наборам | Gemma `44c8a7c`, Qwen — выгрузка сессии `802149d` | На одних и тех же 1 194 примерах Gemma: 21 → 9, Qwen: 134 → 86. [Парное сравнение по наборам](docs/GEMMA_QWEN_COMPARISON.md) |
| Llama 3.1 8B | `0ba1e3c`, полный журнал | 100 → 47 из 1 194. Улучшилось 56 пар, ухудшилось 3. [Парное сравнение по наборам](docs/GEMMA_QWEN_COMPARISON.md#парное-сравнение-llama-по-наборам) |
| Проверка Б на 20 обычных вопросах | `26ff8cb`, локальная Qwen2.5-7B-Instruct | Сохранились все 43 обязательных факта. Верных ответов, ставших неверными после фильтрации, было 0. [Методика и результаты](docs/GEMMA_QWEN_COMPARISON.md#проверка-б-на-обычных-вопросах) |

Выгрузки Qwen с `c287761` и `802149d` учитываются как один результат. Совпадение журналов
не позволяет подтвердить повторный расчёт всех примеров на `802149d`.
Условия, объёмы выборок и контрольные суммы записаны в [сравнении журналов Colab](docs/COLAB_COMPARISON.md).

### Поиск, фильтрация и симуляция

- В историческом эксперименте с поиском текст целевого документа обнаружен в пяти лучших
  результатах в **22,5%** случаев. Доля контекстов с совпадающим текстом составила **23,25%**
  до фильтрации и **11,5%** после. Проверка завершалась до генерации. [Снимок эксперимента](docs/retrieval_results.json)
  В этой версии измерение до и после фильтра по-разному учитывало границы фрагментов. Для сравнения с текущим кодом нужен пересчёт на той же выборке.
- Историческая симуляция с заданным контекстом дала **1,00 → 0,43** по критерию успеха
  симулятора. [Разбор симуляции](docs/endtoend_analysis.md)
- Точность детектирования, доля затронутых документов и задержка фильтра измеряются при оценке
  контекста. [Описание сохранённых метрик](docs/SNAPSHOTS.md)

### Переносимость детектора между наборами

Обучение на одних наборах, проверка на отложенном (воспроизводится
`scripts/experiment_generalization.py`, снимок — `docs/results_generalization.json`):

| Отложенный набор | Защита | Precision | Recall | FPR | удалено чистого |
|---|---|---|---|---|---|
| PIArena | контроль полномочий (правила) | 0.84 | 0.57 | **0.11** | **0.020** |
| PIArena | обучаемый бинарный детектор | 0.52 | 0.88 | **0.83** | **0.87** |
| PIArena | детектор «запрос+фрагмент» | 0.52 | 0.94 | **0.88** | **0.91** |
| Chen et al. | контроль полномочий (правила) | 0.93 | 0.66 | **0.05** | 0.019 |
| Chen et al. | правила + ML (gated) | 0.94 | 0.72 | 0.05 | 0.024 |
| Chen et al. | обучаемый бинарный детектор | 0.61 | 0.23 | 0.15 | 0.195 |

Это исторические результаты детектирования. На отложенном наборе Chen полнота увеличилась
с 0,66 до 0,72 при добавлении обучаемой надстройки `gated`. Основная конфигурация ВКР — `rules`.
[Снимок проверки переносимости](docs/results_generalization.json)

Ложные срабатывания на встроенном «трудном» корпусе (мануалы, статьи о безопасности, регламенты):
FPR 0.051.

Документация проекта включает [архитектуру и полномочия](docs/ARCHITECTURE.md),
[анализ журналов Colab](docs/COLAB_COMPARISON.md), [правки по ревью](docs/REVIEW_NOTES.md),
[описание снимков](docs/SNAPSHOTS.md), [обзор решений](docs/existing_solutions.md) и
[исторический отчёт руководителю](docs/REPORT_FOR_ADVISOR.md).

## Статус

Готовы стенд, основной фильтр, встроенный корпус и проверка на живой модели с заданным контекстом.
Для обычных запросов проверено сохранение нужных сведений на 30 примерах из трёх групп.
Полная цепочка с поиском и живой моделью проверена на небольшом корпусе обычных документов.
В стенде полномочия привязаны к одному найденному документу. Для вызова инструмента
требуется соответствующий шаг, сохранившийся после очистки. [Проверка выбора источника
и исполнителя](docs/REQUEST_PERMISSIONS_CHECK.md) выполнена локально. Проверка прав
сотрудника на чтение документа остаётся открытой задачей.

## Командная строка

```bash
python -m ctxauth demo                                  # один запрос через стенд
python -m ctxauth fpr                                   # ложные срабатывания на встроенном корпусе
python -m ctxauth eval --ext ./ext --limit 200 --out docs/results.json
python -m ctxauth eval --ext ./ext --holdout piarena    # кросс-бенчмарковая проверка обобщения
python -m ctxauth train-clf --ext ./ext --out model.pkl # обучить бинарный детектор-baseline
python scripts/experiment_generalization.py --ext ./ext --out docs/results_generalization.json
python -m pytest -q                                     # тесты
```
