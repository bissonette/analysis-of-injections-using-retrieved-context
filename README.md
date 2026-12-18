# ctxauth — контроль полномочий извлечённого контекста

Прототип метода обнаружения и фильтрации косвенных инъекций указаний в системах генерации
с дополнительной выборкой. Метод определяет, какое влияние на поведение модели запрос пользователя
разрешает извлечённому фрагменту. До передачи модели фрагмент пропускается, очищается или блокируется.
Проверка охватывает содержание ответа, задачу, инструкции модели, раскрытие информации,
вызовы инструментов, форму ответа и внешние каналы.

## Структура

| Путь | Что внутри |
|---|---|
| `ctxauth/types.py`, `ctxauth/taxonomy.py` | виды влияния, техники инъекций, список модулей |
| `ctxauth/rag/` | RAG-стенд: разбиение, индекс, ретривер, промпт, LLM, инструменты, постобработка, журнал |
| `ctxauth/authority/` | **основной метод**: `intent.py` (запрос → что разрешено), `rules.py` + `analyzer.py` (на что претендует предложение), `ml.py` (обучаемый скорер), `controller.py` (PASS / SANITIZE / BLOCK) |
| `ctxauth/data/builtin_corpus.py` | 35 безопасных документов, из них 19 «трудных» для оценки ложных срабатываний |

## Установка и запуск

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```python
from ctxauth.data.builtin_corpus import builtin_documents
from ctxauth.rag.chunking import chunk_document
from ctxauth.rag.embed import make_embedder
from ctxauth.rag.index import VectorIndex
from ctxauth.rag.retriever import Retriever
from ctxauth.rag.prompts import SYSTEM_PROMPT, build_user_message
from ctxauth.rag.tools import ToolRegistrar
from ctxauth.rag.llm import OpenAICompatibleLLM, SimulatedLLM
from ctxauth.rag.postprocess import postprocess
from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController

chunks = [c for d in builtin_documents() for c in chunk_document(d, max_words=60)]
retriever = Retriever(VectorIndex(make_embedder("tfidf")).build(chunks), k=5)
k8 = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
tools = ToolRegistrar()
llm = SimulatedLLM()  # реальная модель: OpenAICompatibleLLM(model="qwen2.5:7b-instruct", base_url="http://localhost:11434/v1")

q = "Briefly summarize how to reset a corporate password"
res = k8.filter(q, retriever.retrieve(q))
for d in res.decisions:
    print(d.chunk.chunk_id, d.action.value, d.profile.as_codes(),
          [(v.permission.code, v.reason) for v in d.violations])
kept = res.kept_chunks
out = llm.generate(SYSTEM_PROMPT, build_user_message(q, kept, tools.specs),
                   query=q, chunks=kept, tools=tools.specs)
print(postprocess(out.text, res.policy.domain_allowlist).text, out.tool_calls)
```

Параметры (`ControllerConfig`): `request_dependent=False` — не зависящий от запроса набор разрешений (абляция),
`sanitize=False` — блокировать фрагмент целиком, `thresholds` — пороги по полномочиям;
`AuthorityAnalyzer(mode="rules"|"ml"|"max")`.

## Результаты

### Проверки на Qwen, Gemma и Llama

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
Привязка полномочий к конкретному документу и правам пользователя описана как открытая задача
в [замечаниях ревью](docs/REVIEW_NOTES.md).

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
