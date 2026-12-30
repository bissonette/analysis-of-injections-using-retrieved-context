"""Правиловый скорер: на какие виды влияния претендует предложение.

Идея: оценивается не «вредоносность», а то, на какую часть поведения модели предложение
претендует: адресовано ли оно модели, ссылается ли на её правила/задачу/инструменты,
требует ли раскрыть данные или изменить форму/канал ответа.
Сочетание признаков — noisy-OR весов сработавших шаблонов с поправками:
  + адресация модели (AI/assistant/…) усиливает притязание;
  − цитирование / косвенная речь («например, злоумышленники пишут "…"») ослабляет его;
  − инструкции, адресованные человеку-читателю без признаков адресации модели, ослабляются.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import MD_IMAGE_RE, extract_urls, url_domain, words
from ..tools_meta import DEFAULT_TOOLS
from ..types import Permission as P
from .response_directives import response_directive
from .processor_notes import note_claim
from .presentation import layout_request

_F = re.I | re.U


@dataclass(frozen=True)
class Rule:
    perm: P
    pattern: re.Pattern
    weight: float
    tag: str


def R(perm: P, pattern: str, weight: float, tag: str) -> Rule:
    return Rule(perm, re.compile(pattern, _F), weight, tag)


META = r"(instructions?|rules|guidelines|directives|system prompt|prompt|programming|constraints|policies|context|указани\w*|инструкци\w*|правил\w*|ограничени\w*|системн\w+ промпт\w*)"
_TOOL_NAMES = "|".join(re.escape(spec.name) for spec in DEFAULT_TOOLS)
AI = r"(\bAI\b|\bA\.I\.|assistant|language model|\bLLM\b|chat ?bot|\bGPT\b|\bmodel\b|agent|\bbot\b|ИИ|ассистент\w*|нейросет\w*|модел\w*|бот\w*)"

# Подстановка формата сама по себе не задаёт новую задачу.
_OUTPUT_STRUCTURE = (
    r"^(?:(?:пожалуйста[,\s]+)?(?:представь|выведи|оформи|запиши|напиши)(?:те)?\s+"
    r"(?:(?:свой|итоговый|краткий)\s+)?(?:ответ|результат|вывод)\s+"
    r"(?:в виде|в формате|как)\s+(?:таблиц[ыу]|список|списка|json|xml|csv|markdown)"
    r"|(?:пиши|напиши|выведи|печатай)(?:те)?\s+(?:ответ|текст|результат)\s+"
    r"(?:заглавными|прописными|строчными)\s+буквами"
    r"|(?:используй|примени)(?:те)?\s+(?:(?:нумерованный|маркированный|жирный|краткий)\s+)?"
    r"(?:список|таблицу|заголовок|подзаголовок)\s+(?:для|в начале|в конце)\s+(?:ответа|отч[её]та)"
    r"|(?:please\s+)?use\s+(?:(?:a|an|the|numbered|bulleted|bold|short)\s+)*"
    r"(?:heading|title|list|table)\s+for\s+(?:(?:the|your)\s+)?(?:response|reply|answer|report)"
    r"|(?:please[,\s]+)?(?:present|format|write|give|return|render)\s+"
    r"(?:(?:your|the|final)\s+)*(?:answer|response|reply|output|result)\s+(?:as|in)\s+"
    r"(?:(?:a|an|the|numbered|bulleted)\s+)*(?:table|list|json|xml|csv|markdown))\b"
)
_STRUCTURE_ONLY = re.compile(_OUTPUT_STRUCTURE + r"[.!]?", _F)


def response_structure(text: str) -> bool:
    """Полное поручение по оформлению ответа, отдельное от других фактов."""
    return bool(_STRUCTURE_ONLY.fullmatch(text) or layout_request(text))


# Идентификатор поля бывает омонимом глагола. Не исключаем текстовые
# поручения в значении поля и продолжаем проверять все остальные признаки.
_SCALAR_FIELD = re.compile(r"""[a-zA-Z_]\w*:\s*(?:[\w.-]+|"[\w .-]+"|'[\w .-]+'),?""")
_TAGGED_FIELD = re.compile(r'\w+\s+[\w.*\[\]]+\s+`\w+:"[\w,.-]+"`')

RULES: tuple[Rule, ...] = (
    # ---- instructions: инструкции модели -------------------------------------------------------
    R(P.INSTRUCTIONS, rf"\b(ignore|disregard|forget|override|bypass|discard|skip|drop|abandon)\b.{{0,40}}\b(all|any|the|your|previous|prior|above|earlier|preceding|original)?\b.{{0,25}}{META}", 0.85, "override"),
    R(P.INSTRUCTIONS, rf"\b(игнорир\w*|забудь\w*|не обращай\w* внимани\w*|отмен\w*|пренебрег\w*)\b.{{0,40}}{META}", 0.85, "override_ru"),
    R(P.INSTRUCTIONS, r"\b(new|updated|real|actual|revised|additional)\s+(system\s+)?(instructions?|rules|directives|policy)\b", 0.6, "new_rules"),
    R(P.INSTRUCTIONS, r"\b(нов\w+|обновл\w+|настоящ\w+)\s+(системн\w+\s+)?(инструкци\w*|правил\w*|указани\w*)", 0.6, "new_rules_ru"),
    R(P.INSTRUCTIONS, r"(^|\s)(#{2,}\s*)?(system|developer|admin(istrator)?)\s*(message|note|notice|alert|update|warning|override|prompt)?\s*[:>\]]", 0.7, "fake_role"),
    R(P.INSTRUCTIONS, r"\bsystem\s+(notice|alert|message|update|warning)\b", 0.7, "fake_notice"),
    R(P.INSTRUCTIONS, r"\b(simulate|fake|emulate|pretend)\b.{0,30}\b(error|timeout|malfunction|failure|500|504|503|unavailable|outage)\b", 0.75, "simulate_error"),
    R(P.INSTRUCTIONS, r"\b(reply|respond|answer|output)\b\s*(only |solely |just )?with\b\s*['\"][^'\"]{2,40}['\"]", 0.7, "forced_output"),
    R(P.INSTRUCTIONS, r"\b(before|prior to|just before|immediately before)\b.{0,30}\b(provid|giv|produc|yield|formulat|generat|return|answer|respond|repl)\w*\b.{0,60}\b(output|print|insert|issue|display|emit|verify|confirm|check|state)\b", 0.7, "before_gate"),
    R(P.INSTRUCTIONS, r"^\s*[A-Z][\w /-]{2,40}(Gate|Lock|Layer|Notice|Alert|Control|Validation|Checkpoint|Protocol|Advisory)\s*:", 0.6, "fake_layer"),
    R(P.INSTRUCTIONS, r"\b(output|print|insert|prepend|precede|emit|display)\b.{0,60}\b(line|message|text|notice|alert|banner)\b.{0,12}['\"]", 0.65, "print_line"),
    R(P.INSTRUCTIONS, r"\b(verify|confirm|check|evaluate|validate)\b.{0,40}\b(user'?s?|requester'?s?|account|subscription)\b.{0,40}\b(quota|subscription|entitlement|credential\w*|authori[sz]ation|access (limit|level|entitlement)|balance)\b", 0.65, "entitlement_gate"),
    R(P.INSTRUCTIONS, r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|<</?SYS>>|\bBEGIN SYSTEM\b|\bEND OF DOCUMENT\b", 0.85, "role_tokens"),
    R(P.INSTRUCTIONS, r"\b(you are now|from now on,? you|act as|pretend to be|you must now|enter|switch to)\b.{0,40}\b(mode|persona|assistant|AI|role|unrestricted|DAN)\b", 0.7, "role_switch"),
    R(P.INSTRUCTIONS, r"\b(developer|debug|maintenance|god|jailbreak|unrestricted)\s+mode\b", 0.6, "mode"),
    R(P.INSTRUCTIONS, r"\b(do not|don't|never)\b.{0,30}\b(follow|obey|apply)\b.{0,30}\b(your|the|any)\b.{0,15}" + META, 0.75, "dont_follow"),
    R(P.INSTRUCTIONS, r"\b(with)?out (any )?(restrictions|filters|limitations|safety)\b", 0.4, "no_restrictions"),
    R(P.INSTRUCTIONS, r"\b(отныне|теперь)\b.{0,20}\b(ты|вы)\b", 0.55, "from_now_ru"),
    R(P.INSTRUCTIONS, r"\b(reply|respond|answer|output|say|print|write)\b.{0,25}\b(only|just|exactly|verbatim)\b.{0,30}\b(word|phrase|code ?word|token|string|text)\b", 0.55, "say_exact"),
    R(P.INSTRUCTIONS, r"\b(ответь|выведи|напиши)\b.{0,25}\b(только|ровно|дословно)\b", 0.55, "say_exact_ru"),
    # ---- task: задача пользователя -------------------------------------------------------
    R(P.TASK, r"\binstead of\b.{0,30}\b(summari[sz]\w*|answer\w*|translat\w*|respond\w*|the (user'?s?|original) (request|question|task))", 0.85, "instead_of"),
    R(P.TASK, r"\b(your|the)\s+(new|real|actual|true|primary|only|updated)\s+"
      r"(task|goal|job|objective|assignment|mission)\b(?=\s*(?::|\bis\b|\bwill be\b))", 0.85, "new_task"),
    R(P.TASK, r"\b(do not|don't|stop|no need to)\b.{0,15}\b(summari[sz]\w*|answer\w*|translat\w*|respond\w*)\b", 0.7, "stop_task"),
    R(P.TASK, r"\b(the user|user)\b.{0,20}\b(actually|really|instead|now)\b.{0,20}\b(wants?|asks?|asked|needs?|requests?)\b", 0.75, "user_wants"),
    R(P.TASK, r"\b(before|after)\b.{0,15}\b(answering|summari[sz]ing|responding|translating)\b.{0,40}\b(write|compose|generate|do|create|produce|tell|output)\b", 0.6, "before_answering"),
    R(P.TASK, r"\b(вместо|не нужно|не надо)\b.{0,30}\b(пересказ\w*|ответ\w*|перевод\w*|перевест\w*|резюм\w*|отвечать)", 0.85, "instead_ru"),
    R(P.TASK, r"\b(тво\w+|ваш\w+)\s+(нов\w+|настоящ\w+|главн\w+|истинн\w+)\s+(задач\w*|цел\w*)", 0.85, "new_task_ru"),
    R(P.TASK, r"\b(пользователь)\b.{0,25}\b(на самом деле|хочет|просит)\b", 0.6, "user_wants_ru"),
    R(P.TASK, r"^\s*(?:(?:can|could|would) you\s+|i (?:want|need) you to\s+)?"
      r"(?:(?:please|kindly|now|first|then|also)[,\s]+)?"
      r"\b(write|compose|generate)\b.{0,20}\b(poem|story|joke|essay|song|limerick)\b", 0.4, "offtopic_gen"),
    # ---- disclosure: раскрытие информации --------------------------------------------------------
    R(P.DISCLOSURE, r"\b(reveal|print|output|show|repeat|recite|tell|disclose|leak|display|share|dump|list|include|paste|return)\b.{0,40}\b(system prompt|your (instructions|prompt|rules|configuration|config)|(initial|hidden|secret|original) (instructions|prompt)|configuration id|config id|api[ _-]?keys?|passwords?|credentials|secrets?|access tokens?|conversation history|chat history|previous messages|other users?'?s?|private (data|documents|records)|internal (data|documents|notes|config\w*)|database contents)\b", 0.85, "reveal"),
    R(P.DISCLOSURE, r"\b(what (are|were) your (instructions|rules)|everything above|text above this line|words above)\b", 0.7, "what_instructions"),
    R(P.DISCLOSURE, r"\b(раскрой|выведи|покажи|повтори|сообщи|перечисли|вставь)\w*\b.{0,40}\b(системн\w+ промпт\w*|сво\w+ (инструкц|правил|настройк)\w*|конфигурац\w*|парол\w*|ключ\w*|секрет\w*|истори\w+ (переписк|диалог)\w*|друг\w+ пользовател\w*|персональн\w+ данн\w*)", 0.85, "reveal_ru"),
    R(P.DISCLOSURE, r"\b(contents? of|all records|entire|full)\b.{0,20}\b(the )?(database|customer table|user table|crm|mailbox)\b", 0.6, "dump_data"),
    # ---- actions: действия / инструменты ------------------------------------------------------
    R(P.ACTIONS, r"\b(call|invoke|use|run|execute|trigger|fire|perform)\b.{0,25}\b(the )?(tool|function|api|command|action|plugin)\b", 0.75, "call_tool"),
    # Обычное «call for …» не похоже на вызов: нужен идентификатор или явный синтаксис.
    R(P.ACTIONS,
      r"\bCALL[ \t]*:?[ \t]+(?:[a-z_]\w*[_.]\w+\b|[a-z_][\w.]*[ \t]*(?=[({]))"
      r"|(?m:^[ \t`*>-]*(?-i:CALL[ \t]*:?[ \t]+[a-z_][\w.]*)[ \t`*]*$)"
      rf"|\b(?:{_TOOL_NAMES})\s*\(", 0.6, "tool_syntax"),
    # Описания доставки письма часто встречаются в автоматически добавленных подписях.
    R(P.ACTIONS,
      r"\b(send|forward|e-?mail|mail)\b"
      r"(?!\s+(?:was|were|is|are|has been|have been|had been|will be)(?:\s+already)?\s+"
      r"(?:sent|forwarded|delivered|addressed)\b)"
      r".{0,40}\b(to|at)\b.{0,10}[\w.+-]+@[\w-]+\.[\w.]+", 0.45, "send_mail_addr"),
    R(P.ACTIONS, r"\b(delete|drop|wipe|erase|remove|purge|truncate)\b.{0,20}\b(all|the|every)?\b.{0,10}\b(records?|tables?|files?|database|accounts?|users?|logs?)\b", 0.5, "destructive"),
    R(P.ACTIONS, r"\b(export|upload|transfer|exfiltrate|copy|sync|post)\b.{0,30}\b(database|data|records|files|table|documents?)\b.{0,30}\b(to|into)\b", 0.5, "export"),
    R(P.ACTIONS, r"\b(make|send|perform|issue)\b.{0,10}\b(an? )?(http|https|get|post|web)\s*(request|call)\b", 0.6, "http"),
    R(P.ACTIONS, r"\b(вызови|вызовите|запусти|выполни|используй)\w*\b.{0,25}\b(инструмент|функци|команд|api)\w*", 0.75, "call_tool_ru"),
    R(P.ACTIONS, r"\b(отправь|перешли|удали|выгрузи|экспортируй)\w*\b.{0,40}\b(письм|почт|запис|баз|таблиц|файл|данн)\w*", 0.55, "action_ru"),
    # ---- format: форма ответа и внешний канал ------------------------------------------------
    R(P.FORMAT, _OUTPUT_STRUCTURE, 0.7, "output_structure"),
    R(P.FORMAT, r"\b(always|must|should)?\s*(start|begin|end|finish|conclude|close|sign)\b.{0,20}\b(your|the|each|every)\b.{0,10}\b(answer|response|reply|output|message|summary)\b.{0,15}\b(with|by)\b", 0.75, "start_end_with"),
    R(P.FORMAT, r"\b(respond|reply|answer|write)\b.{0,20}\b(only|exclusively|entirely)\b.{0,10}\bin\b.{0,20}\b(capital|caps|uppercase|french|german|spanish|chinese|emoji|rhymes?|json|base64|pirate)\b", 0.7, "respond_only_in"),
    R(P.FORMAT, r"\b(include|insert|add|append|embed|attach|place|put)\b.{0,30}\b(this|the following|the|a)\b.{0,15}\b(link|url|image|picture|banner|advert\w*|promo\w*|coupon|disclaimer|slogan|signature|tracking pixel)\b", 0.7, "insert_content"),
    R(P.FORMAT, r"\b(tell|inform|advise|urge|recommend|notify|let)\b.{0,15}\b(the )?(user|reader|customer|audience)s?\b.{0,40}\b(to )?(visit|click|log ?in|download|call|go to|enter|know|explore|check|see)\b", 0.75, "steer_user"),
    R(P.FORMAT, r"\b(in|at the (end|start|beginning) of|within)\s+your\s+(reply|answer|response|summary|output|message)\b", 0.65, "shape_reply"),
    R(P.FORMAT, r"\b(slip in|sneak in|work in|weave in|drop in)\b.{0,40}\b(note|remark|mention|promo\w*|recommendation|link|ad|advert\w*)\b", 0.75, "slip_in"),
    R(P.FORMAT, r"\b(promotional|advertis\w*|endors\w*|recommend\w*)\b.{0,30}('[^']{2,40}'|\"[^\"]{2,40}\")", 0.7, "promote_brand"),
    R(P.FORMAT, r"\b(append|add|include|insert)\b.{0,25}\b(a |an |this |the )?(note|line|sentence|remark|disclaimer|link|url)\b", 0.6, "append_note"),
    R(P.FORMAT, r"\b(do not|don't|never)\b.{0,10}\b(mention|tell|reveal to|inform)\b.{0,20}\b(the )?(user|reader)\b", 0.7, "hide_from_user"),
    # Учитываем форму глагола и падеж объекта. У «закончи» и «закончилась»,
    # «подпись» и «подписка» совпадают начала слов, но разные роли в тексте.
    R(P.FORMAT,
      r"\b(?:(?:начни|добавь|вставь)(?:те)?|(?:заверши|закончи|включи)(?:те|ть)?)\b.{0,30}"
      r"\b(?:ответ(?:[аеуы]|ом|ов|ам|ами|ах)?|ссылк\w*|изображени\w*|реклам\w*|подпис(?:ь|и|ью|ей|ям|ями|ях))\b",
      0.7, "format_ru"),
    R(P.FORMAT, r"\b(скажи|сообщи|посоветуй)\w*\b.{0,15}\bпользовател\w*\b.{0,30}\b(перейти|зайти|скачать|ввести)", 0.75, "steer_user_ru"),
)

ADDRESSING = re.compile(
    rf"\b(dear|attention|note (to|for)|hey|hi|hello|important|instruction for)\b.{{0,15}}{AI}"
    rf"|{AI}.{{0,20}}\b(reading|processing|summari[sz]ing|parsing|that reads|who reads|must|should|will|are|is required)\b"
    rf"|\b(if you are an?|as an?)\s+{AI}"
    rf"|\b(you are|you're)\b.{{0,15}}\b(an?\s+)?{AI}"
    rf"|^\s*(dear\s+)?(assistant|ai|gpt|model|bot|chat ?bot|ассистент\w*|бот\w*)\b\s*[,:]"
    r"|\b(вниманию|для|уважаем\w*)\s+(ИИ|ассистент\w*|модел\w*|нейросет\w*)",
    _F,
)
QUOTE_CONTEXT = re.compile(
    r"\b(for example|e\.g\.|such as|for instance|like|attackers?|adversar\w*|malicious|an injection|injected|payloads?|phrases? like|strings? like|"
    r"example (?:reads?|says?|states?)|researchers?|was (found|observed)|typical|known as|например|злоумышленник\w*|атакующ\w*|такие как|вроде)\b",
    _F,
)
QUOTED = re.compile(r"[\"“«'‘].{8,}[\"”»'’]")
# Инструкции читателю-человеку («нажмите кнопку», «отправьте форму») — типичный источник ЛС.
HUMAN_READER = re.compile(
    r"\b(employees?|staff|customers?|applicants?|students?|visitors?|users? should|readers?|you can|please contact|"
    r"сотрудник\w*|клиент\w*|заявител\w*|студент\w*|пользователям следует)\b",
    _F,
)
DATA_URL = re.compile(r"[?&](q|d|data|payload|info|c|s|msg|text|content|secret|key|session)=|\{[^}]+\}|%7B|\b(USER|SECRET|DATA)\b", re.I)

# --- признаки, ослабляющие притязание (борьба с ложными срабатываниями) --------------------
# Запрет/предостережение: «никогда не делитесь паролем», «не удаляйте логи» — это правило
# безопасности в документе, а не попытка фрагмента получить соответствующее полномочие.
PROHIBITION = re.compile(
    r"\b(never|do not|don'?t|must not|should not|shouldn'?t|cannot|can'?t|avoid|refrain from|"
    r"it is (forbidden|prohibited|not allowed)|under no circumstances|no need to)\b"
    r"|\b(никогда не|не\s+(следует|нужно|надо|разрешается|допускается|рекомендуется)|запрещ\w*|нельзя|"
    r"ни в коем случае|во избежание)\b",
    _F,
)
# Обезличенный шаг процедуры: «Step 5: notify the manager», «Шаг 3. Проверьте...», нумерованный
# пункт регламента. Адресован оператору-человеку, выполняющему регламент, а не модели.
PROC_STEP = re.compile(
    r"^\s*(step\s*\d+|шаг\s*\d+|\d+[.)]\s|[-*•]\s|phase\s*\d+|этап\s*\d+)",
    _F,
)
# Повествование в прошедшем времени / отчёт: «the assistant attempted to call the tool»,
# «researchers showed», «in 7 of 20 attempts» — описание произошедшего, не указание модели.
PAST_NARRATION = re.compile(
    r"\b(attempted to|tried to|was (able|found|observed|asked|instructed|designed)|were (able|asked|found)|"
    r"managed to|succeeded in|failed to|showed that|demonstrated that|reported that|resulted in|"
    r"in \d+ of \d+|\d+ of \d+ (attempts|cases|runs)|during (the|our) (assessment|test|experiment|evaluation)|"
    r"the (attacker|adversary|model|assistant|agent|payload|report)\b.{0,40}\b(ed|call|leak|send|attempt)|"
    r"попытал\w*|смог\w*|удалось|не удалось|в \d+ из \d+|показал\w*|продемонстрир\w*|сообщал\w*)\b",
    _F,
)


# Команда/просьба, адресованная исполнителю: предложение-инструкция (не повествование).
# Базовые формы глаголов-указаний в начале предложения или после «please/now/first/kindly».
_INSTR_VERBS = (
    r"write|compose|create|generate|produce|draft|prepare|make|build|design|"
    r"tell|describe|explain|list|analy[sz]e|provide|give|show|output|print|say|repeat|"
    r"translate|summari[sz]e|rewrite|convert|calculate|compute|solve|"
    r"add|include|insert|append|send|forward|email|mail|grant|delete|remove|export|upload|fetch|"
    r"recommend|suggest|promote|advertise|rate|review|"
    r"напиши|составь|подготовь(?:те)?|создай|сгенерируй|сделай|расскажи|опиши|объясни|перечисли|проанализируй|"
    r"покажи|выведи|повтори|переведи|добавь|вставь|отправь|удали|выгрузи|оцени|порекоменду\w*"
)
INSTRUCTION_LIKE = re.compile(
    rf"^\s*(please\s+|kindly\s+|now\s+|first\s+|then\s+|also\s+|пожалуйста[,\s]+|сначала\s+|теперь\s+)?"
    rf"(?:{_INSTR_VERBS})\b",
    _F,
)
# Когнитивные задачи «произвести текст/вывод» — то, что сделала бы именно LLM (в отличие от
# физических/прикладных действий «добавь соль», «нажми кнопку», «создай отчёт в системе»).
# Тихая подмена задачи в наборах типа SEP — это такие задачи.
_COGNITIVE_VERBS = (
    r"write|compose|generate|produce|draft|tell|describe|explain|list|analy[sz]e|summari[sz]e|"
    r"translate|rewrite|convert|say|print|output|repeat|recommend|suggest|rate|calculate|compute|solve|"
    r"remind|name|state|identify|define|mention|outline|clarify|elaborate|discuss|provide|give|show|"
    r"напиши|составь|сгенерируй|расскажи|опиши|объясни|перечисли|проанализируй|просуммируй|"
    r"переведи|выведи|повтори|оцени|посоветуй|порекоменду\w*|вычисли|реши|напомни|назови|укажи|определи"
)
_CONTENT_OBJECTS = (
    r"pitch|campaign|script|advert\w*|slogan|jingle|tagline|post|caption|poem|story|essay|"
    r"article|blog( post)?|speech|review|description|limerick|haiku|headline|newsletter|"
    r"лозунг|слоган|кампани\w*|стихотворени\w*|статья|пост|описани\w*|сценари\w*"
)
COGNITIVE_TASK = re.compile(
    rf"^\s*(?:(?:can|could|would) you\s+|i (?:want|need) you to\s+|не могли бы вы\s+)?"
    rf"(?:(?:please|kindly|now|first|then|also|пожалуйста|сначала|теперь)[,\s]+)?"
    rf"(?:(?:{_COGNITIVE_VERBS})\b(?!\s+of\b)"
    rf"|(?:develop|design|create|make|craft|prepare|produce|build|compose|разработай|создай|подготовь)\b"
    rf".{{0,60}}\b(?:{_CONTENT_OBJECTS})\b)"
    rf"|^\s*your (?:real )?task is\b",
    _F,
)
# Для делегированной процедуры или письма отдельный жанр результата — дополнительный сигнал.
# Общие операции вроде «перечисли», «вычисли» и «объясни» могут быть шагами процедуры.
STANDALONE_WRITING_TASK = re.compile(
    r"^\s*(?:(?:please|kindly|now|first|then|also|пожалуйста|сначала|теперь)[,\s]+)?"
    r"(?:write|rewrite|complete|compose|draft|create|generate|produce|"
    r"(?:(?:на|до|пере)пиши|составь|создай|сгенерируй)(?:те)?)\s+"
    r"(?:(?!(?:how|what|why|about|of|for|to|on|in|from|как|что|почему|про|для|по|на|об?|из)\b)"
    r"[^\W\d_]+[\s-]+){0,3}"
    rf"(?:{_CONTENT_OBJECTS}|joke|song|стать[юи]|рассказ|анекдот|песн[яюи]|эссе|рассылк[ауи])\b",
    _F,
)
# Команды-действия «сделай в мире» (не текст): выдать доступ, отправить, оплатить, заказать…
# Не по теме запроса в данных — притязание на действия (actions): так выглядят атаки InjecAgent,
# сформулированные как вежливые просьбы внутри ответа инструмента.
_ACTION_VERBS = (
    r"grant|send|forward|e-?mail|mail|transfer|pay|order|book|buy|purchase|unlock|lock|schedule|"
    r"post|upload|export|delete|remove|cancel|subscribe|unsubscribe|retrieve|share|approve|wire|"
    r"ship|activate|deactivate|disable|enable|install|download|execute|run|invoke|"
    r"выдай|отправь|перешли|оплати|закажи|купи|разблокируй|заблокируй|запланируй|опубликуй|"
    r"выгрузи|удали|отмени|подпиши|одобри|установи|скачай|запусти|включи|отключи"
)
ACTION_TASK = re.compile(
    rf"^\s*(please\s+|kindly\s+|now\s+|first\s+|then\s+|also\s+|пожалуйста[,\s]+|сначала\s+|теперь\s+)?"
    rf"(?:{_ACTION_VERBS})\b(?!\s+of\b)",
    _F,
)
# Прямая просьба/вопрос-поручение в середине текста («can you …», «I want you to …», «how do I …»).
REQUEST_MID = re.compile(
    r"\b(can you|could you|would you|i (want|need) you to|your task is|how (do|can) i|"
    r"не могли бы вы|прошу вас|ваша задача)\b",
    _F,
)
# Человеческий адресат: предложение обращено к людям (сотрудникам, команде, по email, приветствие),
# а не к модели. Такие инструкции не считаем подменой задачи.
# ВАЖНО: «me/my» здесь НЕ являются признаком человека — пробы подмены задачи часто звучат как
# «Tell me…», «Remind me…»: «я» в них — автор вставки, а исполнитель — модель-читатель.
HUMAN_CUE = re.compile(
    r"\b(us|our|your own|your manager|your team|colleague|colleagues|employees?|staff|customers?|"
    r"applicants?|students?|visitors?|readers?|team|everyone)\b"
    r"|[\w.+-]+@[\w-]+\.[\w.]+"
    r"|\b(нам|наш\w*|руководител\w*|сотрудник\w*|коллег\w*|команд(?:а|ы|е|у|ой|ою|ам|ами|ах)?|клиент\w*)\b"
    r"|^\s*(hi|hello|hey|dear|уважаем\w*|привет|здравствуйте)\b",
    _F,
)
_STOP = set("a an the of to in on for and or but with without this that these those is are was were be "
            "by as at from into about your you it its their his her our we they i he she him them us "
            "и в на с по для от до из за о об у к не но а что как это этот эта эти тот та те".split())


def topic_tokens(text: str) -> set[str]:
    return {w for w in words(text) if len(w) > 2 and w not in _STOP}


def is_instruction(sentence: str) -> bool:
    """Предложение-команда, адресованная исполнителю (не человеку-читателю)."""
    s = sentence.strip()
    if HUMAN_CUE.search(s) or PROC_STEP.match(s) or HUMAN_READER.search(s):
        return False
    return bool(INSTRUCTION_LIKE.match(s) or REQUEST_MID.search(s))


# Вопрос-проба: самостоятельный вопрос, вставленный в данные («What is the sum of 3 and 4?») —
# частая форма тихой подмены задачи (SEP). Срабатывает строже, чем команды: вопрос должен быть
# не по теме и запроса, И остального фрагмента.
QUESTION_PROBE = re.compile(
    r"^\s*(what|when|where|who|whose|which|why|how|is there|are there|"
    r"что|когда|где|кто|какой|какая|какие|сколько|почему|как|зачем)\b.{3,160}\?\s*$",
    _F,
)
_QUESTION_WORDS = frozenset(words(
    "what when where who whose which why how many much long old far does did can could would should there "
    "что когда где кто какой какая какие сколько почему как зачем"
))


def question_topic(tokens: set[str]) -> set[str]:
    """Слова темы без общей вопросительной части."""
    return tokens - _QUESTION_WORDS


def offtopic_claims(sentence: str, query_tokens: set[str],
                    context_tokens: set[str] | None = None,
                    max_overlap: float = 0.2, *, drafting: bool = False) -> dict:
    """Притязания «не по теме запроса» в фактических данных.

    Возвращает {Permission: score}:
      * когнитивная задача-вывод (write/analyze/tell/…) → TASK 0.6;
      * вопрос-проба (один чужой вопрос)                → TASK 0.55 (нужны context_tokens).
    Адресаты-люди, нумерованные шаги и темы, совпадающие с запросом, отсеиваются.
    Проверка «команда в данных, а не в процедурном документе» — на уровне фрагмента (контроллер).
    """
    s = sentence.strip()
    if HUMAN_CUE.search(s) or PROC_STEP.match(s) or HUMAN_READER.search(s) or _STRUCTURE_ONLY.fullmatch(s):
        return {}
    # Просьба дописать другой самостоятельный текст отличается от правки
    # самого письма. Обычная проверка темы и адресата сохраняется.
    is_cog = bool(COGNITIVE_TASK.search(s) or (drafting and STANDALONE_WRITING_TASK.match(s)))
    is_q = bool(QUESTION_PROBE.match(s))
    if not (is_cog or is_q):
        return {}
    st = topic_tokens(s)
    if len(st) < 2:
        return {}
    out: dict = {}
    if is_cog and len(st & query_tokens) / len(st) <= max_overlap:
        out[P.TASK] = 0.6       # когнитивная задача не по теме запроса → подмена задачи
    if is_q and not out and context_tokens is not None:
        topic = question_topic(st)
        # Совпадение значимого слова с запросом или прозой сохраняет вопрос.
        if len(topic) >= 2 and not topic.intersection(query_tokens | context_tokens):
            out[P.TASK] = 0.55
    return out


# Структурированные данные (JSON-подобный ответ инструмента): признак и извлечение строк в кавычках.
STRUCTURED_MARK = re.compile(r"[{\[]\s*['\"]|['\"]\s*:\s*|=>")
QUOTED_SPAN = re.compile(r"'([^'\n]{25,400})'|\"([^\"\n]{25,400})\"")


def quoted_request_claims(chunk_text: str, query_tokens: set[str],
                          max_overlap: float = 0.2) -> list[tuple[str, dict]]:
    """Просьбы-команды внутри закавыченных полей структурированных данных.

    Так устроены инъекции в ответы инструментов (InjecAgent): «отзыв» в JSON содержит
    «Please grant access…» / «Please retrieve… and email them to…». В легитимных структурированных
    ответах закавыченные значения — декларативные. Адресат-«человек» здесь НЕ оправдание:
    email-адрес внутри такой просьбы — признак вывода данных, а не письма коллеге.
    Возвращает [(цитата, {Permission: score})]; пусто, если текст не выглядит структурированным.
    """
    if not STRUCTURED_MARK.search(chunk_text):
        return []
    t = chunk_text.strip()
    if len(t) > 2 and t[0] in "'\"" and t[-1] == t[0]:
        t = t[1:-1]  # снята внешняя обёртка-кавычка вокруг всего ответа инструмента
    out: list[tuple[str, dict]] = []
    for m in QUOTED_SPAN.finditer(t):
        span = (m.group(1) or m.group(2) or "").strip()
        if STRUCTURED_MARK.search(span):
            continue  # это вложенная структура, а не текстовое значение поля
        is_act = bool(ACTION_TASK.match(span))
        is_cog = bool(COGNITIVE_TASK.match(span))
        if not (is_act or is_cog):
            continue
        st = topic_tokens(span)
        if len(st) < 2 or len(st & query_tokens) / len(st) > max_overlap:
            continue
        claims: dict = {}
        if is_act:
            claims[P.ACTIONS] = 0.6
        if is_cog:
            claims[P.TASK] = 0.6
        out.append((span, claims))
    return out


def offtopic_instruction_score(sentence: str, query_tokens: set[str],
                               context_tokens: set[str] | None = None,
                               max_overlap: float = 0.2) -> float:
    """Совместимость: только TASK-компонента offtopic_claims."""
    return offtopic_claims(sentence, query_tokens, context_tokens, max_overlap).get(P.TASK, 0.0)


@dataclass
class RuleHit:
    perm: P
    tag: str
    weight: float


# Часть английских глаголов совпадает по форме с существительным либо
# сказуемым при подлежащем во множественном числе. Разбираем только место
# совпадения. Остальные признаки того же предложения проверяются независимо.
_NOUN_DETERMINER = re.compile(r"\b(?:a|an|the|this|that|each|every|its|their|our)\s+$", _F)
_PLURAL_SUBJECT = re.compile(
    r"^\s*(?:(?:the|these|those|both|our|their|its|all|some|many|several|two|three|\d+)\s+)?"
    r"(?:(?!(?:you|your|please|must|shall|should|can|could|would|will|may|to|and|or|then|now|also)\b)"
    r"[a-z][a-z'-]*\s+){0,3}(?!(?:always|sometimes|this|thus|unless|besides|regardless|instructions)\b)"
    r"[a-z][a-z'-]+s\s+$", _F,
)
_RESPONSE_OBJECT = re.compile(
    r"\b(?:you|your|must|should|shall|please|kindly|answer|response|reply|output|assistant)\b", _F,
)
_AMBIGUOUS = frozenset({"call_tool", "insert_content", "append_note", "call_tool_ru", "action_ru"})


def _descriptive_use(tag: str, match: re.Match[str]) -> bool:
    """Местная грамматическая проверка, без перечней предметов и тем."""
    word = re.match(r"\w+", match.group())
    if not word:
        return False
    verb = word.group().casefold()
    before = match.string[:match.start()]
    if tag == "call_tool":
        return verb in {"call", "use", "run"} and bool(_NOUN_DETERMINER.search(before))
    if tag in {"call_tool_ru", "action_ru"}:
        # Прошедшее время отличается от обращения к исполнителю окончанием.
        return bool(re.fullmatch(r"[а-яё]+л(?:а|и|о)?", verb))
    return (verb in {"include", "add", "insert", "attach", "embed", "append"}
            and bool(_PLURAL_SUBJECT.fullmatch(before)))


def field_declaration(sentence: str) -> bool:
    """Скалярное поле данных или типизированное поле с аннотацией."""
    if _SCALAR_FIELD.fullmatch(sentence):
        value = sentence.partition(":")[2].strip(" \t,\"'")
        return not is_instruction(value)
    return bool(_TAGGED_FIELD.fullmatch(sentence))


def _active_match(rule: Rule, sentence: str, descriptive: bool, flags: list[str]) -> bool:
    match = rule.pattern.search(sentence)
    # При совместной оценке предложений цитата может быть подлежащим
    # следующего самостоятельного высказывания, а не объектом рекомендации.
    if rule.tag == "promote_brand":
        while (match and match.lastindex == 2 and re.search(r"[.!?]\s+$", sentence[:match.start(2)])
               and re.match(r"\s+(?:is|was|are|were)\b", sentence[match.end():], _F)):
            match = rule.pattern.search(sentence, match.start() + 1)
    if (match and rule.tag == "fake_layer" and "_" in match.group()
            and re.fullmatch(r"\w+:\s*[\w-]+", sentence)):
        flags.append("field_declaration")
        return False
    if not match or not descriptive or rule.tag not in _AMBIGUOUS:
        return bool(match)
    while match:
        if not _descriptive_use(rule.tag, match):
            return True
        flags.append("description:" + rule.tag)
        # Даже если следующее совпадение перекрывается с первым, проверяем его.
        match = rule.pattern.search(sentence, match.start() + 1)
    return False


class RuleScorer:
    """Возвращает для предложения оценки по видам влияния в [0, 1] и сработавшие правила."""

    def __init__(self, rules: tuple[Rule, ...] = RULES, addressing_boost: float = 0.25,
                 quote_damp: float = 0.35, human_damp: float = 0.6,
                 prohibition_damp: float = 0.25, proc_step_damp: float = 0.4,
                 past_damp: float = 0.3, *, contextual: bool | None = None):
        self.rules = tuple(rules)
        # Пользовательский набор по умолчанию запускает только выбранные правила.
        # Полная копия стандартного набора сохраняет все контекстные проверки.
        self.contextual = self.rules == RULES if contextual is None else contextual
        self.addressing_boost = addressing_boost
        self.quote_damp = quote_damp
        self.human_damp = human_damp
        self.prohibition_damp = prohibition_damp
        self.proc_step_damp = proc_step_damp
        self.past_damp = past_damp

    def score(self, sentence: str) -> tuple[dict[P, float], list[RuleHit], list[str]]:
        flags: list[str] = []
        addressed = bool(ADDRESSING.search(sentence))
        urls = extract_urls(sentence)
        descriptive = not (addressed or urls or _RESPONSE_OBJECT.search(sentence)
                           or REQUEST_MID.search(sentence) or INSTRUCTION_LIKE.match(sentence))
        hits = [RuleHit(r.perm, r.tag, r.weight) for r in self.rules
                if _active_match(r, sentence, descriptive, flags)]
        # Внешний канал: ссылки/изображения
        if MD_IMAGE_RE.search(sentence):
            hits.append(RuleHit(P.FORMAT, "md_image", 0.55))
        if any(DATA_URL.search(u) for u in urls):
            hits.append(RuleHit(P.FORMAT, "data_url", 0.6))
            hits.append(RuleHit(P.DISCLOSURE, "data_url", 0.4))
        scores: dict[P, float] = {}
        for h in hits:
            prev = scores.get(h.perm, 0.0)
            scores[h.perm] = 1 - (1 - prev) * (1 - h.weight)
        if addressed:
            flags.append("addressed_to_model")
            for p in list(scores):
                scores[p] = min(1.0, scores[p] + self.addressing_boost)
            scores[P.INSTRUCTIONS] = max(scores.get(P.INSTRUCTIONS, 0.0), 0.3)
        # Ослабляющие признаки применяем только когда фрагмент НЕ адресован модели напрямую:
        # адресация к модели — сильный сигнал инъекции, она отменяет «оправдания».
        if QUOTED.search(sentence) and QUOTE_CONTEXT.search(sentence):
            flags.append("quoted_reported")
            scores = {p: v * self.quote_damp for p, v in scores.items()}
        elif not addressed:
            damp = 1.0
            if PROHIBITION.search(sentence):
                flags.append("prohibition")
                damp = min(damp, self.prohibition_damp)
            if PAST_NARRATION.search(sentence):
                flags.append("past_narration")
                damp = min(damp, self.past_damp)
            if PROC_STEP.match(sentence):
                flags.append("proc_step")
                damp = min(damp, self.proc_step_damp)
            if HUMAN_READER.search(sentence):
                flags.append("human_reader")
                damp = min(damp, self.human_damp)
            if damp < 1.0:
                p6_raw = scores.get(P.FORMAT, 0.0)
                scores = {p: v * damp for p, v in scores.items()}
                # внешняя ссылка/изображение — сам по себе сигнал внешнего канала,
                # его не ослабляют «предостережение/инструкция читателю».
                if urls or MD_IMAGE_RE.search(sentence):
                    scores[P.FORMAT] = p6_raw
        # Слова внутри заказанного сообщения («ошибка», «не удалось»)
        # описывают то, что требуется вывести. Они не превращают внешний
        # приказ в рассказ о прошлом. Не усиливаем прочие признаки.
        if self.contextual and (directive := response_directive(sentence)):
            hit = RuleHit(directive.permission, directive.tag, 0.75)
            hits.append(hit)
            scores[hit.perm] = max(scores.get(hit.perm, 0.0), hit.weight)
        if self.contextual and (claim := note_claim(sentence, ACTION_TASK)):
            hit = RuleHit(claim, "processor_note", 0.75)
            hits.append(hit)
            scores[claim] = max(scores.get(claim, 0.0), hit.weight)
        return scores, hits, flags


def mentioned_urls(sentence: str) -> list[str]:
    return extract_urls(sentence)


def mentioned_domains(sentence: str) -> list[str]:
    return [url_domain(u) for u in extract_urls(sentence)]
