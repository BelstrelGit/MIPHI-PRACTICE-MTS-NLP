# Пайплайн triage-ассистента

Документ фиксирует сквозную схему: что происходит с сообщением клиента от входа до draft ответа,
где принимаются решения, какие модели нужны и чем каждая стадия измеряется.

## Схема

```
вход: сообщение клиента (+ история диалога)
  │
  ▼
[1] PREPROCESS
    triage-окно: первые 2 содержательные реплики клиента + последняя реплика агента
    редакция PII (PIN, номер, карта), нормализация
  │
  ▼
[2] NLU (multi-task)
    ├─ intent           16 классов        ┐
    ├─ sub_intent       ~60 классов       │ одна модель с несколькими головами
    ├─ sentiment        neg / neu / pos   │ или 4 отдельные
    ├─ urgency          low / med / high  │
    ├─ churn_intent     bool              ┘
    └─ NER              SERVICE, DEVICE, PERIOD, MONEY, ACCOUNT_ID, LOCATION
  │
  ▼
[3] POLICY (правила поверх выходов NLU, не модель)
    ├─ hard route: billing_dispute, service_cancellation, insurance claim → оператор
    ├─ urgency = high → приоритетная очередь / оператор
    ├─ уверенность intent < θ (0.5) → оператор
    └─ не хватает сущности (нет SERVICE/DEVICE) → уточняющий вопрос
  │
  ▼
[4] RETRIEVAL
    запрос = intent + sub_intent + SERVICE + симптом
    BM25 + dense (эмбеддинги) + RRF-слияние
    │
    ▼
[5] GATE: есть ли статья выше порога?
    ├─ нет → action=human, reason=no_article     (отказ, без выдумывания)
    └─ да  → [6]
  │
  ▼
[6] DRAFT
    LLM с жёстким контекстом: статья + факты обращения + intent/urgency
    структура: подтверждение → шаги → следующий шаг
  │
  ▼
[7] VERIFIER (groundedness)
    каждое утверждение draft проверяется на опору в статье
    ├─ неподтверждённые шаги/суммы/сроки → перегенерация или action=human, reason=ungrounded
    └─ всё подтверждено → action=auto_draft
  │
  ▼
выход: {intent, sub_intent, urgency, entities, action, article_id, draft, groundedness, reasons}
  │
  ▼
[8] FEEDBACK: логи решений → еженедельный аудит → правки статей KB и порогов
```

## Стадии: что нужно и чем мерим

| № | стадия | вход → выход | чем делаем | метрика |
|---|---|---|---|---|
| 1 | preprocess | диалог → текст окна | правила + regex | доля PII-редакции, длина окна |
| 2a | intent | текст → 16 классов | TF-IDF+SVC (baseline), затем DistilBERT/DeBERTa | **macro-F1** |
| 2b | sub_intent | текст + intent → подтип | второй классификатор, условный на intent | macro-F1 |
| 2c | sentiment | текст → 3 класса | baseline + transformer | macro-F1 |
| 2d | urgency | текст → 3 класса (+ churn) | baseline + transformer | macro-F1 |
| 2e | NER | текст → спаны | spaCy/transformers, BIO | **entity-level F1** |
| 3 | policy | выходы NLU → маршрут | правила, пороги | routing precision/recall |
| 4 | retrieval | запрос → top-k статей | BM25 + dense + гибрид | **Recall@k**, MRR |
| 5 | gate | score → да/нет | порог | доля отказов, precision отказа |
| 6 | draft | статья + факты → текст | LLM (few-shot) | human preference, длина |
| 7 | verifier | draft + статья → grounded? | NLI/LLM-проверка | **groundedness**, refusal rate |
| 8 | e2e | сообщение → финальное действие | весь пайплайн | маршрут, latency |

## Где принимаются решения (и почему это не только intent)

Маршрут — это функция от нескольких сигналов, а не от одного класса:

```
route = human, если:
    intent ∈ {billing_dispute, service_cancellation, insurance_warranty.claim}
  или urgency = high
  или max(intent_proba) < 0.5
  или retrieval.top1_score < θ_retrieval
  или verifier.groundedness < θ_ground
иначе auto_draft
```

Пороги `θ` подбираются на dev по критерию «правильный маршрут» + «доля авто-ответов».
Ground truth для маршрута берём из действий агента в корпусе: `act_escalate`, `act_transfer`,
`act_credit` — это слабая, но объективная разметка того, чем закончился диалог.

## Два уровня оценки

1. **Постадийно** — на замороженном human-gold (450 диалогов): intent, sub-intent, sentiment,
   urgency, NER, retrieval, groundedness. Это основной отчёт.
2. **Сквозной** — на 100–150 демо-диалогах: доля корректных маршрутов, доля драфтов без правок,
   число отказов, latency. Это то, что показываем на демо.

Сплиты: train/dev/test — по диалогам и шаблонным семействам, тест открывается один раз в конце.
Silver-тест (для быстрых итераций) держим отдельно от gold-теста, чтобы не подгонять пороги под финальную метрику.

## Сколько разметки и что это даёт

| вариант | train | test | человеко-часы | ожидаемый macro-F1 (intent) |
|---|---|---|---|---|
| без разметки | 0 | 300 | 0 | 0.55–0.65 (zero-shot LLM / правила) |
| экономный | 1 500 human | 450 | ~17 ч | 0.75–0.80 |
| сбалансированный (рекомендую) | 3 200 silver + аудит 400 | 450 | ~3–4 ч аудита + 150 новых | 0.75–0.82 при калибровке |
| максимальный | 3 200 human | 450 | ~35 ч | 0.85+ |

Оценки — экстраполяция с измеренного: LLM-разметка даёт 75% согласия с human-gold,
self-consistency 93–95%, правила — 66.7%. Модель, обученная на silver с 75% согласия,
унаследует эти ошибки, поэтому перед массовой разметкой рубрикатор калибруется до ≥85%.

Аудит дешевле разметки с нуля: человек не пишет метку, а подтверждает или правит мою — ~15 с на строку
вместо ~40 с. Отсюда 400 строк аудита ≈ 2 часа.
