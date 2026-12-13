# Гайд разметки v4

Версия v3 плюс четыре правила, которые появились после ручной проверки 50 строк добора. Всё остальное — как в `rubric_v3.md`.

## 1. Информация vs инцидент

Если клиент **только узнаёт условия, сравнивает или приценивается** — это не технический класс и не фрод:

- вопрос об условиях страховки, покрытии, франшизе, «что входит» → `insurance_warranty / coverage_question`;
- вопрос о продукте без привязки к страховке («расскажите, что умеет», «стоит ли покупать») → `general_inquiry`;
- вопрос про безопасность «а вдруг взломают», «читал про утечки», «хочу быть уверен» → `security_fraud`, но подтип `other` (см. п. 3).

Пример: «I want to know if your company offers any security guarantees or warranties for IoT devices» — это `insurance_warranty / coverage_question`, **не** `iot_devices`. Продукт в тексте не определяет класс.

## 2. Бинарное правило для страховки

Одно правило вместо интуиции:

| ситуация | класс |
|---|---|
| событие ещё не произошло: клиент спрашивает, что покрыто, сравнивает планы, уточняет франшизу | `insurance_warranty / coverage_question` |
| событие произошло: экран треснул, телефон утонул, устройство украдено, и клиент **инициирует** возмещение или замену | `insurance_warranty / claim` |

«Cyber insurance» и «device protection plan» — названия продуктов. Если клиент говорит «file a claim», класс определяется действием, а не словом «cyber». Пример: «I'm calling about my Cyber insurance. I need to file a claim» → `insurance_warranty / claim`, **не** `security_fraud`.

## 3. Безопасность: опасение vs инцидент

| ситуация | intent | sub_intent |
|---|---|---|
| инцидент уже есть: взлом, чужие списания, фишинг, спам-атака, кража устройства | `security_fraud` | `account_hacked`, `unauthorized_charge`, `phishing`, `spam_calls` |
| только опасение или вопрос о защите, инцидента нет | `security_fraud` (чтобы RAG подтянул статьи по безопасности) | `other` |

Подтип `other` здесь — сигнал, что статья должна быть просветительской, а не инструкцией по инциденту.

## 4. B2B имеет приоритет

Маркеры корпоративного контура: «for my business», «our business», «my employees», «my company», «on behalf of the company», MDM, enterprise, CRM, интеграция с корпоративными системами, закупка на юрлицо.

Если такой маркер есть — ставим `business_enterprise`, даже если внутри просьба про тариф, аксессуары или устройство:

- «hotspot plan for my business» → `business_enterprise / team_plan`, не `plan_changes`;
- «headsets or tablets for my employees» → `business_enterprise / other`, не `device_issue`;
- «add additional lines to my business plan» → `business_enterprise / other`, не `plan_changes`.

Причина: B2B и B2C — разные контуры (договор на юрлицо, другой биллинг, выделенный менеджер, оптовые закупки). Оператор первой линии физлиц не сможет добавить линии на корпоративный счёт.

Исключение: если маркер слабый («integration services» без упоминания компании или сотрудников), класс определяется проблемой — например, «IoT integration services for my fleet» остаётся `iot_devices`.

## 5. Что изменилось в разметке после v4

По итогам ручной проверки 50 строк:

- 8 строк исправлено (журнал — `data/gold/audit_50_resolved.csv`);
- согласие LLM-разметки с человеком на этих строках: **92% по intent, 84% по sub_intent**;
- систематические ошибки, которые эти правила закрывают: «security guarantees» → `iot_devices` (должно быть `insurance_warranty`), «protection plan + upgrade» → `plan_changes` (должно быть `insurance_warranty`), «MDM/integration» → `technical_support` (должно быть `business_enterprise`), «worried about hacking» → `account_hacked` (должно быть `other`).
