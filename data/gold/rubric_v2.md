# Гайд разметки v2 (16 классов)

Ты размечаешь обращения клиентов оператора связи. На входе — один диалог: `context` (предыдущие реплики,
`A:` — агент, `C:` — клиент) и `text` — реплика клиента, которую нужно разметить. Тексты английские,
разметка — английскими идентификаторами из списка ниже.

## Что размечаем

`intent` — **чего клиент хочет добиться**, а не какой у него продукт. Это главное правило.

- «I'm calling about my Cyber insurance, my phone was hacked» → `security_fraud` (хочет решить взлом), не `insurance_warranty`.
- «I'm calling about my international data plan, I was charged $50 while abroad» → `billing_dispute` (спорит о сумме), не `roaming`.
- Если клиент называет продукт, но проблема в другом — решает проблема, а не продукт.

Приоритет, когда в реплике несколько сигналов:

1. Явно названное действие клиента («cancel», «refund», «upgrade», «activate SIM») — оно и есть intent.
2. Жалоба на симптом («calls keep dropping», «no internet since yesterday») — intent по симптому.
3. Упомянутый продукт — только если ни действия, ни симптома нет.

## Классы

| intent | когда ставить |
|---|---|
`network_quality` | пропадают звонки, нет сигнала, плохой приём, плохо слышно, авария/профилактика в районе
`data_connectivity` | мобильный интернет медленный, не работает, не подключается, hotspot, throttling, APN
`billing_dispute` | клиент спорит с суммой: неожиданное списание, двойное, неверная сумма, требует возврат
`billing_inquiry` | клиент спрашивает про деньги, но не спорит: баланс, способы оплаты, объяснить счёт, кредиты
`account_access` | доступ к аккаунту: верификация личности, PIN/пароль, не может войти, аккаунт заблокирован
`sim_card` | SIM/eSIM: активировать, заменить, не распознаётся, PUK
`roaming` | поездка за границу: включить роуминг, тариф на поездку, связь/данные за рубежом
`plan_change` | сменить тариф: апгрейд, даунгрейд, добавить/убрать опцию, rollover, семейный тариф
`technical_support` | настройки, обновление ПО, ошибка приложения, «не работает» без привязки к железу
`service_cancellation` | отменить услугу или линию, перейти к конкуренту, «оставьте меня» (удержание)
`device_issue` | новое устройство (настройка, перенос номера, voicemail), поломка железа, аксессуары, ремонт
`iot_devices` | IoT и умный дом: датчики, термостаты, трекеры, активация/подключение умных устройств
`security_fraud` | взлом, кто-то пользуется аккаунтом, несанкционированные списания, фишинг, спам-звонки, SIM-swap
`insurance_warranty` | страховой случай: claim, покрытие, ремонт/замена по protection plan, франшиза
`business_enterprise` | корпоратив: линии для сотрудников, интеграция с бизнес-системами, API, счёт компании
`general_inquiry` | приветствия, благодарности, «да/нет», off-topic, реплика без признаков проблемы

## Границы, на которых чаще всего ошибаются

- `billing_dispute` vs `billing_inquiry`: спор с суммой против вопроса о деньгах. «Why was I charged $50?» — если клиент уверен, что списание неверное, это dispute; если просто не понимает счёт — inquiry.
- `account_access` vs `sim_card`: доступ/верификация против самой SIM. «I can't log in» — access. «My new SIM isn't recognized» — sim_card.
- `technical_support` vs `device_issue`: софт против железа и нового устройства. «App keeps crashing» — technical_support. «Screen is cracked», «won't charge», «just got a new phone, help set it up» — device_issue.
- `security_fraud` vs `billing_dispute`: если клиент говорит «я этого не покупал / кто-то взломал» — fraud; если «сумма неверная» — dispute.
- `service_cancellation` vs `plan_change`: отмена/уход против смены тарифа. «I want to cancel because it's too expensive» — cancellation, даже если звучит как просьба о скидке.
- `roaming` vs `billing_dispute`: проблема в роуминге (не работает, не включён) — roaming; спор о роуминг-счёте — billing_dispute.
- `general_inquiry` — только если в реплике действительно нет проблемы. «Yes, my PIN is 1234» — general_inquiry с `need_context=true`, потому что тема в предыдущих репликах.

## sub_intent

Выбери один подтип из списка своего intent:

- network_quality: dropped_calls, no_service, poor_reception, voice_quality, outage
- data_connectivity: slow_data, no_data, apn_settings, hotspot, throttling
- billing_dispute: unexpected_charge, wrong_amount, double_charge, refund_request
- billing_inquiry: balance_check, payment_help, bill_explanation, credits
- account_access: identity_verify, pin_issue, account_locked, password_reset
- sim_card: sim_activation, sim_replacement, esim_setup, puk
- roaming: roaming_enable, roaming_charges, travel_pass, roaming_coverage
- plan_change: upgrade_plan, downgrade_plan, add_feature, rollover, family_plan
- technical_support: device_settings, software_update, app_error, general_troubleshoot
- service_cancellation: cancel_service, cancel_line, retention_offer, competitor_switch
- device_issue: new_device, number_port, voicemail_setup, hardware_fault, accessory, repair
- iot_devices: iot_activation, iot_connectivity, iot_setup, iot_tracking
- security_fraud: account_hacked, unauthorized_charge, phishing, spam_calls, sim_swap
- insurance_warranty: claim, coverage_question, repair_status, replacement
- business_enterprise: business_lines, integration_api, corporate_billing, team_plan
- general_inquiry: greeting, acknowledgment, off_topic

## sentiment

Эмоция клиента **в этой реплике**, а не вежливость и не оценка проблемы.

- `negative` — раздражение, жалоба, недовольство, сарказм («This is ridiculous», «I'm frustrated»).
- `positive` — благодарность, удовлетворение, согласие с решением («That's great, thank you»).
- `neutral` — фактическое сообщение, вопрос, уточнение без эмоции.

«Thanks for picking up» в начале — это вежливость, ставь `neutral`.

## urgency

Срочность по последствиям, а не по тону и не по факту отмены.

- `high` — сервис не работает полностью; влияет на работу, безопасность или деньги; простой больше суток; повторное обращение по той же проблеме; дистресс.
- `medium` — проблема есть, но есть обходной путь или терпит до планового решения.
- `low` — вопрос, информация, смена тарифа, вежливость.

Отмена услуги — это **не** автоматически high. Она помечается отдельным полем `churn_intent`.

## Остальные поля

- `churn_intent` — `true`, если клиент явно собирается уйти, отменить услугу или перейти к конкуренту.
- `need_context` — `true`, если по одной реплике метку вывести нельзя и она опирается на `context`.
- `confidence` — `high`, `medium`, `low`; `low` ставь, если колебался между двумя классами.
- `evidence` — короткая цитата из `text` (до 60 символов), на которой основано решение.

## Формат ответа

Только JSON Lines, по одному объекту на строку, без пояснений и markdown:

```
{"msg_id": "...", "intent": "...", "sub_intent": "...", "sentiment": "...", "urgency": "...", "churn_intent": false, "need_context": false, "confidence": "high", "evidence": "..."}
```
