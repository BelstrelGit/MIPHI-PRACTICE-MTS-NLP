# Гайд разметки v3 (16 классов)

Изменения относительно v2 — ровно те, на которых мы разошлись с human-gold в слепом тесте
(75% согласия, 51 ошибка из 204). Ничего кроме границ не менялось.

## Что изменилось

1. **`device_issue` — это любое физическое состояние устройства.** Треснул экран, не заряжается, сломалась гарнитура, потерялся чехол, «нужен новый телефон». У коллеги такие строки уходили в `technical_support`, мы разводим их: физика → `device_issue`.
2. **`technical_support` — только софт.** Настройки, обновления, ошибки приложений, «не работает» без упоминания железа. Если в реплике есть и поломка, и софт → `device_issue`.
3. **IoT важнее «техподдержки».** `smart home`, `thermostat`, `sensor`, `tracker`, `geofencing`, `iot` → `iot_devices`, даже если звучит как настройка.
4. **Фрод важнее «прочего».** `hacked`, `stolen`, `unauthorized`, `phishing`, `scam`, `spam`, «кто-то пользовался» → `security_fraud`, даже если реплика выглядит как `general_inquiry` или `billing_*`.
5. **`payment plan` — это деньги.** «Make sure I'm on the best payment plan» → `billing_inquiry`. `plan_change` — только когда клиент меняет сам тариф (upgrade/downgrade/add-on).
6. **`general_inquiry` — только если нет ни проблемы, ни действия.** Если есть `issue`, `problem`, `not working`, `error`, `charged` — это уже не general.

## Классы и подтипы

| intent | когда ставить | sub_intents |
|---|---|---|
| `network_quality` | пропадают звонки, нет сигнала, плохой приём, плохо слышно, авария | dropped_calls, no_service, poor_reception, voice_quality, outage |
| `data_connectivity` | мобильный интернет медленный/не работает, hotspot, throttling, APN | slow_data, no_data, apn_settings, hotspot, throttling |
| `billing_dispute` | спор с суммой: неожиданное списание, двойное, неверная сумма, возврат | unexpected_charge, wrong_amount, double_charge, refund_request |
| `billing_inquiry` | вопрос про деньги без спора: баланс, способы оплаты, объяснить счёт, кредиты | balance_check, payment_help, bill_explanation, credits |
| `account_access` | доступ: верификация, PIN/пароль, не может войти, заблокирован | identity_verify, pin_issue, account_locked, password_reset |
| `sim_card` | SIM/eSIM: активировать, заменить, не распознаётся, PUK | sim_activation, sim_replacement, esim_setup, puk |
| `roaming` | поездка за границу: включить роуминг, тариф на поездку, связь за рубежом | roaming_enable, roaming_charges, travel_pass, roaming_coverage |
| `plan_change` | сменить тариф: апгрейд, даунгрейд, опция, rollover, семейный | upgrade_plan, downgrade_plan, add_feature, rollover, family_plan |
| `technical_support` | только софт: настройки, обновление ПО, ошибка приложения | device_settings, software_update, app_error, general_troubleshoot |
| `service_cancellation` | отменить услугу/линию, перейти к конкуренту, удержание | cancel_service, cancel_line, retention_offer, competitor_switch |
| `device_issue` | физика: новое устройство, перенос номера, voicemail, поломка, аксессуар, ремонт | new_device, number_port, voicemail_setup, hardware_fault, accessory, repair |
| `iot_devices` | датчики, термостаты, трекеры, умный дом: активация, подключение, сбои | iot_activation, iot_connectivity, iot_setup, iot_tracking |
| `security_fraud` | взлом, чужие списания, фишинг, спам-звонки, SIM-swap | account_hacked, unauthorized_charge, phishing, spam_calls, sim_swap |
| `insurance_warranty` | страховой случай: claim, покрытие, ремонт/замена по protection plan | claim, coverage_question, repair_status, replacement |
| `business_enterprise` | корпоратив: линии для сотрудников, интеграции, API, счёт компании | business_lines, integration_api, corporate_billing, team_plan |
| `general_inquiry` | приветствия, благодарности, подтверждения, off-topic, нет проблемы | greeting, acknowledgment, off_topic |

## Приоритет, когда сигналов несколько

1. Явное действие («cancel», «refund», «upgrade», «activate SIM») важнее продукта и симптома.
2. Физическое состояние устройства (`cracked`, `broken`, `not charging`, `battery`, `screen`, `dropped it`, `damaged`) важнее софта.
3. IoT-признаки важнее «техподдержки».
4. Фрод-признаки важнее «прочего» и биллинга.
5. Продукт («I'm calling about my …») не определяет класс — только подсказка.

## sentiment

Эмоция клиента в реплике, не вежливость.

- `negative` — раздражение, жалоба, сарказм.
- `positive` — благодарность, удовлетворение, согласие с решением.
- `neutral` — факт, вопрос, уточнение. «Thanks for picking up» → `neutral`.

## urgency

По последствиям, не по тону и не по факту отмены.

- `high` — сервис не работает полностью; влияет на работу, безопасность или деньги; простой больше суток; повторное обращение; дистресс.
- `medium` — проблема есть, есть обходной путь или терпит.
- `low` — вопрос, информация, смена тарифа, вежливость.

`churn_intent=true` — клиент явно уходит, отменяет или переходит к конкуренту. Это отдельное поле, оно не делает urgency высоким.

## Остальные поля

- `need_context` — `true`, если реплика сама не содержит ни проблемы, ни действия и метка выводится из `context`.
- `confidence` — `high` / `medium` / `low` (`low`, если колебался между двумя классами).
- `evidence` — короткая цитата из `text` (до 60 символов).

## Формат ответа

Только JSON Lines, по объекту на строку, без markdown:

```
{"msg_id": "...", "intent": "...", "sub_intent": "...", "sentiment": "...", "urgency": "...", "churn_intent": false, "need_context": false, "confidence": "high", "evidence": "..."}
```
