"""Taxonomy v2 (16 classes), regex rules and lexicons shared by all notebooks."""

import re

TAXONOMY = {
    "network_quality": (
        "Сеть и качество связи",
        "пропавшие звонки, нет сигнала, плохой приём, качество голоса, авария",
        ("dropped_calls", "no_service", "poor_reception", "voice_quality", "outage"),
    ),
    "data_connectivity": (
        "Мобильный интернет",
        "медленный или отсутствующий интернет, APN, hotspot, throttling",
        ("slow_data", "no_data", "apn_settings", "hotspot", "throttling"),
    ),
    "billing_dispute": (
        "Спор о списаниях",
        "неожиданное списание, неверная сумма, двойной биллинг, возврат",
        ("unexpected_charge", "wrong_amount", "double_charge", "refund_request"),
    ),
    "billing_inquiry": (
        "Вопросы по счёту",
        "баланс, способы оплаты, объяснение счёта, кредиты",
        ("balance_check", "payment_help", "bill_explanation", "credits"),
    ),
    "account_access": (
        "Доступ к аккаунту",
        "верификация, вход, PIN/пароль, блокировка",
        ("identity_verify", "pin_issue", "account_locked", "password_reset"),
    ),
    "sim_card": (
        "SIM и eSIM",
        "активация, замена, eSIM, PUK",
        ("sim_activation", "sim_replacement", "esim_setup", "puk"),
    ),
    "roaming": (
        "Роуминг",
        "включение роуминга, роуминг-счета, travel pass, связь за границей",
        ("roaming_enable", "roaming_charges", "travel_pass", "roaming_coverage"),
    ),
    "plan_change": (
        "Смена тарифа",
        "апгрейд, даунгрейд, add-on, rollover, семейный тариф",
        ("upgrade_plan", "downgrade_plan", "add_feature", "rollover", "family_plan"),
    ),
    "technical_support": (
        "Техподдержка",
        "настройки устройства, обновление ПО, ошибки приложений",
        ("device_settings", "software_update", "app_error", "general_troubleshoot"),
    ),
    "service_cancellation": (
        "Отмена услуги",
        "отмена услуги или линии, удержание, переход к конкуренту",
        ("cancel_service", "cancel_line", "retention_offer", "competitor_switch"),
    ),
    "device_issue": (
        "Устройство и аксессуары",
        "настройка нового устройства, порт номера, voicemail, поломка, ремонт, аксессуары",
        ("new_device", "number_port", "voicemail_setup", "hardware_fault", "accessory", "repair"),
    ),
    "iot_devices": (
        "IoT и умный дом",
        "активация, подключение и сбои датчиков, термостатов, трекеров",
        ("iot_activation", "iot_connectivity", "iot_setup", "iot_tracking"),
    ),
    "security_fraud": (
        "Безопасность и фрод",
        "взлом, несанкционированные списания, фишинг, спам-звонки, SIM-swap",
        ("account_hacked", "unauthorized_charge", "phishing", "spam_calls", "sim_swap"),
    ),
    "insurance_warranty": (
        "Страхование и гарантия",
        "страховой случай, claim, ремонт или замена по protection plan",
        ("claim", "coverage_question", "repair_status", "replacement"),
    ),
    "business_enterprise": (
        "Бизнес и корпоратив",
        "корпоративные линии, интеграция с бизнес-системами, API, биллинг компании",
        ("business_lines", "integration_api", "corporate_billing", "team_plan"),
    ),
    "general_inquiry": (
        "Прочее / без сигнала",
        "приветствия, благодарности, off-topic и реплики без признаков проблемы",
        ("greeting", "acknowledgment", "off_topic"),
    ),
}

INTENT_PRIORITY = (
    "security_fraud",
    "insurance_warranty",
    "service_cancellation",
    "roaming",
    "iot_devices",
    "business_enterprise",
    "billing_dispute",
    "billing_inquiry",
    "plan_change",
    "sim_card",
    "account_access",
    "network_quality",
    "data_connectivity",
    "device_issue",
    "technical_support",
    "general_inquiry",
)

PRODUCT_RULES = {
    "security_fraud": r"cyber|security|fraud|identity|privacy|monitoring|antivirus",    "insurance_warranty": r"insurance|protection plan|warranty|repair|replacement plan|accidental damage",
    "roaming": r"international|roaming|global|travel|abroad|passport",
    "iot_devices": r"\biot\b|smart home|thermostat|sensor|tracking|connected",
    "business_enterprise": r"business|enterprise|corporate|team plan|small office",
    "service_cancellation": r"cancel|retention",
    "billing_dispute": r"bill credit|service credit|charge|dispute|refund|invoice",
    "billing_inquiry": r"bill|billing|payment|balance|autopay",
    "plan_change": r"upgrade|downgrade|rollover|boost|add-on|addon|family plan|student plan|tiered|pay-per-use|shared plan|plan for",
    "sim_card": r"\bsim\b|esim|\bpuk\b|activation",
    "account_access": r"account|login|credential|password|\bpin\b|online account",
    "network_quality": r"coverage|network|signal|reception",
    "data_connectivity": r"hotspot|data|internet|connectivity|streaming|vpn|cloud|tv service|throttl",
    "device_issue": r"iphone|samsung|galaxy|pixel|android|smartphone|tablet|phone case|headphone|earbud|speaker|charger|battery|screen|vr|wearable|watch|accessor|headset|device|handset|router|stand",
    "technical_support": r"app|software|settings|installation|troubleshoot",
    "general_inquiry": r"loyalty|rewards|marketing|survey",
}

ISSUE_RULES = {
    "security_fraud": r"fraud|unauthori[sz]ed|hack\w*|phish\w*|stolen|suspicious|scam|identity theft|breach|compromised|spam|unwanted (?:texts|calls)|someone (?:has )?(?:accessed|used)",
    "insurance_warranty": r"insurance claim|file a claim|warranty|replace my device|protection plan|deductible|covered under",
    "service_cancellation": r"\bcancel|terminat|end my service|close my account|switch(?:ing)? to (?:a )?(?:another|different|competitor)|better offer|leaving (?:you|union)",
    "roaming": r"\broam\w*|abroad|overseas|foreign|out of the country|travel(?:ing|ling)|in (?:europe|asia|canada|mexico)|my trip",
    "iot_devices": r"\biot\b|smart home|thermostat|connected device|\bsensor\b|\bgeofencing\b|tracking device",
    "business_enterprise": r"\bbusiness\b|enterprise|corporate|integration|\bapi\b|my (?:team|employees|company)",
    "billing_dispute": r"overcharg|double charg|charged twice|wrong (?:amount|charge)|unauthori[sz]ed charg|refund|money back|dispute|mistake on (?:my )?bill",
    "billing_inquiry": r"\bbill\b|invoice|payment|charg(?:ed|es)|autopay|balance|\bfee\b|how much",
    "plan_change": r"\b(?:upgrade|downgrade|change|switch|modify|add) (?:my )?(?:plan|package|data plan|service)|new plan|renew|add (?:a )?(?:line|feature)|rollover",
    "sim_card": r"\bsim\b|\besim\b|\bpuk\b|new (?:phone|device).{0,20}(?:activate|sim)",
    "account_access": r"log ?in|sign in|password|\bpin\b|locked out|my account|verify|verification|reset",
    "network_quality": r"dropped call|call drop|no service|poor reception|bad reception|\bsignal\b|outage|coverage|dead spot|network (?:issue|problem|outage|down)|calls? (?:keep|are) (?:dropping|failing)",
    "data_connectivity": r"data (?:connection|connectivity|speed|usage|limit|throttl)|slow data|internet (?:is )?(?:slow|down)|can't connect|no internet|\blte\b|\b5g\b|hotspot|buffering|apn",
    "device_issue": r"iphone|samsung|galaxy|pixel|android|smartphone|tablet|headphone|earbud|speaker|charger|battery|screen|vr headset|wearable|smartwatch|phone case|accessor|device (?:is )?(?:broken|damaged|not working)|cracked|not charging|new (?:phone|device)",
    "technical_support": r"not working|doesn't work|won't work|\berror\b|glitch|\bbug\b|app (?:is )?(?:crash|freez)|settings|reset|restart|update|troubleshoot|configure|set ?up|install",
}

SUBINTENT_RULES = {
    "network_quality": {
        "dropped_calls": r"dropped call|call drop|calls (?:keep )?drop|calls (?:are )?dropping",
        "no_service": r"no service|no signal|lost (?:service|signal)|without service",
        "poor_reception": r"poor reception|bad reception|reception is|weak signal|indoors|basement",
        "voice_quality": r"voice quality|can't hear|cannot hear|choppy|garbled|echo",
        "outage": r"outage|maintenance|down in my area|network (?:is )?down",
    },
    "data_connectivity": {
        "slow_data": r"slow|throttl|slower than|speeds? (?:are|is) (?:slow|terrible)",
        "no_data": r"no (?:data|internet)|can't connect|cannot connect|doesn't connect|not connecting|not working",
        "apn_settings": r"apn|access point",
        "hotspot": r"hotspot|tether",
        "throttling": r"throttl|data (?:usage|limit|cap)|ran out|going over",
    },
    "billing_dispute": {
        "unexpected_charge": r"unexpected|didn't (?:expect|order)|surprise",
        "wrong_amount": r"wrong (?:amount|charge)|incorrect|overcharg|too much",
        "double_charge": r"double charg|charged twice|duplicate",
        "refund_request": r"refund|money back|reimburse",
    },
    "billing_inquiry": {
        "balance_check": r"balance|how much (?:do|does)",
        "payment_help": r"payment method|how (?:do|can) i pay|autopay|pay my bill",
        "bill_explanation": r"explain|why (?:is|was) my bill|understand my bill|breakdown",
        "credits": r"credit|discount|promo",
    },
    "account_access": {
        "identity_verify": r"verif|identity|provide my|confirm my",
        "pin_issue": r"\bpin\b",
        "account_locked": r"locked|blocked|suspended",
        "password_reset": r"password|reset|forgot|remembering",
    },
    "sim_card": {
        "sim_activation": r"activat|set ?up my sim|new sim",
        "sim_replacement": r"replace|new (?:sim|card)|swap",
        "esim_setup": r"esim|e-sim",
        "puk": r"\bpuk\b",
    },
    "roaming": {
        "roaming_enable": r"enable|turn on|activate|switch on",
        "roaming_charges": r"charg|cost|expensive|bill",
        "travel_pass": r"pass|plan|add-on|package",
        "roaming_coverage": r"coverage|signal|data|call",
    },
    "plan_change": {
        "upgrade_plan": r"upgrade",
        "downgrade_plan": r"downgrade|lower my (?:plan|bill)|cheaper",
        "add_feature": r"add-on|addon|add (?:a )?(?:feature|line|service)",
        "rollover": r"rollover|roll over|carry over",
        "family_plan": r"family|shared|group",
    },
    "technical_support": {
        "device_settings": r"settings|configure|set ?up|install",
        "software_update": r"update|software|version|operating system",
        "app_error": r"app|application|crash|freez|error",
        "general_troubleshoot": r"not working|troubleshoot|tried|fix",
    },
    "service_cancellation": {
        "cancel_service": r"cancel my (?:mobile )?service|close my account",
        "cancel_line": r"cancel (?:a )?line|remove (?:a )?line|my son|my daughter",
        "retention_offer": r"offer|keep me|stay|loyal",
        "competitor_switch": r"switch|competitor|better offer|another carrier|mint mobile",
    },
    "device_issue": {
        "new_device": r"new (?:phone|device)|just got|setup|set ?up",
        "number_port": r"port (?:my )?number|transfer my number|keep my number",
        "voicemail_setup": r"voicemail|voice mail",
        "hardware_fault": r"cracked|broken|not charging|battery|screen|damaged|dropped it",
        "accessory": r"case|charger|earbud|headphone|speaker|stand|cable",
        "repair": r"repair|fix|replace",
    },
    "iot_devices": {
        "iot_activation": r"activat|set ?up|pair",
        "iot_connectivity": r"connect|offline|not working|network",
        "iot_setup": r"install|configure|settings",
        "iot_tracking": r"tracking|locat|find my|geofencing",
    },
    "security_fraud": {
        "account_hacked": r"hack|compromised|someone (?:has )?(?:accessed|logged)|breach",
        "unauthorized_charge": r"unauthori[sz]ed|didn't make|didn't order",
        "phishing": r"phish|suspicious (?:email|text|link)|scam",
        "spam_calls": r"spam|unwanted (?:texts|calls)|robocall",
        "sim_swap": r"sim (?:swap|cloned)|new sim i didn't",
    },
    "insurance_warranty": {
        "claim": r"claim|file|report",
        "coverage_question": r"covered|coverage|deductible|what's included",
        "repair_status": r"repair|status|how long",
        "replacement": r"replace|new device|swap",
    },
    "business_enterprise": {
        "business_lines": r"line|lines|employees|team",
        "integration_api": r"integrat|\bapi\b|system|software",
        "corporate_billing": r"bill|invoice|billing|account",
        "team_plan": r"plan|package|shared",
    },
    "general_inquiry": {
        "greeting": r"^\W*(?:hi|hello|hey|good (?:morning|afternoon|evening))\b",
        "acknowledgment": r"^\W*(?:yes|no|sure|okay|ok|thanks|thank you|alright|got it|i see)",
        "off_topic": r"survey|marketing|loyalty|rewards|promotion",
    },
}

LEGACY_MAP = {
    "network_coverage": "network_quality",
    "data_connectivity": "data_connectivity",
    "billing_payments": "billing_inquiry",
    "plan_change": "plan_change",
    "sim_account": "account_access",
    "roaming_international": "roaming",
    "device_hardware": "device_issue",
    "insurance_warranty": "insurance_warranty",
    "iot_devices": "iot_devices",
    "security_fraud": "security_fraud",
    "cancellation_retention": "service_cancellation",
    "business_enterprise": "business_enterprise",
    "voicemail_messaging": "device_issue",
    "technical_support": "technical_support",
    "other_unknown": "general_inquiry",
}

GOLD_MAP = {
    "network_quality": "network_quality",
    "data_connectivity": "data_connectivity",
    "billing_dispute": "billing_dispute",
    "billing_inquiry": "billing_inquiry",
    "account_access": "account_access",
    "sim_card": "sim_card",
    "roaming": "roaming",
    "plan_change": "plan_change",
    "technical_support": "technical_support",
    "service_cancellation": "service_cancellation",
    "device_setup": "device_issue",
    "general_inquiry": "general_inquiry",
}

URGENCY_RULES = {
    "repeat_contact": r"\b(?:called|contacted|reported) (?:before|yesterday|last week|twice|multiple times)|third time|second time|again today|still (?:not|having|waiting|no)|nobody (?:has )?helped",
    "time_pressure": r"\basap\b|as soon as possible|immediately|right now|right away|\burgent",
    "service_down_long": r"(?:no|without) (?:service|internet|signal|connection) for|for (?:two|three|four|five|\d+) (?:days|weeks)",
    "business_impact": r"for work|for my job|business critical|work from home|need it for work|lost (?:a )?(?:client|deal)|missed (?:calls|appointments)",
    "distress": r"emergency|hospital|medical|\b911\b|elderly|my (?:mother|father|son|daughter)",
}

CHURN_RULES = r"switch(?:ing)? to|cancel my|leav(?:e|ing) (?:you|union)|better offer|competitor|loyal customer"

AGENT_ACTION_RULES = {
    "escalate": r"escalat|engineering team|technician|dispatch|open a ticket|create a ticket",
    "credit": r"credit|discount|refund|waive|reimburse|complimentary|gesture of goodwill",
    "troubleshoot": r"restart|reboot|reset|settings|software update|try these steps|walk you through|check your",
    "transfer": r"transfer you|another department|dedicated support|supervisor",
    "offer": r"offer you|would you like|sign you up|upgrade you",
}

SENT_NEG = r"\b(?:frustrat\w*|angry|upset|terrible|awful|horrible|worst|disappoint\w*|annoy\w*|useless|unacceptable|ridiculous|stupid|sick of|fed up|unreliable|pathetic|furious)\b"
SENT_POS = r"\b(?:great|perfect|awesome|excellent|happy|glad|amazing|love it)\b"
POLITENESS = r"\b(?:thank\w*|appreciate|please|sorry)\b"
NEGATION_SCOPE = r"\b(?:not|never|no|n't)\s+(?:really\s+)?(?:\w+\s+){0,2}"

STAGE_DIRECTION = r"\(([a-zA-Z ]{3,25})\)"
EMOTION_STAGE = r"\b(?:agitated|frustrated|angry|angrily|upset|annoyed|impatiently|disappointed|sarcastically|sighs|sighing|screaming|yelling|calm|apologetic)\b"

VERIFICATION_RX = r"\b(?:pin|puk|account number|account pin|verify|verification|date of birth|last four)\b"
POLITE_ONLY_RX = r"^(?:yes|no|sure|okay|ok|thanks|thank you|great|alright|got it|i see|yeah|correct|that's right|no problem|please)[\s,.!]*$"

DEVICE_RX = r"\b(iPhone(?: \d+\w*)?|Samsung Galaxy [A-Z]\d+|Galaxy [A-Z]\d+|Pixel \d+\w*|iPad(?: Pro| Air)?|Android phone|smartphone|tablet|mobile hotspot|router|smartwatch|Apple Watch|vr headset|headphones|earbuds|smart speaker|thermostat)\b"
LOCATION_RX = r"\b(downtown [A-Z][a-z]+|[A-Z][a-z]+, (?:CA|NY|TX|FL|IL|WA|MA|AZ|GA|OH|PA|MI|NC)|in the (?:city|suburbs|office)|rural area)\b"
PLACE_NAMES = (r"Japan|Germany|Canada|Mexico|Europe|France|Italy|Spain|Portugal|Greece|Netherlands|"
               r"United Kingdom|UK|London|Paris|Berlin|Madrid|Rome|Barcelona|Amsterdam|"
               r"Los Angeles|New York|Chicago|Boston|Seattle|Miami|Houston|Phoenix|Denver|Atlanta|Dallas|"
               r"San Francisco|Washington|Toronto|Vancouver")
LOCATION_SPAN_RX = rf"\b({PLACE_NAMES}|downtown [A-Z][a-z]+(?: [A-Z][a-z]+)?|rural area|in the city|the suburbs)\b"
PERIOD_RX = r"\b(past (?:few|couple of|two|three|\d+) (?:days|weeks|months)|last (?:week|month|night|few days)|since (?:yesterday|last \w+)|for (?:two|three|four|five|\d+) (?:days|weeks|months)|for hours|yesterday|this morning|today|all day)\b"
MONEY_RX = r"\$\s?\d+(?:\.\d{2})?"
CALLING_ABOUT_RX = r"calling (?:about|because of|in regard to|regarding) (?:my |the )?([^.,!?;]{3,60})"
ISSUE_WITH_RX = r"(?:issues|problems|trouble|concern|questions?) (?:with|about|accessing|using|connecting to|connecting) (?:my |the )?([^.,!?;]{3,60})"


def compile_all(rules):
    return {name: re.compile(pattern, re.I) for name, pattern in rules.items()}


COMPILED = {
    "product": compile_all(PRODUCT_RULES),
    "issue": compile_all(ISSUE_RULES),
    "subintent": {name: compile_all(sub) for name, sub in SUBINTENT_RULES.items()},
    "urgency": compile_all(URGENCY_RULES),
    "agent_action": compile_all(AGENT_ACTION_RULES),
    "churn": re.compile(CHURN_RULES, re.I),
    "sent_neg": re.compile(SENT_NEG, re.I),
    "sent_pos": re.compile(SENT_POS, re.I),
    "politeness": re.compile(POLITENESS, re.I),
    "negation": re.compile(NEGATION_SCOPE, re.I),
    "stage": re.compile(STAGE_DIRECTION),
    "emotion_stage": re.compile(EMOTION_STAGE, re.I),
    "verification": re.compile(VERIFICATION_RX, re.I),
    "polite_only": re.compile(POLITE_ONLY_RX, re.I),
    "device": re.compile(DEVICE_RX),
    "location": re.compile(LOCATION_RX),
    "location_span": re.compile(LOCATION_SPAN_RX),
    "period": re.compile(PERIOD_RX, re.I),
    "money": re.compile(MONEY_RX),
    "calling_about": re.compile(CALLING_ABOUT_RX, re.I),
    "issue_with": re.compile(ISSUE_WITH_RX, re.I),
}

PARENT_MAP = {
    "network_quality": "network_issue",
    "data_connectivity": "network_issue",
    "billing_dispute": "billing",
    "billing_inquiry": "billing",
    "account_access": "account_sim",
    "sim_card": "account_sim",
    "roaming": "roaming",
    "plan_change": "plan_changes",
    "service_cancellation": "plan_changes",
    "technical_support": "technical_support",
    "device_issue": "device_issue",
    "iot_devices": "iot_devices",
    "security_fraud": "security_fraud",
    "insurance_warranty": "insurance_warranty",
    "business_enterprise": "business_enterprise",
    "general_inquiry": "general_inquiry",
}

TAXONOMY_12 = {
    "network_issue": (
        "Сеть и качество связи",
        "нет сигнала, обрывы звонков, медленный интернет, hotspot, throttling",
        ("slow_data", "dropped_calls", "hotspot", "no_data", "poor_reception", "no_service", "throttling", "other"),
    ),
    "billing": (
        "Биллинг и платежи",
        "неожиданные списания, возвраты, баланс, способы оплаты, объяснение счёта",
        ("unexpected_charge", "refund_request", "balance_check", "payment_help", "bill_explanation", "credits",
         "wrong_amount", "other"),
    ),
    "account_sim": (
        "Аккаунт и SIM",
        "вход и пароль, верификация, активация и замена SIM, блокировка",
        ("password_reset", "sim_activation", "sim_replacement", "identity_verify", "account_locked", "other"),
    ),
    "roaming": (
        "Роуминг",
        "включение роуминга, роуминг-счета, travel pass, связь за границей",
        ("travel_pass", "roaming_charges", "roaming_coverage", "roaming_enable"),
    ),
    "plan_changes": (
        "Смена тарифа и отмена",
        "апгрейд, даунгрейд, опции, rollover, отмена услуги, переход к конкуренту",
        ("upgrade_plan", "cancel_service", "add_feature", "competitor_switch", "rollover", "downgrade_plan", "other"),
    ),
    "technical_support": (
        "Техподдержка",
        "ошибки приложений, настройки, обновления ПО",
        ("app_error", "device_settings", "general_troubleshoot", "other"),
    ),
    "device_issue": (
        "Устройство и аксессуары",
        "новое устройство, порт номера, voicemail, поломка, ремонт, аксессуары",
        ("accessory", "new_device", "hardware_fault", "repair", "voicemail_setup", "other"),
    ),
    "iot_devices": (
        "IoT и умный дом",
        "подключение и сбои датчиков, термостатов, трекеров",
        ("iot_connectivity", "iot_setup", "iot_tracking", "other"),
    ),
    "security_fraud": (
        "Безопасность и фрод",
        "взлом, несанкционированные списания, фишинг, спам-звонки, опасения по безопасности",
        ("account_hacked", "unauthorized_charge", "phishing", "spam_calls", "security_concern", "other"),
    ),
    "insurance_warranty": (
        "Страхование и гарантия",
        "страховой случай, покрытие, замена по protection plan",
        ("coverage_question", "claim", "other"),
    ),
    "business_enterprise": (
        "Бизнес и корпоратив",
        "интеграции, API, корпоративные тарифы, солидный счёт",
        ("integration_api", "team_plan", "other"),
    ),
    "general_inquiry": (
        "Прочее / без сигнала",
        "приветствия, благодарности, off-topic, реплики без проблемы",
        ("off_topic", "other"),
    ),
}

INTENT_PRIORITY_12 = (
    "security_fraud",
    "insurance_warranty",
    "business_enterprise",
    "iot_devices",
    "device_issue",
    "technical_support",
    "billing",
    "plan_changes",
    "account_sim",
    "network_issue",
    "roaming",
    "general_inquiry",
)

SUB_TO_PARENT = {sub: parent for parent, (_, _, children) in TAXONOMY_12.items() for sub in children}


def to_parent(label):
    return PARENT_MAP.get(label, label)
