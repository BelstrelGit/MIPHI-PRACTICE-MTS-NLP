"""Standalone entity extraction: DEVICE, SERVICE, PLAN, PERIOD, LOCATION, MONEY."""

import re

PERIOD_RX = '\\b(past (?:few|couple of|two|three|\\d+) (?:days|weeks|months)|last (?:week|month|night|few days)|since (?:yesterday|last \\w+)|for (?:two|three|four|five|\\d+) (?:days|weeks|months)|for hours|yesterday|this morning|today|all day)\\b'
MONEY_RX = '\\$\\s?\\d+(?:\\.\\d{2})?'
LOCATION_SPAN_RX = '\\b(Japan|Germany|Canada|Mexico|Europe|France|Italy|Spain|Portugal|Greece|Netherlands|United Kingdom|UK|London|Paris|Berlin|Madrid|Rome|Barcelona|Amsterdam|Los Angeles|New York|Chicago|Boston|Seattle|Miami|Houston|Phoenix|Denver|Atlanta|Dallas|San Francisco|Washington|Toronto|Vancouver|downtown [A-Z][a-z]+(?: [A-Z][a-z]+)?|rural area|in the city|the suburbs)\\b'

import re

DEVICE_PATTERN = re.compile(
    r"\b(?:"
    r"iPhone(?: \d+)?(?: Pro Max| Pro| Plus| Mini| SE)?"
    r"|Samsung Galaxy [A-Z]\d+(?: Ultra| Plus| FE)?"
    r"|Galaxy [A-Z]\d+(?: Ultra| Plus| FE)?"
    r"|Google Pixel \d+(?: Pro| XL)?"
    r"|Pixel \d+(?: Pro| XL)?"
    r"|iPad(?: Pro| Air| Mini)?"
    r"|smartphone projectors?|phone cases?|phone covers?|case and cover|camera lens(?:es)?|VR headset"
    r"|power bank|portable charger|wireless charger|charging cable|charging pad|charging stand|phone stand|car mount"
    r"|wireless earbuds|earbuds|headphones|earphones|smart speakers?|smartwatch|fitness tracker"
    r"|smart thermostat|thermostat|smart lock|security camera|screen protectors?|router|modem|dongle|laptop"
    r"|tablet|smartphone|feature phone|featured phone|smart home devices?|wearable devices?|wearables?|"
    r"mobile devices?|mobile accessories|accessor(?:y|ies)(?:\s+bundles?)?|IoT devices?|mobile hotspot|gaming controller|controller"
    r"|phone(?!\s*(?:numbers?|plans?|services?|bills?|lines?|passwords?|pins?|carriers?|compan(?:y|ies)))"
    r")\b",
    re.I,
)

PRODUCT_TAIL = re.compile(
    r"\s+(?P<word>plans?|packages?|tariffs?|monitoring|management|protection|support|services?|procurement)\b", re.I)
SECOND_ITEM = re.compile(r"\s+(?:or|and)\s+(?P<item>covers?|docking station|charger|cable|stand|case|adapter)\b", re.I)
WITH_ITEM = re.compile(r"\s+with\s+(?:voice assistants?|a [a-z]+(?:\s+[a-z]+)?)\b", re.I)
PLAN_WORDS = re.compile(r"\b(?:plan|plans|package|tariff|add-on|addon|rollover)\b", re.I)
PLAN_TAIL_WORDS = {"plan", "plans", "package", "packages", "tariff", "tariffs"}

SERVICE_STOP_TAIL = re.compile(
    r"(?:\s+(?:on my (?:device|phone|laptop)|while i'?m abroad|that you guys sell|that you offer|you offer|"
    r"you guys sell|included in my plan|on my plan|account settings|settings|online|features?|with (?:union mobile|your company|the company)))+$",
    re.I,
)
SENTENCE_BREAK = re.compile(
    r"\s+(?:it'?s|it is|i'?m|i am|i'?ve|i have|i'?d|we|they|you|there|that|which|but|and i|and was|and we|that were|that was)\b",
    re.I)
SERVICE_LEAD = re.compile(r"^(?:(?:a|an|the|my|our|your)\s+)+", re.I)
POSSESSIVE_LEAD = re.compile(r"^(?:[a-z]+'s)\s+", re.I)
SERVICE_BLACKLIST = {
    "service", "services", "recent bill", "bill", "health and wellness", "iot support",
    "some features on the forums", "features on the forums", "forums", "data usage",
    "phone's connectivity", "connectivity", "online gaming experience", "education and training",
    "social media content and profiles", "entertainment and productivity apps",
    "process", "accessories", "health tracking and monitoring", "content partnership",
}
GENERIC_SERVICE_WORDS = re.compile(
    r"^(?:service|bill|feature|features|settings|support|data usage|usage|connectivity|signal|"
    r"signal strength|slow internet speeds.*|poor reception|dropped calls|no service.*)$",
    re.I,
)
SERVICE_WORDS = re.compile(
    r"\b(?:service|services|support|protection|program|insurance|warranty|subscription|features?|apps?|"
    r"voicemail|vpn|monitoring|management|procurement)\b", re.I)
DANGLING_TAIL = re.compile(r"\b(?:while|and|or|with|on|in|for|to|of|the|a|an|my|your)$", re.I)
SYMPTOM_START = re.compile(
    r"^(?:integration issues|slow|no|poor|bad|weak|can'?t|cannot|not|issues?|problems?|trouble|error)", re.I)


DEVICE_ADJECTIVE = re.compile(
    r"(?:mobile|wireless|portable|smart|digital|bluetooth|wired|usb|magnetic|folding|compact|dual|cordless)\s+$",
    re.I)
PLAN_PATTERN = re.compile(
    r"\b(?:pay-per-use|prepaid|postpaid|unlimited talk and text|unlimited|data-only|international data|"
    r"mobile data|data|voice|family|individual|student|business|roaming|protection|streaming-optimized|"
    r"tiered data|rollover|mobile|phone)[\s-]+plans?\b", re.I)
SERVICE_PATTERN = re.compile(
    r"\b(?:mobile|wireless|internet|phone|data|voicemail|messaging|voice|cloud) services?\b", re.I)
LEAD_JUNK = re.compile(r"^(?:data usage on my|usage on my)\s+", re.I)
NOISE_TEXT = re.compile(
    r"agricultural iot|language translation|ebooks?|audiobooks?|iot developer|integr(?:ated)? mobile with", re.I)


def device_spans(text):
    spans = []
    for match in DEVICE_PATTERN.finditer(text):
        start = match.start()
        for _ in range(2):
            adjective = DEVICE_ADJECTIVE.search(text[:start])
            if not adjective:
                break
            start = adjective.start()

        tail = PRODUCT_TAIL.match(text, match.end())
        if tail:
            word = tail.group("word").lower()
            span_type = "PLAN" if word in PLAN_TAIL_WORDS else "SERVICE"
            spans.append((start, tail.end(), span_type))
            continue

        end = match.end()
        with_item = WITH_ITEM.match(text, end)
        if with_item:
            end = with_item.end()
        spans.append((start, end, "DEVICE"))

        second = SECOND_ITEM.match(text, end)
        if second:
            spans.append((second.start("item"), second.end("item"), "DEVICE"))
    return spans


def product_span(text, match):
    if match is None:
        return None
    start, end = match.span(1)
    phrase = text[start:end]
    break_match = SENTENCE_BREAK.search(phrase)
    if break_match:
        phrase = phrase[:break_match.start()]
        end = start + len(phrase)
    phrase = SERVICE_STOP_TAIL.sub("", phrase.strip()).strip(" .,!?;:")
    end = start + len(phrase)

    lead = SERVICE_LEAD.match(phrase)
    if lead:
        start += lead.end()
        phrase = text[start:end]

    possessive = POSSESSIVE_LEAD.match(phrase)
    if possessive:
        start += possessive.end()
        phrase = text[start:end]

    junk = LEAD_JUNK.match(phrase)
    if junk:
        start += junk.end()
        phrase = text[start:end]

    lowered = phrase.lower()
    if not phrase or lowered in SERVICE_BLACKLIST or GENERIC_SERVICE_WORDS.match(phrase):
        return None
    if DANGLING_TAIL.search(phrase):
        return None
    if SYMPTOM_START.match(phrase) and not PLAN_WORDS.search(phrase):
        return None

    tail = PRODUCT_TAIL.match(text, end)
    if tail and tail.group("word").lower() in PLAN_TAIL_WORDS:
        return (start, tail.end(), "PLAN")
    if PLAN_WORDS.search(phrase):
        return (start, end, "PLAN")

    owner = re.match(r"(?P<owner>.+?)'s\s+(?P<owned>.+)$", phrase)
    if owner and DEVICE_PATTERN.search(owner.group("owner")):
        return [(start + owner.start("owner"), start + owner.end("owner"), "DEVICE"),
                (start + owner.start("owned"), end, "SERVICE")]

    if re.match(r"accessor(?:y|ies)", phrase, re.I):
        return (start, end, "DEVICE")

    device = DEVICE_PATTERN.search(phrase)
    if device and not SERVICE_WORDS.search(phrase):
        if device.start() <= 1:
            return (start, end, "DEVICE")
        return (start + device.start(), start + device.end(), "DEVICE")
    return (start, end, "SERVICE")


def extract(text, patterns):
    spans = list(device_spans(text))
    for match in patterns["period"].finditer(text):
        spans.append((match.start(), match.end(), "PERIOD"))
    for match in patterns["location_span"].finditer(text):
        spans.append((match.start(1), match.end(1), "LOCATION"))
    for match in patterns["money"].finditer(text):
        spans.append((match.start(), match.end(), "MONEY"))

    about = patterns["calling_about"].search(text) or patterns["issue_with"].search(text)
    product = product_span(text, about)
    if isinstance(product, list):
        spans.extend(product)
    elif product:
        spans.append(product)

    for match in PLAN_PATTERN.finditer(text):
        spans.append((match.start(), match.end(), "PLAN"))
    for match in SERVICE_PATTERN.finditer(text):
        spans.append((match.start(), match.end(), "SERVICE"))

    spans.sort(key=lambda span: (span[0], -span[1]))
    merged, last_end = [], -1
    for start, end, tag in spans:
        if start >= last_end:
            merged.append((start, end, tag))
            last_end = end
    return merged


def render(text, spans):
    out, cursor = [], 0
    for start, end, tag in spans:
        out.append(text[cursor:start])
        out.append(f"[{text[start:end]}:{tag}]")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


PATTERNS = {
    "period": re.compile(PERIOD_RX, re.I),
    "money": re.compile(MONEY_RX),
    "location_span": re.compile(LOCATION_SPAN_RX),
    "calling_about": re.compile(r"calling (?:about|because of|in regard to|regarding) (?:my |the )?([^.,!?;]{3,60})", re.I),
    "issue_with": re.compile(r"(?:issues|problems|trouble|concern|questions?) (?:with|about|accessing|using|connecting to|connecting) (?:my |the )?([^.,!?;]{3,60})", re.I),
}


def extract_all(text):
    return extract(text, PATTERNS)


def render_all(text):
    return render(text, extract_all(text))
