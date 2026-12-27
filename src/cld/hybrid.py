"""Identical inference-time policies for both CLD checkpoints."""
import ipaddress
import re

from .checksums import iban_mod97, luhn, verhoeff
from .privacy import Finding, PrivacyFilter, _EMAIL

# Standalone distinctive formats. Ambiguous identifiers require a nearby cue.
_FORMATS = {
    "EMAIL": _EMAIL,
    "PAN": re.compile(r"(?<!\w)[A-Z]{3}[ABCFGHLJPT][A-Z][ ]?\d{4}[ ]?[A-Z](?!\w)"),
    "GSTIN": re.compile(r"(?<!\w)\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9](?!\w)"),
    "IFSC": re.compile(r"(?<!\w)[A-Z]{4}0[A-Z0-9]{6}(?!\w)"),
    "MAC_ADDRESS": re.compile(r"(?i)(?<![\w:])(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}(?![\w:])"),
    "IP_ADDRESS": re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?!\w|\.\d)"),
    "JWT": re.compile(r"(?<![\w-])eyJ[\w-]{5,}\.[\w-]{4,}\.[\w-]{4,}(?![\w-])"),
    "PRIVATE_KEY": re.compile(r"-----BEGIN ((?:RSA |EC |OPENSSH |ENCRYPTED )?PRIVATE KEY)-----"
                              r"[\s\S]{1,16384}?-----END \1-----"),
}
_CUES = {
    "STUDENT_ID": (r"student[ _-]?(?:id|number)|roll(?:\s*(?:no\.?|number))?|enrol[l]?ment number|रोल (?:नंबर|क्रमांक)|छात्र (?:आईडी|पहचान संख्या)",r"(?:[a-z]{1,6}[-/]?)?\d{4,10}|\d{2}[a-z]{2}\d{4}"),
    "OTP": (r"otp|one[ -]time (?:pass(?:word|code)|code)|verification code|ओटीपी|सत्यापन कोड",r"\d{4,8}"),
    "ABHA": (r"abha(?: (?:health )?(?:id|number|account))?|आभा(?: खाता)?(?: संख्या| क्रमांक)?",r"\d{2}(?:[ -]?\d{4}){3}"),
    "PRAN": (r"pran|permanent retirement account number|प्रान(?: संख्या| क्रमांक)?",r"\d{12}"),
    "UAN": (r"uan|universal account number",r"\d{12}"),
    "AADHAAR": (r"aadhaar|aadhar|uidai|आधार(?: कार्ड)?",r"\d{4}(?:[ -]?\d{4}){2}"),
    "NATIONAL_ID": (r"ssn|social security(?: number)?",r"\d{3}[ -]?\d{2}[ -]?\d{4}"),
    "CVV": (r"cvv2?|cvc2?|card security code|सीवीवी",r"\d{3,4}"),
    "PIN": (r"(?:atm|card|debit|upi) pin(?: code)?",r"\d{4,6}"),
    "POSTAL_CODE": (r"postal code|zip code|pin code|पिन कोड",r"\d{5,6}"),
    "PAYMENT_CARD": (r"(?:credit|debit|payment) card",r"\d(?:[ -]?\d){11,18}"),
    "BANK_ACCOUNT": (r"bank account|account number|खाता संख्या",r"\d{8,18}"),
    "PASSPORT": (r"passport|पासपोर्ट",r"[a-z]\d{7}"),
    "UPI_ID": (r"upi(?: id)?|vpa",r"[\w.-]+@[a-z][\w-]{1,30}(?!\.\w)"),
    "ACCESS_TOKEN": (r"bearer|access[ _-]token",r"[a-z0-9_~+/.-]{12,}={0,2}"),
    "API_KEY": (r"(?:x-)?api[ _-]?key",r"[a-z0-9_+/.-]{12,}={0,2}"),
}
_PATTERNS = {label:re.compile(
    rf"(?<!\w)(?:{cue})(?!\w)(?:\s+(?:number|no\.?|नंबर|संख्या))?"
    rf"(?:\s+(?:is|hai|है))?[\t ]*[:=#–—-]?[\t ]*['\"]?(?P<value>{value})(?!\w)",re.I)
    for label,(cue,value) in _CUES.items()}
_NUMBER = re.compile(r"(?<![\w-])[0-9](?:[ -]?[0-9]){11,18}(?!\w|[ -]\d)")
_IBAN = re.compile(r"(?<!\w)[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}(?!\w)")
_ORDINARY = re.compile(
    r"(?i)(?<!\w)(?:shelf|rack|bookcase|drawer|classroom|lecture hall|projector|"
    r"order|invoice|shipment|booking|inventory|catalogue|ticket|receipt|room|seat|locker|"
    r"page|chapter|section|version|batch|cart|queue|item|parcel|auditorium|bin|bay|"
    r"statement|form|docket|revision|case reference|कतार|विवरण|प्रपत्र|टोकरी|दराज़|"
    r"शेल्फ|अलमारी|पुस्तकालय की अलमारी|प्रोजेक्टर|कमरा|कक्ष|सीट|लॉकर|कतार|"
    r"ऑर्डर|पार्सल|बुकिंग|रसीद|चालान|बिल|पृष्ठ|अध्याय|संस्करण|सभागार)"
    r"(?:\s+(?:number|no\.?|code|id|reference|tag|shows|mein|में|क्रमांक|संख्या|नंबर))?[\t ]*[:#=-]?[\t ]*$")
_HEADER = re.compile(
    r"(?im)^[ \t]*(?:rev(?:ision)?|version|update|section|chapter|page|badlav|sudhaar|"
    r"sanskaran|संशोधन|संस्करण|अध्याय|पृष्ठ)[ \t]+[0-9]{1,3}(?:\.[0-9]{1,3})?"
    r"[ \t]*(?:[/|—:]|$)")
_PLACEHOLDER = re.compile(r"\[[A-Z][A-Z_]*_\d+\]")
_NUMERIC = {"STUDENT_ID","OTP","CVV","PRAN","ABHA","AADHAAR","PIN","POSTAL_CODE",
            "BANK_ACCOUNT","NATIONAL_ID","PHONE","UAN","PAYMENT_CARD","EMPLOYEE_ID",
            "MEDICAL_RECORD_ID","RATION_CARD","DRIVING_LICENSE","PAN","USERNAME"}


def ordinary(text, start):
    return bool(_ORDINARY.search(text[max(0,start-64):start]))


def candidates(text):
    for label,pattern in _FORMATS.items():
        for m in pattern.finditer(text):
            if label=="IP_ADDRESS":
                try:
                    ipaddress.IPv4Address(m[0])
                except ValueError:
                    continue
            yield 4, Finding(*m.span(),label)
    for label,pattern in _PATTERNS.items():
        for m in pattern.finditer(text):
            a,b = m.span("value")
            if label in ("API_KEY","ACCESS_TOKEN"):
                b = a+len(text[a:b].rstrip("."))
            yield 3, Finding(a,b,label)
    for m in _IBAN.finditer(text):
        if iban_mod97(m[0]):
            yield 2, Finding(*m.span(),"IBAN")
    for m in _NUMBER.finditer(text):
        number = re.sub("[ -]","",m[0])
        if ordinary(text,m.start()):
            continue
        if len(number)==12 and number[0] in "23456789" and verhoeff(number):
            yield 2, Finding(*m.span(),"AADHAAR")
        if len(number) in (13,15,16,19) and number[0] in "3456" and luhn(number):
            yield 2, Finding(*m.span(),"PAYMENT_CARD")


def suppress(text, item):
    value = text[item.start:item.end]
    if item.label in _NUMERIC and value.isdecimal() and ordinary(text,item.start):
        return True
    return False


def combine(text, model_spans):
    """Preserve coverage of conflicting spans. Higher priority gives the label."""
    model_spans = tuple(model_spans)
    protected = {m.span() for m in _PLACEHOLDER.finditer(text)}
    headers = [m.span() for m in _HEADER.finditer(text)]
    hits = []
    for item in model_spans:
        if any(a<=item.start and item.end<=b for a,b in headers):
            continue
        if not suppress(text,item):
            hits.append((1,item))
    for rank,item in candidates(text):
        # A checksum can pass by chance. Do not overrule a different model
        # classification or join multiple entities using the checksum alone.
        if rank==2 and any(s.start<item.end and s.end>item.start for s in model_spans):
            continue
        # PAN-shaped licence codes and postal vs banking PINs are ambiguous.
        if item.label in ("PAN","POSTAL_CODE") and any(
                s.start==item.start and s.end==item.end for s in model_spans):
            continue
        hits.append((rank,item))
    ranked = sorted(hits,key=lambda pair:(pair[1].start,-pair[0],-pair[1].end))
    result = []
    for rank,item in ranked:
        if any(a<=item.start and item.end<=b for a,b in protected):
            continue
        if result and item.start<result[-1][1].end:
            old_rank,old = result.pop()
            label = item.label if rank>old_rank else old.label
            item = Finding(old.start,max(item.end,old.end),label)
            rank = max(rank,old_rank)
        result.append((rank,item))
    return tuple(item for _,item in result)


class HybridFilter(PrivacyFilter):
    """All 40 MiniLM labels plus shared local rules. Load once and reuse."""
    def __init__(self,checkpoint,device="cpu"):
        from .minilm import MiniLM
        self.model = MiniLM(checkpoint,device)

    def detect(self,text):
        if not isinstance(text,str):
            raise TypeError("Expected a string")
        return combine(text,self.model.predict([text])[0])
