"""Training-only contrast examples. All values are fictional."""
import string
from generate_synthetic import LANGS, values

# Parallel English, Hindi, Roman Hindi and mixed-script wording.
FIELDS = {
    "NATIONAL_ID": [
        "SSN|सामाजिक सुरक्षा संख्या|SSN number|अमेरिकी SSN",
        "Social Security number|अमेरिकी सामाजिक सुरक्षा नंबर|US ka social security number|Social Security नंबर",
        "US taxpayer SSN|करदाता की एसएसएन|taxpayer ka SSN|करदाता का SSN"],
    "AADHAAR": ["Aadhaar number|आधार संख्या|Aadhaar sankhya|Aadhaar नंबर",
                "UIDAI ID|आधार कार्ड नंबर|mera Aadhaar ID|मेरा Aadhaar ID"],
    "DRIVING_LICENSE": ["Driving licence|ड्राइविंग लाइसेंस|driving licence ka number|ड्राइविंग licence",
                        "DL number|चालक लाइसेंस संख्या|DL ka number|DL संख्या",
                        "Driver license ID|वाहन चालक लाइसेंस|driver ka licence|चालक का licence"],
    "API_KEY": ["API key|एपीआई कुंजी|API ki key|एपीआई key",
                "X-API-Key|सेवा की एपीआई कुंजी|service ki API key|सेवा की API key"],
    "ACCESS_TOKEN": ["Access token|एक्सेस टोकन|access ka token|ऐक्सेस token",
                     "OAuth token|प्रवेश टोकन|login ka access token|लॉगिन का access token",
                     "Bearer token|बेयरर टोकन|mera bearer token|मेरा bearer token"],
    "PERSON": ["Recipient|प्राप्तकर्ता|paane wale ka naam|प्राप्तकर्ता का name",
               "Signed by|हस्ताक्षरकर्ता|sign karne wale ka naam|हस्ताक्षर करने वाले का name"],
    "ADDRESS": ["Delivery address|वितरण का पता|delivery ka pata|डिलीवरी address",
                "Home address|घर का पता|ghar ka address|घर का address"],
    "POSTAL_CODE": ["Postal code|डाक सूचकांक|postal code|डाक code"],
    "CVV": ["Card security code|कार्ड सुरक्षा कोड|card ka CVV|कार्ड का CVV",
            "CVV|कार्ड सत्यापन कोड|card ka security code|कार्ड security code"],
}
INTRO = [
    "Please verify|जाँच करें|Check kar lo|कृपया verify करें",
    "Updated record|बदला हुआ रिकॉर्ड|Naya record|नया record",
    "Missing from the receipt|रसीद में छूटा|Receipt se chhoot gaya|रसीद से missing",
    "Customer copy|ग्राहक की प्रति|Customer ki copy|ग्राहक की copy",
    "The form shows|फ़ॉर्म पर लिखा है|Form par likha hai|Form पर लिखा है",
    "For correction|सुधार के लिए|Correction ke liye|सुधार के लिए note",
]
ORDINARY = [
    "Order reference|ऑर्डर क्रमांक|order ka reference|ऑर्डर reference",
    "Invoice number|बिल संख्या|bill ka number|बिल number",
    "Ticket ID|शिकायत क्रमांक|ticket ka number|शिकायत ID",
    "Shipment tracking number|पार्सल क्रमांक|parcel ka tracking number|पार्सल tracking number",
    "Batch serial|बैच क्रमांक|batch ka serial|बैच serial",
]
NEG = [
    "Page # of the report|रिपोर्ट का पृष्ठ #|report ka page #|रिपोर्ट का page #",
    "HTTP status #|एचटीटीपी स्थिति #|HTTP ka status #|HTTP स्थिति #",
    "# items in stock|भंडार में # वस्तुएँ|stock mein # items|स्टॉक में # items",
    "Room capacity #|कमरे की क्षमता #|kamre ki capacity #|कमरे की capacity #",
    "Build # passed|संस्करण # सफल रहा|build # pass hua|Build # सफल रहा",
    "Chapter # covers city planning|अध्याय # में नगर योजना है|chapter # mein city planning hai|अध्याय # में city planning है",
]
PLACES = ["Pune|पुणे","Jaipur|जयपुर","Bhopal|भोपाल","Delhi|दिल्ली","Lucknow|लखनऊ","Kochi|कोच्चि"]
CASES = [("NATIONAL_ID",), ("NATIONAL_ID","AADHAAR"), ("DRIVING_LICENSE",),
         ("DRIVING_LICENSE","NATIONAL_ID"), ("API_KEY","ACCESS_TOKEN"),
         ("ACCESS_TOKEN",), ("CVV",), ("PERSON","ADDRESS","POSTAL_CODE"),
         ("ADDRESS",), (), (), ()]


def example(r,lang,case):
    col = LANGS.index(lang)
    def pick(options):
        return r.choice(options).split("|")[col]
    def digits(n):
        return "".join(r.choices(string.digits,k=n))
    def opaque():
        return "".join(r.choices(string.ascii_letters+string.digits+"_-",k=r.choice([16,20,24,32])))
    def ssn():
        return r.choice([""," ","-"]).join([r.choice(["000","9"+digits(2),"666"]),digits(2),digits(4)])
    def place():
        return r.choice(PLACES).split("|")[int(lang in ("hi","mixed"))]
    sample = values(r,lang)
    # Use identical value distributions for both labels so the cue matters.
    region = r.choice(["KA","RJ","MH","UP","TN","DL"])
    sample.update(NATIONAL_ID=ssn(), ACCESS_TOKEN=opaque(), API_KEY=opaque(),
                  DRIVING_LICENSE=r.choice(["","-"]).join([region,digits(4),digits(6)]))
    if r.random()<.4:
        sample["DRIVING_LICENSE"]=region+digits(2)+str(r.randrange(2000,2025))+digits(7)
    if r.random()<.7:
        number = str(r.randrange(1,999))
        road = r.choice(["नील मार्ग","कल्पना पथ","नमूना गली"] if lang=="hi" else
                        ["Example Street","Kalpana Marg","Namuna Lane","Blue Park Road"])
        sample["ADDRESS"] = number+" "+road+r.choice(["",", "+place()])
    fields = []
    for label in CASES[case]:
        cue = pick(FIELDS[label])+r.choice([" = ",": "," — "," "])
        if label=="ACCESS_TOKEN" and lang=="en" and r.random()<.35:
            cue = "Authorization: Bearer "
        fields.append((cue,label))
    ordinary = pick(ORDINARY)+": "+digits(r.choice([9,10,12]))
    count = pick(NEG).replace("#",str(r.randrange(100,600)))
    if case==9:
        fields = [(ordinary,None),(count,None)]
    elif case==10:
        fields = [(pick(["Weather in |मौसम का शहर |mausam ka shehar |मौसम का city "])+place(),None),
                  (pick(["Forecast for day |पूर्वानुमान दिन |forecast din |forecast दिन "])+str(r.randint(1,30)),None)]
    elif case==11:
        fields = [(pick(["City council meeting in |नगर परिषद की बैठक |nagar parishad meeting in |नगर परिषद meeting in "])+place(),None),
                  (count,None)]
    elif r.random()<.45 or case==6:
        fields.append((count if case==6 else ordinary,None))
    r.shuffle(fields)
    text = ""
    if r.random()<.5:
        heading = pick(["Version|संस्करण|Sanskaran|Version क्रमांक",
                        "Page|पृष्ठ|Panna|Page संख्या",
                        "Section|अनुभाग|Hissa|Section क्रमांक",
                        "Update|अद्यतन|Sudhaar|Update संख्या",
                        "Review|समीक्षा|Samiksha|Review संख्या",
                        "Change request|परिवर्तन अनुरोध|Parivartan|Change अनुरोध",
                        "Form|प्रपत्र|Form sankhya|Form संख्या"])
        text = heading+" "+str(r.randrange(10,500))+r.choice([" / "," — "," | ","\n"])
    elif r.random()<.45:
        text = pick(INTRO)+r.choice([": ","\n"," / "])
    entities = []
    for i,(cue,label) in enumerate(fields):
        text += (r.choice(["; ","\n"," | ",", "]) if i else "") + cue
        if label:
            val = sample[label]
            entities.append(dict(start=len(text),end=len(text)+len(val),label=label))
            text += val
    return dict(text=text,entities=entities,language=lang,source="cld_phase7",split="train",
                components=[f"contrast-{case}"])
