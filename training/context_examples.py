"""Contrast ordinary references with sensitive values in four language groups."""
from generate_synthetic import LANGS

LABELS = ("STUDENT_ID","ABHA","OTP","PRAN")
# @ is the only annotated value, # is a non-sensitive number.
TRAIN = [
    ["Student roll number @|विद्यार्थी का रोल नंबर @|student ka roll number @|छात्र का roll number @",
     "Campus student ID @|छात्र पहचान संख्या @|mera student ID @|मेरा student ID @",
     "My enrolment number is @|मेरा छात्र नामांकन क्रमांक @ है|mera college enrolment number @ hai|मेरा college enrolment नंबर @ है",
     "Register student @ for the lab|छात्र क्रमांक @ का प्रयोगशाला में पंजीकरण करें|lab mein student ID @ register karo|लैब के लिए student ID @ दर्ज करें"],
    ["ABHA account @|आभा खाता संख्या @|mera ABHA account @|मेरा ABHA खाता @",
     "Digital health ID @|डिजिटल स्वास्थ्य पहचान संख्या @|health ID number @ hai|स्वास्थ्य की digital ID @",
     "Link the records to ABHA @|रिकॉर्ड को आभा संख्या @ से जोड़ें|records ko ABHA @ se jodo|रिकॉर्ड को ABHA @ से link करें",
     "Ayushman Bharat health account @|आयुष्मान भारत स्वास्थ्य खाता @|Ayushman Bharat ka health account @|आयुष्मान भारत का health account @"],
    ["OTP for login @|प्रवेश का ओटीपी @|login ka OTP @|लॉगिन का OTP @",
     "Verification code @ expires soon|सत्यापन कोड @ जल्द समाप्त होगा|verification code @ jaldi expire hoga|verification कोड @ जल्द समाप्त होगा",
     "Use @ as your one-time password|एक बार के पासवर्ड के लिए @ डालें|ek baar ka password @ daalo|एक बार का password @ डालें",
     "Never share OTP @|ओटीपी @ साझा न करें|OTP @ share mat karo|OTP @ साझा न करें"],
    ["Pension PRAN @|पेंशन का प्रान क्रमांक @|pension ka PRAN @|पेंशन का PRAN @",
     "Permanent retirement account number @|स्थायी सेवानिवृत्ति खाता संख्या @|retirement account ka permanent number @|स्थायी retirement खाता संख्या @",
     "NPS subscriber PRAN @|राष्ट्रीय पेंशन योजना की प्रान संख्या @|NPS ke liye PRAN @|पेंशन योजना का PRAN @",
     "Verify PRAN @ before pension transfer|पेंशन भेजने से पहले प्रान @ जाँचें|pension se pehle PRAN @ check karo|पेंशन से पहले PRAN @ जाँचें"]
]
ORDINARY = [
    "Library book rack #|पुस्तकालय की अलमारी #|library mein rack #|पुस्तकालय में rack #",
    "Shelf code # in the reading room|वाचनालय की शेल्फ संख्या #|reading room ki shelf ka code #|वाचनालय में shelf code #",
    "Classroom #|कक्षा का कमरा #|class ka room #|कक्षा का room #",
    "Course catalogue number #|पाठ्यक्रम सूची क्रमांक #|course list ka number #|पाठ्यक्रम का catalogue number #",
    "Inventory tag #|माल सूची क्रमांक #|stock ka tag #|माल का inventory tag #",
    "Invoice reference #|चालान क्रमांक #|bill ka reference #|चालान का reference #",
    "Order # still awaiting OTP|ऑर्डर # का ओटीपी बाकी है|order # ke liye OTP pending hai|ऑर्डर # का OTP बाकी है",
    "Hospital invoice #|अस्पताल का बिल क्रमांक #|hospital ka bill #|अस्पताल का invoice #",
    "Pension office ticket #|पेंशन कार्यालय की पर्ची #|pension office ka ticket #|पेंशन कार्यालय का ticket #",
    "Parcel reference #|पार्सल क्रमांक #|parcel ka reference #|पार्सल का reference #",
    "Library catalogue item #|ग्रंथ सूची की प्रविष्टि #|library ki book entry #|पुस्तकालय की catalogue entry #",
    "Exam hall #|परीक्षा कक्ष #|exam ka hall #|परीक्षा का hall #",
]
# Separate evaluation prose, never sampled by the training generator.
PROBE = [
    ["The student on the waitlist has roll no. @, seat #.|प्रतीक्षा सूची में छात्र का रोल क्रमांक @ और सीट # है।|waitlist mein roll no @ ki seat # hai|प्रतीक्षा सूची में roll no @ की seat # है",
     "Locker # belongs to student ID @.|लॉकर # वाले छात्र की पहचान संख्या @ है।|locker # wale ka student ID @ hai|लॉकर # वाले छात्र की student ID @ है"],
    ["My ABHA is @ but the lab queue shows #.|मेरी आभा संख्या @ है पर जाँच की कतार में # है।|mera ABHA @ hai par lab queue mein # hai|मेरा ABHA @ है पर lab की कतार में # है",
     "Receipt # lists @ as the ABHA number.|रसीद # पर आभा क्रमांक @ लिखा है।|receipt # par ABHA number @ likha hai|रसीद # पर ABHA number @ है"],
    ["The OTP is @ for booking #.|बुकिंग # के लिए ओटीपी @ है।|booking # ke liye OTP @ aaya hai|बुकिंग # के लिए OTP @ है",
     "For cart # I received @ as a one-time code.|खरीद # के लिए एक बार का कोड @ मिला।|cart # ka one time code @ mila|खरीद # का one time code @ मिला"],
    ["My old statement # shows PRAN @.|पुराने विवरण # पर प्रान संख्या @ है।|purane statement # mein PRAN @ hai|पुराने statement # में PRAN @ है",
     "PRAN @ is missing on pension form #.|पेंशन प्रपत्र # पर प्रान @ नहीं है।|pension form # mein PRAN @ nahi hai|पेंशन form # पर PRAN @ नहीं है"],
    ["Return the atlas to bay # by the librarian's desk.|मानचित्र संग्रह को पुस्तकालय की दराज़ # में लौटाएँ।|library ke counter ke paas drawer # mein atlas rakho|पुस्तकालय के drawer # में atlas रखें",
     "Use classroom projector # for the lecture.|व्याख्यान के लिए कक्षा का प्रोजेक्टर # लगाएँ।|lecture ke liye classroom ka projector # lagao|कक्षा में projector # लगाएँ",
     "The verification message for shipment # is delayed.|खेप # का सत्यापन संदेश देर से आएगा।|shipment # ka verification message late hai|खेप # का verification message देर से आएगा",
     "Clinic purchase order # was cancelled.|चिकित्सालय का खरीद आदेश # रद्द हुआ।|clinic ka purchase order # cancel hua|चिकित्सालय का purchase order # रद्द हुआ",
     "The pension seminar moved to auditorium #.|पेंशन संगोष्ठी सभागार # में होगी।|pension seminar auditorium # mein hoga|पेंशन seminar सभागार # में होगा",
     "The university added shelf # to its archive.|विश्वविद्यालय ने संग्रह में शेल्फ # जोड़ी।|university ne archive mein shelf # jodi|विश्वविद्यालय ने archive में shelf # जोड़ी",
     "Please reconcile invoice # before Monday.|सोमवार से पहले बिल # का मिलान करें।|Monday se pehle invoice # match karo|सोमवार से पहले invoice # मिलाएँ",
     "Warehouse bin # needs more labels.|गोदाम की टोकरी # के लिए और पर्चियाँ चाहिए।|warehouse ke bin # ko labels chahiye|गोदाम के bin # को labels चाहिए"]
]


def make(r,lang,case,index,probe):
    col = LANGS.index(lang)
    def digits(n):
        return "".join(r.choices("0123456789",k=n))
    def phrase(options,i):
        return options[i%len(options)].split("|")[col]
    if probe:
        template = phrase(PROBE[case],index)
    else:
        ordinary = ORDINARY[index%len(ORDINARY)]
        if case<4:
            other = phrase(TRAIN[case],index//len(ORDINARY)+index)
            if case==2 and ordinary==ORDINARY[6]:
                ordinary = ORDINARY[9]
        else:
            other = phrase([p for p in ORDINARY if p!=ordinary],r.randrange(11)).replace("#",digits(r.choice([5,6,12])))
        parts = [ordinary.split("|")[col],other]
        r.shuffle(parts)
        template = r.choice(["; ","\n"," | "," — "]).join(parts)
        if index%5==0:
            template = other if case<4 else ordinary.split("|")[col]
    ordinary_number = digits(r.choice([4,5,6,9,12,14]))
    text = template.replace("#",ordinary_number)
    spans = []
    if case<4:
        value = [r.choice([digits(5),digits(6),"BSC/"+digits(5),"24CS"+digits(4),"STU-"+digits(6)]),
                 r.choice(["-"," ",""]).join([digits(2),digits(4),digits(4),digits(4)]),
                 digits(r.choice([4,6])),digits(12)][case]
        start = text.index("@")
        text = text.replace("@",value)
        spans.append(dict(start=start,end=start+len(value),label=LABELS[case]))
    return dict(text=text,entities=spans,language=lang,split="challenge" if probe else "train",
                source="cld_phase71",components=[f"{'probe' if probe else 'contrast71'}-{case}"])
