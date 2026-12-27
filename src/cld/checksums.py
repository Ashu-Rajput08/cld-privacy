"""Local consistency checks. These never verify ownership or issuance."""
import re


def luhn(number):
    if not re.fullmatch(r"[0-9]{12,19}",number) or len(set(number))==1:
        return False
    total = 0
    for i, digit in enumerate(reversed(number)):
        value = int(digit)*(1+i%2)
        total += value-9 if value>9 else value
    return total%10==0


# Verhoeff multiplication and permutation tables.
_D = ("0123456789","1234067895","2340178956","3401289567","4012395678",
      "5987604321","6598710432","7659821043","8765932104","9876543210")
_P = ("0123456789","1576283094","5803796142","8916043527",
      "9453126870","4286573901","2793806415","7046913258")


def verhoeff(number):
    if not re.fullmatch(r"[0-9]+",number):
        return False
    state = 0
    for i,digit in enumerate(reversed(number)):
        state = int(_D[state][int(_P[i%8][int(digit)])])
    return state==0


def iban_mod97(value):
    value = value.replace(" ","").upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}",value):
        return False
    digits = "".join(str(int(c,36)) for c in value[4:]+value[:4])
    return int(digits)%97==1
