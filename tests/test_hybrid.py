import unittest

from cld import Finding, HybridFilter
from cld.checksums import iban_mod97, luhn, verhoeff
from cld.hybrid import combine
from cld.minilm import decode


class Phase8Tests(unittest.TestCase):
    def test_checksum_vectors(self):
        self.assertTrue(luhn("4111111111111111"))
        self.assertFalse(luhn("4111111111111112"))
        self.assertFalse(luhn("0000000000000000"))
        self.assertTrue(verhoeff("2363"))
        self.assertFalse(verhoeff("2364"))
        self.assertTrue(iban_mod97("GB82 WEST 1234 5698 7654 32"))
        self.assertFalse(iban_mod97("GB83 WEST 1234 5698 7654 32"))

    def test_format_and_checksums(self):
        for value,label in [("4111 1111 1111 1111","PAYMENT_CARD"),
                            ("2345 6789 0124","AADHAAR"),
                            ("GB82WEST12345698765432","IBAN"),
                            ("ABCPD1234X","PAN"),("ABCD0123456","IFSC"),
                            ("192.0.2.45","IP_ADDRESS"),("mira@example.org","EMAIL")]:
            self.assertEqual(combine(value,[]),(Finding(0,len(value),label),))
        for value in ("4111111111111112","234567890125","999.123.1.2","HTTP 404"):
            self.assertFalse(combine(value,[]))

    def test_conflict_and_invalid_checksum(self):
        account = Finding(0,12,"BANK_ACCOUNT")
        self.assertEqual(combine("234567890124",[account]),(account,))
        self.assertEqual(combine("234567890125",[account]),(account,))
        self.assertEqual(combine("Aadhaar: 234567890125",[])[0].label,"AADHAAR")

    def test_sensitive_and_ordinary_numbers(self):
        for text in ("Ticket 471283","शेल्फ 471283","classroom 471283"):
            self.assertFalse(combine(text,[Finding(len(text)-6,len(text),"STUDENT_ID")]))
        for text,label in [("ओटीपी 4123","OTP"),("PRAN: 123456789123","PRAN"),
                           ("Roll no. 24CS1245","STUDENT_ID"),("ABHA 12-1234-5678-9012","ABHA"),
                           ("Authorization: Bearer SampleToken123456","ACCESS_TOKEN")]:
            self.assertEqual(combine(text,[])[0].label,label)

    def test_overlap_preserves_coverage(self):
        self.assertEqual(combine("abcdefg",[Finding(0,4,"PERSON"),Finding(3,7,"ADDRESS")]),
                         (Finding(0,7,"PERSON"),))

    def test_offsets_and_orphan(self):
        self.assertEqual(decode(" Mira x",[(0,5,"I-PERSON"),(5,7,"B-PERSON")]),
                         (Finding(1,5,"PERSON"),Finding(6,7,"PERSON")))

    def test_placeholders(self):
        class Stub:
            def predict(self,texts):
                return [()]
        h = HybridFilter.__new__(HybridFilter)
        h.model = Stub()
        text = "[OTP_1] OTP 1234, OTP 1234 and CVV 1234"
        r = h.protect(text)
        self.assertEqual(r.text,"[OTP_1] OTP [OTP_2], OTP [OTP_2] and CVV [CVV_1]")
        self.assertNotIn("1234",repr(r))
        self.assertEqual(h.protect(r.text).text,r.text)
