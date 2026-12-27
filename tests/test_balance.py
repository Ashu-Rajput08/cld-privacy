import unittest

from training.maskara_languages import language
from training.balance import assign_weights, bio_targets, weighted_loss


class BalanceTests(unittest.TestCase):
    def test_equal_mass_after_subword_splitting(self):
        row = dict(split="train", entities=[
            dict(start=0, end=1, label="A"), dict(start=2, end=3, label="A"),
            dict(start=4, end=7, label="B")])
        assign_weights([row])
        tags, weights = bio_targets(row, [(0,0),(0,1),(2,3),(4,5),(5,7),(8,9)], 2)
        self.assertEqual(tags, [None, "B-A", "B-A", "B-B", "I-B", "O"])
        self.assertEqual(weights, [0, 1.5, 1.5, 1.5, 1.5, 1])
        with self.assertRaises(ValueError):
            assign_weights([dict(row, split="validation")])

    def test_context(self):
        for text, expected in [("Mera naam Jane hai", "hinglish"),
                               ("Name: Jane", "en"), ("Jane", "zxx")]:
            start = text.index("Jane")
            self.assertEqual(language(dict(text=text, entities=[
                dict(start=start, end=start+4)])), expected)
        with self.assertRaises(ValueError):
            language(dict(text="unseen contextual wording", entities=[]))

    def test_weighted_gradient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")
        logits = torch.zeros((1,3,2), requires_grad=True)
        loss = weighted_loss(logits, torch.tensor([[0,0,-100]]),
                             torch.tensor([[1.,3.,0.]]))
        loss.backward()
        self.assertEqual(logits.grad[0,:,0].tolist(), [-.25,-.75,0.])
