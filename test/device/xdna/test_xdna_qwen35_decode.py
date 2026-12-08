import unittest
import numpy as np
from extra.xdna.qwen35_decode import replay

class TestQwen35Generation(unittest.TestCase):
  def test_greedy_feedback_and_reset(self):
    class Model:
      prompt_embeddings = (12,15)
      def __init__(self): self.calls = []
      def embedding(self,token): return token
      def step(self,x,pos):
        self.calls.append((x,pos))
        return (x,pos)
      def logits(self,hidden):
        scores = np.zeros(248320,dtype=np.float32)
        scores[{(15,1):37,(37,2):48}[hidden]] = 1.
        return scores

    class Tokenizer:
      def is_end(self,token): return token==48

    model = Model()
    for _ in range(2):
      ids,scores,timing = replay(model,Tokenizer(),4,True)
      self.assertEqual(ids,[37,48])
      self.assertEqual([int(s.argmax()) for s in scores],ids)
      self.assertEqual(len(timing['decode_step_s']),1)
    self.assertEqual(model.calls,[(12,0),(15,1),(37,2)]*2)
