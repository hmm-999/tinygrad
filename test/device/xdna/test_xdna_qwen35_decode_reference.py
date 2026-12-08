import pathlib, unittest
from unittest.mock import Mock, patch
import numpy as np
from extra.xdna import qwen35_decode_reference as ref

class TestQwen35DecodeReference(unittest.TestCase):
  def test_history_and_position_order(self):
    # The tiny stand-ins retain the last input to each layer. Compare the reference's
    # layer-at-a-time traversal with a token-at-a-time decode keeping all 24 states.
    path,tokens = pathlib.Path('model.q4nx'),(4,2,8,16)
    def load(path,token_ids,depth):
      layers = [{'q' if (i+1)%4==0 else 'qkv':i+1} for i in range(depth)]
      return layers,np.array(token_ids,dtype=np.float32)[:,None]
    def recur(w,x,conv,state):
      return {'output':(x+w['qkv']+conv.flat[0]+state.flat[0])/2,'conv_state':x.copy(),'recurrent_state':x/2}
    def attend(w,x,kv):
      previous = kv.ravel()[-1] if kv.size else 0
      return {'output':(x+w['q']-previous)/2,'kv_cache':x.copy()}
    expected,history = [],np.zeros(24)
    for token in tokens[:3]:
      value = token
      for i,previous in enumerate(history.copy()):
        history[i] = value
        value = (value+i+1-previous)/2 if (i+1)%4==0 else (value+i+1+1.5*previous)/2
      expected.append(value)
    mock_load = Mock(side_effect=load)
    mock_head = Mock(side_effect=lambda path,x:x)
    with patch.multiple(ref,load_qwen35_prefix=mock_load,dense_block_weights=lambda w:w,block_reference_step=recur,
                        full_attention_reference_step=attend,qwen35_logits_reference=mock_head):
      result = ref.qwen35_decode_reference(path,tokens,(2,0,2))
    np.testing.assert_array_equal(result[:,0],np.array(expected)[[2,0,2]])
    self.assertEqual(mock_head.call_args.args[1].shape,(2,1))
    mock_load.assert_called_once_with(path,tokens[:3],depth=24)

  def test_empty_and_invalid_positions(self):
    path = pathlib.Path('missing.q4nx')
    self.assertEqual(ref.qwen35_decode_reference(path,(42,),()).shape,(0,248320))
    for wanted in ((-1,),(1,),(False,)):
      with self.subTest(wanted=wanted),self.assertRaisesRegex(ValueError,'position'):
        ref.qwen35_decode_reference(path,(42,),wanted)
