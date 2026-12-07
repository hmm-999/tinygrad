import copy, json, unittest
from extra.xdna.window_bench import kernel_uops
from test.device.xdna import test_xdna
from tinygrad import Context, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import Target
from tinygrad.renderer import TinyELF
from tinygrad.renderer.xdna import XDNARenderer
from tinygrad.renderer.xdna_matvec import match_matvec, validate_matvec
from tinygrad.renderer.xdna_window import evaluate
from tinygrad.runtime.ops_xdna import XDNAProgram
from tinygrad.uop.ops import Ops, UOp

class TestXDNAMatvec(unittest.TestCase):
  def setUp(self):
    self.ops = kernel_uops('attention')
    self.meta = match_matvec(self.ops)

  def test_selection_and_group_addresses(self):
    g = self.meta['matvec']
    self.assertEqual(g['shape'],[9,64,1024])
    self.assertEqual(g['roles'],[1,2,0,3])
    for h in range(9):
      self.assertEqual([evaluate(b,(),(h,)) for b in g['bases']],[h*1024,(3+h//3)*1024*64])
    renderer = XDNARenderer.__new__(XDNARenderer)
    renderer.target = Target('XDNA')
    for enabled,kind in ((0,'window'),(1,'matvec')):
      with Context(XDNA_MATVEC=enabled): self.assertIn(kind,json.loads(renderer.render(self.ops)))

  def test_only_exact_reductions_match(self):
    h,col,t = [u for u in self.ops if u.op is Ops.RANGE]
    init,update,out = [u for u in self.ops if u.op is Ops.STORE]
    pos = next(u for u in self.ops if u.op is Ops.PARAM and u.dtype == dtypes.int32)
    val,cache = update.src[1].src[1].src
    for node,replacement in ((init.src[1],UOp.const(-0.0,dtypes.float32)), (t.src[0],pos.const_like(1024)), (t.src[0],pos+2),
                             (out.src[0],out.src[0].src[0].index(col*9+h)), (cache.src[0],cache.src[0].src[0].index(t*63+col)),
                             (update.src[1],update.src[1]+val), (update.src[1].src[1],cache*val)):
      with self.subTest(node=node.op,replacement=replacement.op):
        self.assertIsNone(match_matvec([u.substitute({node:replacement},walk=True) for u in self.ops]))

  def test_invalid_packet_and_address_metadata(self):
    for field,key,value in (('matvec','roles',[1,1,0,3]),('matvec','roles',[True,2,0,3]),('matvec','shape',[9,64,1025]),
                            ('matvec','bases',[['axis',1],0]),('matvec','bases',[['arg',3],0]),('matvec','bases',[0,-1]),
                            ('matvec','bases',[0,5*1024*64+1]),(None,'batch',17),(None,'size',128),(None,'output_size',127),
                            (0,'buffer_size',2300),(3,'buffer_size',8),(1,'write',True)):
      meta = copy.deepcopy(self.meta)
      target = meta if field is None else meta['params'][field] if isinstance(field,int) else meta[field]
      target[key] = value
      with self.subTest(key=key,value=value), self.assertRaises(ValueError): validate_matvec(meta)

  def test_signature_checks_operand_type_and_space(self):
    lib = test_xdna.TestXDNACompilerContract.executable(self.meta)
    params = [(p.arg.name,p.addrspace,p.dtype,p._shape) for p in self.ops if p.op is Ops.PARAM]
    for i,space,dtype in ((0,AddrSpace.GLOBAL,dtypes.int32),(1,AddrSpace.REG,dtypes.float32),(3,AddrSpace.ALU,dtypes.float32)):
      signature = params.copy()
      name,_,_,shape = params[i]
      signature[i] = (name,space,dtype,shape)
      with self.subTest(i=i), self.assertRaisesRegex(ValueError,'signature'):
        XDNAProgram(None,TinyELF(lib,'attention',Target('XDNA'),tuple(signature)))
