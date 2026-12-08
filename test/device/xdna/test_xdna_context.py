import errno, struct, unittest
from types import SimpleNamespace
from unittest.mock import patch
from tinygrad.runtime.support import xdna as x

class FakeBO:
  def __init__(self,owner,device,size,kind,handle):
    self.owner,self.device,self.size,self.kind,self.handle = owner,device,size,kind,handle
    self.address,self.data = 0x100000+handle*0x10000,bytearray(min(size,4096))
  def write(self,data):
    self.data[:len(data)] = data
    self.owner.events.append(('write',self.handle))
  def read(self,size): return bytes(self.data[:size])
  def sync(self,direction,offset=0,size=None): self.owner.events.append(('sync',self.handle,direction,offset,size))
  def close(self):
    if self.handle:
      self.owner.events.append(('close_bo',self.handle,self.device.fd))
      self.handle = 0
    if self in self.device.buffers: self.device.buffers.remove(self)

class TestXDNAContextCache(unittest.TestCase):
  def setUp(self):
    self.events,self.devices,self.bos = [],[],{}
    self.next_context,self.next_buffer,self.sequences = 10,100,{}
    self.create_errors,self.wait_errors = [],[]
    self.config_error,self.exec_error,self.alloc_error_kind = None,None,None
    self.destroy_errors,self.sync_destroy_errors = {},{}
    self.configure_hook = None
    patches = [patch.object(x.platform,'system',return_value='Linux'),patch.object(x.platform,'machine',return_value='x86_64'),
               patch.object(x.os,'open',return_value=777),patch.object(x.os,'close',side_effect=lambda fd:self.events.append(('close_fd',fd))),
               patch.object(x.XDNA,'query',return_value=SimpleNamespace(cols=8,core=SimpleNamespace(row_count=4))),
               patch.object(x.XDNA,'alloc',autospec=True,side_effect=self.allocate),patch.object(x,'ioctl',side_effect=self.ioctl)]
    for p in patches:
      p.start()
      self.addCleanup(p.stop)
    self.addCleanup(self.close_devices)

  def close_devices(self):
    for dev in self.devices:
      try: dev.close()
      except Exception: pass

  def device(self,capacity=2):
    dev = x.XDNA('/fake/accel',context_cache=capacity)
    self.devices.append(dev)
    return dev

  def allocate(self,dev,size,kind=x.SHMEM):
    if kind == self.alloc_error_kind:
      self.events.append(('alloc_fail',kind))
      raise OSError(errno.ENOMEM,'buffer allocation failed')
    self.next_buffer += 1
    bo = FakeBO(self,dev,size,kind,self.next_buffer)
    self.bos[bo.handle] = bo
    dev.buffers.append(bo)
    self.events.append(('alloc',bo.handle,kind))
    return bo

  def ioctl(self,fd,nr,arg,direction=3):
    if nr == 0x40:
      self.events.append(('create',arg.num_tiles))
      if self.create_errors: raise OSError(self.create_errors.pop(0),'create failed')
      self.next_context += 1
      self.events.append(('created',self.next_context,self.next_context+1000))
      return x.CreateContext(handle=self.next_context,syncobj_handle=self.next_context+1000)
    if nr == 0x41:
      self.events.append(('destroy',arg.handle))
      if arg.handle in self.destroy_errors: raise OSError(self.destroy_errors[arg.handle],'destroy failed')
    elif nr == 0xc0:
      self.events.append(('destroy_sync',arg.handle))
      if arg.handle in self.sync_destroy_errors: raise OSError(self.sync_destroy_errors[arg.handle],'syncobj destroy failed')
    elif nr == 0x42:
      self.events.append(('configure',arg.handle))
      if self.configure_hook is not None: self.configure_hook()
      if self.config_error is not None: raise OSError(self.config_error,'configure failed')
    elif nr == 0x46:
      handles = tuple((x.U32*arg.arg_count).from_address(arg.args))
      self.events.append(('execute',arg.hwctx,arg.cmd_handles,handles))
      if self.exec_error is not None: raise OSError(self.exec_error,'execute failed')
      self.sequences[arg.hwctx] = self.sequences.get(arg.hwctx,0)+1
      command = self.bos[arg.cmd_handles]
      header = struct.unpack_from('<I',command.data)[0]
      struct.pack_into('<I',command.data,0,(header&~15)|4)
      return x.ExecCmd(seq=self.sequences[arg.hwctx])
    elif nr == 0xca:
      self.events.append(('wait',x.U32.from_address(arg.handles).value,x.U64.from_address(arg.points).value))
      if self.wait_errors: raise OSError(self.wait_errors.pop(0),'wait failed')
    else: self.fail(f'unexpected ioctl {nr:#x}')
    return arg

  @staticmethod
  def key(name,word=1,columns=1): return name.encode(),struct.pack('<I',word),columns

  def test_capacity_validation_precedes_open(self):
    for capacity in (0,9,-1,True,1.5):
      with self.subTest(capacity=capacity):
        with patch.object(x.os,'open') as opened:
          with self.assertRaises(ValueError): x.XDNA(context_cache=capacity)
          opened.assert_not_called()

  def test_exact_keys_and_lru_hit_promotion(self):
    dev = self.device(2)
    a,b,c = [self.key(n) for n in ('a','b','c')]
    dev.load(*a)
    ca = dev.active
    dev.load(*b)
    cb = dev.active
    before = len(self.events)
    dev.load(bytes(bytearray(a[0])),bytes(bytearray(a[1])),a[2])
    self.assertIs(dev.active,ca)
    self.assertEqual(len(self.events),before)
    self.assertEqual(list(dev.contexts),[b,a])
    old_handle,old_sync = cb.handle,cb.syncobj
    old_buffers = [buf.handle for buf in cb.buffers]
    dev.load(*c)
    self.assertEqual(list(dev.contexts),[a,c])
    events = self.events[before:]
    self.assertLess(events.index(('destroy',old_handle)),events.index(('destroy_sync',old_sync)))
    self.assertEqual([e[1] for e in events if e[0] == 'close_bo'],old_buffers[::-1])
    self.assertLess(max(i for i,e in enumerate(events) if e[0] == 'close_bo'),next(i for i,e in enumerate(events) if e[0] == 'create'))
    self.assertTrue(all(buf.handle for buf in ca.buffers))

  def test_pdi_instructions_and_columns_all_participate_in_key(self):
    dev = self.device(4)
    keys = [self.key('a'),self.key('b'),self.key('a',2),self.key('a',1,2)]
    for key in keys: dev.load(*key)
    self.assertEqual(list(dev.contexts),keys)
    self.assertEqual([e[1] for e in self.events if e[0] == 'create'],[4,4,4,8])
    self.assertEqual(len({ctx.handle for ctx in dev.contexts.values()}),4)

  def test_invalid_load_input_never_reaches_driver(self):
    dev = self.device()
    pdi,instructions,_ = self.key('a')
    cases = ((b'',instructions,1),(pdi,b'',1),(pdi,b'123',1),('a',instructions,1),
             (bytearray(pdi),instructions,1),(pdi,bytearray(instructions),1),
             (pdi,instructions,True),(pdi,instructions,0),(pdi,instructions,9),(pdi,instructions,1.0))
    for args in cases:
      with self.subTest(args=args):
        before = len(self.events)
        with self.assertRaises(ValueError): dev.load(*args)
        self.assertEqual(len(self.events),before)
        self.assertFalse(dev.contexts)
        self.assertIsNone(dev.pending)

  def test_reactivated_context_uses_own_command_instructions_and_timeline(self):
    dev = self.device()
    a,b = self.key('a'),(b'b',struct.pack('<2I',2,3),1)
    dev.load(*a)
    ca = dev.active
    dev.run([])
    dev.load(*b)
    cb = dev.active
    dev.run([])
    dev.load(*a)
    self.wait_errors = [errno.EINTR]
    dev.run([])
    self.assertEqual([e[1:] for e in self.events if e[0] == 'execute'],
                     [(ctx.handle,ctx.command.handle,(ctx.instructions.handle,)) for ctx in (ca,cb,ca)])
    self.assertEqual([e[1:] for e in self.events if e[0] == 'wait'],[(ca.syncobj,1),(cb.syncobj,1),(ca.syncobj,2),(ca.syncobj,2)])
    for ctx in (ca,cb):
      self.assertEqual(struct.unpack_from('<QI',ctx.command.data,16),(ctx.instructions.address,ctx.instruction_words))

  def test_two_views_use_positional_addresses_and_one_gem_reservation(self):
    dev = self.device()
    dev.load(*self.key('a'))
    a,b = dev.alloc(4096),dev.alloc(4096)
    for invalid in ([],[(0,8),(0,8),(4092,8)],[(0,8),(0,8),(-4,8)],[(2,8),(0,8),(0,8)]):
      with self.assertRaisesRegex(ValueError,'DMA argument view'): dev.run([a,b,a],views=invalid)
    self.events.clear()
    dev.run([a,b,a,a],views=[(12,16),(20,32),(64,16),(12,16)])
    self.assertEqual(struct.unpack_from('<QQQQ',dev.active.command.data,28),(a.address+12,b.address+20,a.address+64,a.address+12))
    self.assertEqual([e[-1] for e in self.events if e[0]=='execute'],[(dev.active.instructions.handle,a.handle,b.handle)])
    self.assertEqual([e[1:] for e in self.events if e[0]=='sync'],
                     [(bo.handle,direction,off,size) for direction in (x.TO_DEVICE,x.FROM_DEVICE)
                      for bo,off,size in ((a,12,16),(b,20,32),(a,64,16))])

  def test_resource_pressure_retry_is_bounded_by_idle_entries(self):
    dev = self.device(4)
    a,b,c = [self.key(n) for n in ('a','b','c')]
    dev.load(*a)
    dev.load(*b)
    before = len(self.events)
    self.create_errors = [errno.EINVAL,errno.ENOSPC]
    dev.load(*c)
    events = self.events[before:]
    self.assertEqual(sum(e[0] == 'create' for e in events),3)
    self.assertEqual(sum(e[0] == 'destroy' for e in events),2)
    self.assertEqual(list(dev.contexts),[c])
    self.create_errors = [errno.EBUSY,errno.ENOMEM,errno.EINVAL]
    before = len(self.events)
    with self.assertRaises(OSError): dev.load(*a)
    self.assertEqual(sum(e[0] == 'create' for e in self.events[before:]),2)
    self.assertEqual(self.create_errors,[errno.EINVAL])
    self.assertFalse(dev.contexts)
    self.assertIsNone(dev.pending)

  def test_config_failure_never_publishes_or_retries_create(self):
    dev = self.device(4)
    a,b = self.key('a'),self.key('b')
    dev.load(*a)
    def during_config():
      self.assertNotIn(b,dev.contexts)
      self.assertIsNotNone(dev.pending)
      self.assertTrue(dev.pending.handle)
    self.configure_hook = during_config
    self.config_error = errno.EINVAL
    before = len(self.events)
    with self.assertRaises(OSError): dev.load(*b)
    self.assertEqual(sum(e[0] == 'create' for e in self.events[before:]),1)
    self.assertFalse(dev.contexts)
    self.assertIsNone(dev.active)
    self.assertIsNone(dev.pending)
    self.assertEqual(dev.buffers,[dev.heap])

  def test_partial_initialization_unwinds_instruction_and_command_allocation_failures(self):
    for stage in ('instructions','command'):
      with self.subTest(stage=stage):
        self.configure_hook,self.alloc_error_kind = None,None
        dev = self.device()
        dev.load(*self.key('a'))
        if stage == 'instructions': self.configure_hook = lambda:setattr(self,'alloc_error_kind',x.DEV)
        else: self.alloc_error_kind = x.CMD
        before = len(self.events)
        with self.assertRaises(OSError): dev.load(*self.key('b'))
        events = self.events[before:]
        self.assertEqual(sum(e[0] == 'create' for e in events),1)
        pending_handle = next(e[1] for e in events if e[0] == 'created')
        self.assertIn(('configure',pending_handle),events)
        allocated = [e[1] for e in events if e[0] == 'alloc']
        self.assertEqual(len(allocated),1 if stage == 'instructions' else 2)
        destroyed = events.index(('destroy',pending_handle))
        for handle in allocated:
          closed = next(i for i,e in enumerate(events) if e[0] == 'close_bo' and e[1] == handle)
          self.assertGreater(closed,destroyed)
        self.assertFalse(dev.contexts)
        self.assertIsNone(dev.active)
        self.assertIsNone(dev.pending)
        self.assertEqual(dev.buffers,[dev.heap])

  def test_execute_failure_does_not_retry_or_leave_cached_contexts(self):
    dev = self.device()
    for name in ('a','b'): dev.load(*self.key(name))
    self.exec_error = errno.EINVAL
    before = len(self.events)
    with self.assertRaises(OSError): dev.run([])
    events = self.events[before:]
    self.assertEqual(sum(e[0] == 'execute' for e in events),1)
    self.assertFalse(any(e[0] in ('create','wait') for e in events))
    self.assertFalse(dev.contexts)
    self.assertIsNone(dev.active)
    self.assertIsNone(dev.pending)

  def test_create_timeout_and_device_loss_do_not_retry(self):
    for error in (errno.ETIME,errno.ENODEV):
      with self.subTest(error=error):
        dev = self.device(4)
        dev.load(*self.key('a'))
        before = len(self.events)
        self.create_errors = [error]
        with self.assertRaises(OSError): dev.load(*self.key('b'))
        self.assertEqual(sum(e[0] == 'create' for e in self.events[before:]),1)
        self.assertFalse(dev.contexts)
        self.assertIsNone(dev.pending)

  def test_wait_timeout_invalidates_every_cached_context(self):
    dev = self.device()
    for name in ('a','b'): dev.load(*self.key(name))
    before = len(self.events)
    self.wait_errors = [errno.ETIME]
    with self.assertRaises(OSError): dev.run([])
    self.assertFalse(dev.contexts)
    self.assertIsNone(dev.active)
    self.assertIsNone(dev.pending)
    self.assertEqual(sum(e[0] == 'destroy' for e in self.events[before:]),2)
    self.assertEqual(dev.buffers,[dev.heap])
    with self.assertRaisesRegex(RuntimeError,'no kernel'): dev.run([])

  def test_failed_unload_cannot_reactivate_half_destroyed_context(self):
    dev = self.device()
    key = self.key('a')
    dev.load(*key)
    ctx = dev.active
    syncobj = ctx.syncobj
    self.sync_destroy_errors[syncobj] = errno.EIO
    with self.assertRaises(ExceptionGroup): dev.unload()
    self.assertEqual(ctx.handle,0)
    self.assertIsNone(dev.active)
    before = len(self.events)
    with self.assertRaisesRegex(RuntimeError,'cleanup'): dev.load(*key)
    self.assertEqual(len(self.events),before)
    self.sync_destroy_errors.clear()
    dev.close()
    self.assertEqual(dev.fd,-1)
    self.assertFalse(dev.buffers)
    self.assertFalse(dev.contexts)

  def test_close_attempts_all_entries_and_closes_fd_before_unsafe_buffers(self):
    dev = self.device()
    for name in ('a','b'): dev.load(*self.key(name))
    first,second = dev.contexts.values()
    first_handle,second_handle = first.handle,second.handle
    unsafe = {bo.handle for bo in first.buffers}
    self.destroy_errors[first_handle] = errno.EIO
    before = len(self.events)
    with self.assertRaises(ExceptionGroup): dev.close()
    events = self.events[before:]
    self.assertIn(('destroy',first_handle),events)
    self.assertIn(('destroy',second_handle),events)
    fd_closed = events.index(('close_fd',777))
    for i,event in enumerate(events):
      if event[0] == 'close_bo' and event[1] in unsafe:
        self.assertGreater(i,fd_closed)
        self.assertEqual(event[2],-1)
    self.assertEqual(dev.fd,-1)
    self.assertFalse(dev.contexts)
    self.assertFalse(dev.buffers)
    self.assertIsNone(dev.active)
    self.assertIsNone(dev.pending)
    before = len(self.events)
    dev.close()
    self.assertEqual(len(self.events),before)

if __name__ == '__main__': unittest.main()
