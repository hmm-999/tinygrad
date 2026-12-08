"""Losslessly repack FastFlowLM's Qwen3-0.6B-NPU2 Q4_1 weights for a matched tinygrad benchmark.

  python -m extra.xdna.qwen3_q4nx_to_gguf model.q4nx Qwen_Qwen3-0.6B-BF16.gguf qwen3-flm-Q4_1.gguf

The second input supplies the GGUF v3 tensor directory, model and tokenizer metadata from
bartowski/Qwen_Qwen3-0.6B-GGUF. Only its first 5,951,622 bytes are read. All weights come from the
first input. The tool verifies the published source weights, reference header, every resulting tensor,
and final GGUF digest before publishing to a new output path. This layout is specific to this checkpoint.
"""
import argparse, hashlib, io, json, os, pathlib, re, struct, tempfile
import numpy as np
from tinygrad.helpers import round_up
from tinygrad.llm.gguf import read_int32, read_str, read_uint32, read_uint64, readers

SOURCE_SHA256 = 'db8dec4dff653817218ff920c5d25d28d1805512906485e654f03980053fa667'
HEADER_LENGTH = 5951622
HEADER_SHA256 = 'f19003b17014229dc731c4d2cc6140d04fae819c125bb408feb7c7fa8d070cb1'
OUTPUT_SHA256 = '3f721d3220e83568c5bd59a415f5074d0e8ddf504e19f0da8297f259ad135cc4'

BLOCK_NAMES = {
  'self_attn.q_proj':'attn_q', 'self_attn.k_proj':'attn_k', 'self_attn.v_proj':'attn_v', 'self_attn.o_proj':'attn_output',
  'self_attn.q_norm':'attn_q_norm', 'self_attn.k_norm':'attn_k_norm', 'input_layernorm':'attn_norm', 'post_attention_layernorm':'ffn_norm',
  'mlp.down_proj':'ffn_down', 'mlp.up_proj':'ffn_up', 'mlp.gate_proj':'ffn_gate'}
MODEL_NAMES = {'model.norm.weight':'output_norm.weight', 'model.embed_tokens.weight':'token_embd.weight', 'lm_head.weight':'output.weight'}

def gguf_name(name):
  if layer:=re.fullmatch(r'model\.layers\.(\d+)\.(.*)\.weight',name): return f'blk.{layer[1]}.{BLOCK_NAMES[layer[2]]}.weight'
  return MODEL_NAMES[name]

def string(value):
  data = value.encode()
  return struct.pack('<Q',len(data))+data

def read_header(f):
  if f.read(4) != b'GGUF' or read_uint32(f) != 3: raise ValueError('expected GGUF v3')
  tensor_count,metadata_count = read_uint64(f),read_uint64(f)
  metadata,entries = {},{}
  for _ in range(metadata_count):
    start = f.tell()
    key = read_str(f)
    readers[read_int32(f)](f)
    end = f.tell()
    f.seek(start)
    metadata[key] = f.read(end-start)
  for _ in range(tensor_count):
    name = read_str(f)
    shape = tuple(read_uint64(f) for _ in range(read_uint32(f)))[::-1]
    entries[name] = (shape, read_int32(f), read_uint64(f))
  return metadata,entries

def repack(source, rows, cols):
  # Vendor Qwen3 packing uses a 32 × 256 tile with two consecutive 16-row nibble planes.
  # See FLM_Q4NX_Converter/q4nx/model_converter.py::_pack_q4nx and configs/qwen3.json.
  p,q = rows//32,cols//256
  tiles = source.reshape(p,q,5120)
  def scale_plane(offset):
    bits = np.ascontiguousarray(tiles[:,:,offset:offset+512]).view('<u2').reshape(p,q,8,32)
    fp32 = (bits.astype(np.uint32)<<16).view('<f4')
    fp16 = fp32.astype('<f2')
    if not np.array_equal(fp16.astype('<f4').view('<u4'),fp32.view('<u4')): raise ValueError('Q4NX scale or minimum loses precision in GGUF')
    return fp16.transpose(0,3,1,2).reshape(rows,-1,1).view(np.uint8)
  packed = tiles[:,:,1024:].reshape(p,q,2,256,8)
  pairs = np.stack((packed&15,packed>>4),axis=-1)
  codes = pairs.transpose(0,2,4,5,1,3).reshape(rows,cols//32,32)
  blocks = np.empty((rows,cols//32,20),np.uint8)
  blocks[:,:,:2],blocks[:,:,2:4] = scale_plane(0),scale_plane(512)
  blocks[:,:,4:] = codes[:,:,:16] | (codes[:,:,16:]<<4)
  return blocks

def verify_quant(gguf, source, rows, cols):
  # Independent readback. Address each original element by its row and column.
  tiles = source.reshape(rows//32,cols//256,5120)
  col = np.arange(cols)
  groups = col[::32]
  blocks = gguf.reshape(rows,cols//32,20)
  for row in range(rows):
    tile = tiles[row//32]
    byte = 1024+(row%32//16*256+col%256)*8+row%16//2
    source_codes = (tile[col//256,byte]>>((row%2)*4))&15
    qs = blocks[row,:,4:]
    result_codes = np.concatenate((qs&15,qs>>4),axis=-1).reshape(-1)
    if not np.array_equal(source_codes,result_codes): raise ValueError('Q4_1 code mismatch')
    index = (groups%256//32*32+row%32)*2
    for src,dest in ((0,0),(512,2)):
      low = tile[groups//256,src+index].astype(np.uint32)
      high = tile[groups//256,src+index+1].astype(np.uint32)
      bits = (low | (high<<8))<<16
      fp = np.ascontiguousarray(blocks[row,:,dest:dest+2]).view('<f2').reshape(-1).astype('<f4')
      if not np.array_equal(bits,fp.view('<u4')): raise ValueError('Q4_1 scale or minimum mismatch')

def write_verified(f, metadata, reference_tensors, entries, raw, source_base):
  descriptors, tensors, offset = bytearray(), [], 0
  for source_name,entry in entries.items():
    name = gguf_name(source_name)
    shape = reference_tensors[name][0]
    start,end = entry['data_offsets']
    size = end-start
    if entry['dtype']=='BF16':
      typ = 30
      if tuple(entry['shape']) != shape or size != np.prod(shape)*2: raise ValueError(f'bad BF16 dimensions for {name}')
    else:
      typ = 3
      rows,cols = shape
      if entry['dtype']!='I8' or rows%32 or cols%256 or entry['shape']!=[rows//32*(cols//256),5120] or size!=rows*cols*20//32:
        raise ValueError(f'bad tiled Q4_1 dimensions for {name}')
    descriptors += string(name)+struct.pack('<I',len(shape))+b''.join(struct.pack('<Q',v) for v in reversed(shape))+struct.pack('<IQ',typ,offset)
    tensors.append((name,shape,typ,source_base+start,size,offset))
    offset = round_up(offset+size,32)
  if {t[0] for t in tensors} != set(reference_tensors): raise ValueError('tensor directories differ')
  metadata['general.file_type'] = string('general.file_type')+struct.pack('<II',4,3)
  metadata['general.name'] = string('general.name')+struct.pack('<I',8)+string('FastFlowLM Qwen3-0.6B-NPU2 Q4_1 (lossless layout conversion)')
  f.write(b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(metadata)))
  f.writelines(metadata.values())
  f.write(descriptors)
  data_base = round_up(f.tell(),32)
  for _,shape,typ,src,size,offset in tensors:
    f.write(bytes(data_base+offset-f.tell()))
    if typ==30: f.write(raw[src:src+size])
    else:
      rows,cols = shape
      for row in range(0,rows,512):
        count = min(512,rows-row)
        first = src+row*cols*20//32
        f.write(repack(raw[first:first+count*cols*20//32],count,cols))
  f.seek(0)
  _,written = read_header(f)
  for name,shape,typ,src,size,offset in tensors:
    if written.get(name)!=(shape,typ,offset): raise ValueError(f'GGUF descriptor mismatch for {name}')
    f.seek(data_base+offset)
    if typ==30:
      for i in range(0,size,1<<22):
        length = min(size-i,1<<22)
        if f.read(length)!=raw[src+i:src+i+length].tobytes(): raise ValueError(f'BF16 mismatch for {name}')
    else:
      rows,cols = shape
      for row in range(0,rows,512):
        count = min(512,rows-row)
        first,length = src+row*cols*20//32, count*cols*20//32
        verify_quant(np.frombuffer(f.read(length),np.uint8),raw[first:first+length],count,cols)
  f.seek(0)
  if hashlib.file_digest(f,'sha256').hexdigest()!=OUTPUT_SHA256: raise ValueError('verified output differs from expected GGUF digest')

def convert(source:pathlib.Path, reference:pathlib.Path, output:pathlib.Path):
  with reference.open('rb') as f: header = f.read(HEADER_LENGTH)
  if hashlib.sha256(header).hexdigest()!=HEADER_SHA256: raise ValueError('expected the pinned Qwen3-0.6B BF16 GGUF header')
  metadata,reference_tensors = read_header(io.BytesIO(header))
  if output.exists() or output.is_symlink(): raise FileExistsError(f'output already exists: {output}')
  with source.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!=SOURCE_SHA256: raise ValueError('expected FastFlowLM/Qwen3-0.6B-NPU2 model.q4nx')
    f.seek(0)
    header_len = read_uint64(f)
    entries = json.loads(f.read(header_len))
    raw = np.memmap(f,dtype=np.uint8,mode='r')
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
      write_verified(tmp,metadata,reference_tensors,entries,raw,header_len+8)
      # Publish the complete verified file atomically. An input, existing output, or racing writer is never replaced.
      os.link(tmp.name,output)
  return OUTPUT_SHA256

if __name__=='__main__':
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  for arg in ('source','reference','output'): parser.add_argument(arg,type=pathlib.Path)
  args = parser.parse_args()
  print(f'{convert(args.source,args.reference,args.output)}  {args.output}')
