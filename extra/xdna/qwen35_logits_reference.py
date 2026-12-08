"""FP64 reference for the pinned Qwen3.5-2B checkpoint's final RMSNorm and tied Q8_0 output head.

Example: python -m extra.xdna.qwen35_logits_reference hidden.npy --output logits.npy
hidden.npy contains one or more 2,048-channel decoder outputs before final RMSNorm.
"""
import argparse, hashlib, json, pathlib
import numpy as np
from tinygrad.nn.state import safe_load_metadata
from extra.xdna.q4k_weights import QWEN35_FILE_SHA256

def q8_group_logits(tiles:np.ndarray, normalized:np.ndarray) -> np.ndarray:
  """FP64 batch × Q8_0 rows. FLM's q8_core.h scales the dot product of each 32-code group."""
  if tiles.ndim != 3 or tiles.shape[2] != 8704 or tiles.dtype not in (np.int8,np.uint8): raise ValueError('expected packed Q8_0 tiles')
  rows,cols,_ = tiles.shape
  if normalized.ndim != 2 or normalized.shape[1] != cols*256: raise ValueError('activation width must match the Q8_0 tiles')
  bits = np.ascontiguousarray(tiles[:,:,:512]).view('<u2').reshape(rows,cols,8,32)
  scales = (bits.astype(np.uint32)<<16).view(np.float32)
  codes = tiles[:,:,512:].view(np.int8).reshape(rows,cols,8,32,32)
  dots = np.einsum('bcgkr,tcgk->tbcgr',codes,normalized.reshape(-1,cols,8,32),dtype=np.float64)
  return np.einsum('tbcgr,bcgr->tbr',dots,scales).reshape(len(normalized),rows*32)

def qwen35_logits_reference(path:pathlib.Path, hidden:np.ndarray) -> np.ndarray:
  """Return all 248,320 FP64 logits per decoder output, reading at most 16 packed row tiles per chunk.

  FLM runs the head with BF16 activations and result storage. This oracle retains FP64 throughout normalization
  and accumulation for checking tinygrad's FP32 path. The tied checkpoint stores only the valid output rows.
  """
  hidden = np.atleast_2d(np.asarray(hidden,dtype=np.float64))
  if hidden.ndim != 2 or hidden.shape[1] != 2048 or not len(hidden) or not np.isfinite(hidden).all():
    raise ValueError('expected finite [tokens,2048] decoder outputs')
  with path.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest() != QWEN35_FILE_SHA256: raise ValueError('Qwen3.5-2B checkpoint digest mismatch')
    _,origin,metadata = safe_load_metadata(path)
    head,norm = metadata['lm_head.weight'],metadata['model.norm.weight']
    if head['dtype'] != 'I8' or head['shape'] != [7760,8,8704] or norm['dtype'] != 'BF16' or norm['shape'] != [2048]:
      raise ValueError('unexpected Qwen3.5-2B final norm or vocabulary layout')
    f.seek(origin+norm['data_offsets'][0])
    gain = (np.fromfile(f,dtype='<u2',count=2048).astype(np.uint32)<<16).view(np.float32)
    normalized = hidden*gain/np.sqrt(np.mean(hidden**2,axis=1,keepdims=True)+1e-6)
    f.seek(origin+head['data_offsets'][0])
    logits = np.empty((len(hidden),248320),dtype=np.float64)
    for first in range(0,7760,16):
      count = min(16,7760-first)
      tiles = np.fromfile(f,dtype=np.int8,count=count*8*8704).reshape(count,8,8704)
      logits[:,first*32:(first+count)*32] = q8_group_logits(tiles,normalized)
    return logits

if __name__=='__main__':
  parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('hidden',type=pathlib.Path)
  parser.add_argument('--model',type=pathlib.Path,default=pathlib.Path.home()/'.config/flm/models/Qwen3.5-2B-NPU2/model.q4nx')
  parser.add_argument('--output',type=pathlib.Path)
  parser.add_argument('--top-k',type=int,default=5)
  args = parser.parse_args()
  if not 1 <= args.top_k <= 248320: parser.error('--top-k must be within 1..248320')
  if args.output and any(args.output.resolve()==p.resolve() for p in (args.model,args.hidden)): parser.error('output must differ from inputs')
  logits = qwen35_logits_reference(args.model,np.load(args.hidden,allow_pickle=False))
  if args.output:
    with args.output.open('wb') as f: np.save(f,logits)
  print(json.dumps([[{'token_id':int(i),'logit':row[i]} for i in np.argsort(-row,kind='stable')[:args.top_k]] for row in logits]))
