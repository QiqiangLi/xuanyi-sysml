import unittest,types
from vocab_memory_fix import restore_frozen_vocab_bf16
class Tensor:
 def __init__(self,dtype):self.dtype=dtype
 def to(self,dtype):return Tensor(dtype)
class Parameter:
 def __init__(self,dtype='fp32',grad=False):self.data=Tensor(dtype);self.requires_grad=grad;self.device='cuda:1'
 @property
 def dtype(self):return self.data.dtype
 def numel(self):return 100
class Quantized(Parameter):pass
class Module:
 def __init__(self,w):self.weight=w
 def parameters(self,recurse=False):return [self.weight]
class RMSNorm(Module):pass
class Model:
 is_loaded_in_8bit=True
 def __init__(self,tied=False):
  self.emb=Module(Parameter());self.head=Module(self.emb.weight if tied else Parameter());self.norm=RMSNorm(Parameter())
 def modules(self):return [self.emb,self.head,self.norm]
 def get_input_embeddings(self):return self.emb
 def get_output_embeddings(self):return self.head
T=types.SimpleNamespace(nn=types.SimpleNamespace(Parameter=Parameter),float32='fp32',bfloat16='bf16')
class Tests(unittest.TestCase):
 def test_only_vocab(self):
  m=Model();r=restore_frozen_vocab_bf16(m,T);self.assertEqual([m.emb.weight.dtype,m.head.weight.dtype,m.norm.weight.dtype],['bf16','bf16','fp32']);self.assertEqual(sum(x['estimated_resident_bytes_saved'] for x in r),400)
 def test_tied_identity(self):
  m=Model(True);before=m.emb.weight;r=restore_frozen_vocab_bf16(m,T);self.assertIs(m.head.weight,before);self.assertEqual(r[1]['shared_weight'],True)
 def test_quantized_refused(self):
  m=Model();m.emb.weight=Quantized()
  with self.assertRaises(ValueError):restore_frozen_vocab_bf16(m,T)
 def test_trainable_refused(self):
  m=Model();m.emb.weight.requires_grad=True
  with self.assertRaises(ValueError):restore_frozen_vocab_bf16(m,T)
 def test_idempotent(self):
  m=Model();restore_frozen_vocab_bf16(m,T);r=restore_frozen_vocab_bf16(m,T);self.assertEqual(sum(x['estimated_resident_bytes_saved'] for x in r),0)
if __name__=='__main__':unittest.main()
