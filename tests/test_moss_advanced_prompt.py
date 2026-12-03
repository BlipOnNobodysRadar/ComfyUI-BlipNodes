"""Run with python -m unittest discover -s tests -v (torch from ComfyUI env)."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import math
import torch

ROOT=Path(__file__).resolve().parents[1]/'moss_advanced_prompt'
name='moss_advanced_test'
pkg=types.ModuleType(name); pkg.__path__=[str(ROOT)]; sys.modules[name]=pkg
from moss_advanced_test.syntax import schedule, branches, weighted, describe, timing
from moss_advanced_test.encoding import (BYTE_DECODER,PREFIX,SUFFIX,build_token_bias,add_bias,concat,with_range,encode_schedule,bias_value)
from moss_advanced_test.nodes import MOSSAdvancedPromptEncode

class SyntaxTests(unittest.TestCase):
    def test_fraction_and_step(self):
        self.assertEqual(schedule('cat [style::0.1]',25),[(0,2,'cat style'),(2,25,'cat')])
        self.assertEqual(schedule('cat [style::0.5]',25),[(0,12,'cat style'),(12,25,'cat')])
        self.assertEqual(schedule('cat [style::5]',25),[(0,5,'cat style'),(5,25,'cat')])
        self.assertEqual(schedule('[a::5][b:0.5]',10),[(0,5,'a'),(5,10,'b')])
    def test_add_switch(self):
        self.assertEqual(schedule('[a:b:0.5]',8),[(0,4,'a'),(4,8,'b')])
        self.assertEqual(schedule('[a:2]',4),[(0,2,''),(2,4,'a')])
        self.assertEqual(schedule('[a::100%]',4),[(0,4,'a')])
        self.assertEqual(schedule('[a::1.0]',4),[(0,1,'a'),(1,4,'')])
        self.assertEqual(schedule('[a:0]',4),[(0,4,'a')])
        self.assertEqual(schedule('[a::999]',4),[(0,4,'a')])
    def test_alternation(self):
        self.assertEqual(schedule('[a|b|c]',5),[(0,1,'a'),(1,2,'b'),(2,3,'c'),(3,4,'a'),(4,5,'b')])
        self.assertEqual(schedule('[a|b:2]',5),[(0,2,'a'),(2,4,'b'),(4,5,'a')])
        self.assertEqual(schedule('[a|b:0.25]',8),[(0,2,'a'),(2,4,'b'),(4,6,'a'),(6,8,'b')])
        self.assertEqual(schedule('[a|b:0.1]',4),[(0,1,'a'),(1,2,'b'),(2,3,'a'),(3,4,'b')])
    def test_nested_range_seq(self):
        self.assertEqual(schedule('[a:[b::0.75]:0.5]',8),[(0,4,'a'),(4,6,'b'),(6,8,'')])
        self.assertEqual(schedule('[a:b:c:2,0.75]',8),[(0,2,'a'),(2,6,'b'),(6,8,'c')])
        self.assertEqual(schedule('[b:2,0.75]',8),[(0,2,''),(2,6,'b'),(6,8,'')])
        self.assertEqual(schedule('[SEQ:a:2:b:4:c:6]',8),[(0,2,'a'),(2,4,'b'),(4,6,'c'),(6,8,'')])
    def test_weighted_schedule_and_nesting(self):
        s=schedule('([cat|dog]:1.3) ((blue):2) [dim]',2)
        x=branches(s[0][2])[0].chunks[0]; y=branches(s[1][2])[0].chunks[0]
        self.assertEqual(x.text,'cat blue dim'); self.assertEqual(y.text,'dog blue dim')
        self.assertEqual(x.weights[:3],(1.3,)*3)
        self.assertAlmostEqual(x.weights[4],2.2)
        self.assertAlmostEqual(x.weights[-1],1/1.1)
        self.assertEqual(weighted('(word:1)').weights,(1.0,)*4)
        self.assertEqual(weighted('(word:0)').weights,(0.0,)*4)
    def test_scheduled_weight_value(self):
        s=schedule('(style:[1.0:1.5:0.5])',4)
        self.assertEqual(branches(s[0][2])[0].chunks[0].weights,(1.,)*5)
        self.assertEqual(branches(s[1][2])[0].chunks[0].weights,(1.5,)*5)
    def test_operators_literals(self):
        b=branches('cat BREAK (red:2) CAT dog :2 AND tree :0.5')
        self.assertEqual([c.text for c in b[0].chunks],['cat','red','dog'])
        self.assertEqual(b[0].strength,2); self.assertEqual(b[1].strength,.5)
        self.assertEqual(weighted(r'\(text\) \[a\|b\]').text,'(text) [a|b]')
        self.assertEqual(branches('"a BREAK b [x|y]"')[0].chunks[0].text,'"a BREAK b [x|y]"')
        self.assertEqual(len(branches(r'cat \BREAK dog')[0].chunks),1)
    def test_validation(self):
        for s in ['(cat:-1)','<lora:x:1>','cat :0 AND dog :0']:
            with self.assertRaises(ValueError): describe(s,4)
        for s in ['[a|b:0]','[a:3,2]','[SEQ:a:3:b:2]']:
            with self.assertRaises(ValueError): schedule(s,4)

# Mock tokenizer with byte-level vocabulary and arbitrary BPE boundaries, and real torch tensors.
ALPHABET={v:k for k,v in BYTE_DECODER.items()}
class HF:
    def __init__(self): self.vocab={}
    def register(self,pieces):
        ids=[]
        for b in pieces:
            i=len(self.vocab); self.vocab[i]=''.join(ALPHABET[c] for c in b); ids.append(i)
        return ids
    def convert_ids_to_tokens(self,ids): return [self.vocab[i] for i in ids]
class FakeClip:
    def __init__(self):
        self.hf=HF(); self.tokenizer=types.SimpleNamespace(clip='qwen',qwen=types.SimpleNamespace(tokenizer=self.hf)); self.calls=0
    def tokenize(self,s):
        # deliberately split within Unicode characters, and join leading space + next byte
        raw=s.encode(); pieces=[PREFIX.encode()]+[raw[i:i+2] for i in range(0,len(raw),2)]+[SUFFIX.encode()]
        return {'qwen':[[(i,1.) for i in self.hf.register(pieces)]]}
    def encode_from_tokens_scheduled(self,t):
        self.calls+=1; n=len(t['qwen'][0]); return [[torch.ones(1,n,4),{'attention_mask':torch.ones(1,n,dtype=torch.long)}]]

class EncodingTests(unittest.TestCase):
    def test_utf8_bias(self):
        clip=FakeClip(); p=weighted('(猫:2) and (blue:0.5)'); t=clip.tokenize(p.text)
        bias=build_token_bias(clip,t,p,1,'log'); self.assertEqual(float(bias[0,0]),0)
        self.assertEqual(float(bias[0,-1]),0); self.assertGreater(float(bias.max()),0); self.assertLess(float(bias.min()),0)
        self.assertTrue(torch.isfinite(bias).all())
        cond=clip.encode_from_tokens_scheduled(t)[0]; out=add_bias(cond,bias)
        self.assertEqual(out[1]['context_attention_bias'].shape,cond[0].shape[:2]); self.assertNotIn('context_attention_bias',cond[1])
    def test_bias_mappings(self):
        self.assertAlmostEqual(bias_value(1.3,1,'log'),math.log(1.3)); self.assertAlmostEqual(bias_value(1.3,1,'linear'),.6)
        self.assertEqual(bias_value(0,1,'log'),-20); self.assertEqual(bias_value(0,0,'log'),0)
    def test_alignment_rejects_mismatch(self):
        c=FakeClip(); p=weighted('(cat:2)'); t=c.tokenize('dog')
        with self.assertRaises(RuntimeError): build_token_bias(c,t,p,1,'log')
        with self.assertRaises(RuntimeError): add_bias([torch.zeros(1,3,4),{}],torch.zeros(1,4))
    def test_concat(self):
        a=[torch.ones(1,3,4),{'context_attention_bias':torch.tensor([[0.,.3,0.]]),'attention_mask':torch.ones(1,3)}]
        b=[torch.zeros(1,2,4),{}]; c=concat([a,b]); self.assertEqual(c[0].shape,(1,5,4))
        torch.testing.assert_close(c[1]['context_attention_bias'],torch.tensor([[0.,.3,0.,0.,0.]])); self.assertEqual(c[1]['attention_mask'].shape,(1,5))
    def test_sigma_boundaries(self):
        sigmas=torch.tensor([1.,.92,.72,.31,0.]); cond=[torch.zeros(1,1,4),{}]
        a=with_range(cond,0,2,4,sigmas,1)[1]; b=with_range(cond,2,4,4,sigmas,1)[1]
        def active(c,x): return x<=c.get('timestep_start',math.inf) and x>=c.get('timestep_end',-math.inf)
        self.assertEqual([active(a,x) for x in sigmas],[True,True,False,False,False]); self.assertEqual([active(b,x) for x in sigmas],[False,False,True,True,True])
        for x in [torch.nextafter(sigmas[2],torch.tensor(float('inf'))),sigmas[2]]: self.assertEqual(sum([active(a,x),active(b,x)]),1)
    def test_cache_and_scheduled_weights(self):
        c=FakeClip(); sigmas=torch.tensor([1.,.8,.6,.4,0.]); states=[(a,b,branches(p)) for a,b,p in schedule('(cat:[1.0:2.0:0.5])',4)]
        o=encode_schedule(c,states,4,sigmas,1,'log',{}); self.assertEqual(len(o),2); self.assertEqual(c.calls,1)
        self.assertNotIn('context_attention_bias',o[0][1]); self.assertGreater(float(o[1][1]['context_attention_bias'].max()),0)
    def test_node_end_to_end_mock(self):
        c=FakeClip(); sigmas=torch.tensor([1.,.9,.7,.4,0.]); n=MOSSAdvancedPromptEncode()
        with patch('moss_advanced_test.nodes.ksampler_sigmas',return_value=sigmas), patch('moss_advanced_test.nodes.verify_native_bias') as check:
            p,neg,report=n.encode(None,c,'(cat:1.3) [red::1] [blue:0.5]','(bad:0.5)',4,'er_sde','simple',1,1,'log')
        check.assert_called_once(); self.assertEqual(len(p),3); self.assertEqual(len(neg),1); self.assertIn('POSITIVE',report); self.assertLess(float(neg[0][1]['context_attention_bias'].min()),0)

if __name__=='__main__': unittest.main()
