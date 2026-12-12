"""CPU regression tests: python -m unittest discover -s tests -v."""
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / 'moss_advanced_prompt').is_dir():
    ROOT = ROOT / 'moss_advanced_prompt'
NAME = 'moss_modes_test'
pkg = types.ModuleType(NAME)
pkg.__path__ = [str(ROOT)]
sys.modules[NAME] = pkg
from moss_modes_test import modes as m
from moss_modes_test.syntax import weighted
from moss_modes_test.encoding import PREFIX, SUFFIX, BYTE_DECODER

ALPHABET = {v: k for k, v in BYTE_DECODER.items()}


class MockClip:
    def __init__(self):
        self.vocab = {}
        hf = types.SimpleNamespace(convert_ids_to_tokens=lambda ids: [self.vocab[i] for i in ids])
        self.tokenizer = types.SimpleNamespace(clip='qwen', qwen=types.SimpleNamespace(tokenizer=hf))
        self.calls = 0
        self.texts = []

    def tokenize(self, text, images=()):
        self.texts.append(text)
        raw = (PREFIX + text + SUFFIX).encode()
        pieces = raw.split(m.IMAGE_MARKER.encode()) if images else [raw]
        tokens = []
        for j, part in enumerate(pieces):
            if j:
                tokens.append(({'type':'image', 'data':images[j-1]}, 1.0))
            for i in range(0,len(part),2):
                token_id = len(self.vocab)
                self.vocab[token_id] = ''.join(ALPHABET[b] for b in part[i:i+2])
                tokens.append((token_id,1.0))
        return {'qwen':[tokens]}

    def encode_from_tokens_scheduled(self, tokens):
        self.calls += 1
        length = sum(4 if isinstance(pair[0],dict) else 1 for pair in tokens['qwen'][0])
        return [[torch.ones(1,length,4), {'attention_mask':torch.ones(1,length,dtype=torch.long)}]]


class MockVAE:
    def __init__(self): self.calls = 0
    def encode(self, image):
        self.calls += 1
        return torch.zeros(1,128,image.shape[1]//16,image.shape[2]//16)


def active(meta, sigma):
    return meta.get('timestep_start',math.inf)>=sigma>=meta.get('timestep_end',-math.inf)


class ModesTests(unittest.TestCase):
    def setUp(self):
        self.sigmas = torch.tensor([1.,.9,.7,.4,0.])

    def test_region_parse_pipe_and_bounds(self):
        self.assertEqual(m.parse_regions('0,0,0.5,1 | [a|b:2]')[0][1], '[a|b:2]')
        for invalid in ['0,0,1.1,1 | x','nan,0,1,1 | x','0,0,1,1','0,0,0,1 | x']:
            with self.assertRaises(ValueError): m.parse_regions(invalid)

    def test_region_mask_partitions_and_overlaps(self):
        for feather in (0,.05,.2):
            masks,bg=m.region_masks([(0,0,.6,1),(.4,0,.6,1)],1024,512,feather)
            self.assertEqual(masks[0].shape,(1,32,64))
            torch.testing.assert_close(sum(masks)+bg,torch.ones_like(bg))
            self.assertEqual(float(masks[0][0,0,-1]),0)
        masks,bg=m.region_masks([(0,0,.5,.5)],64,64,0)
        self.assertEqual(float(bg.sum()),12)
        self.assertEqual(float(masks[0].sum()),4)
        with self.assertRaises(ValueError): m.region_masks([(0,0,.001,.001)],64,64,0)

    def test_merge_global_local_schedules_and_weights(self):
        joined=m.combine_states(m.states('[(studio:2)::1]',4),m.states('[red:blue:0.5]',4))
        self.assertEqual([(a,b,bs[0].chunks[0].text) for a,b,bs in joined],
                         [(0,1,'studio, red'),(1,2,'red'),(2,4,'blue')])
        self.assertEqual(joined[0][2][0].chunks[0].weights[:6],(2.,)*6)
        combined=m.combine_branches(m.branches('a :2 AND b :1'),m.branches('c AND d'))
        self.assertEqual(len(combined),4)
        self.assertAlmostEqual(sum(x.strength for x in combined),1.)
        self.assertEqual([x.chunks[0].text for x in combined],['a, c','a, d','b, c','b, d'])

    def test_regional_node_active_masks(self):
        clip=MockClip()
        with patch.object(m,'ksampler_sigmas',return_value=self.sigmas),patch.object(m,'verify_native_bias') as check:
            p,n,report=m.MOSSRegionalPromptEncode().encode(None,clip,'studio [(lighting:1.2)::1]','bad',4,'euler','simple',1,1,'log','0,0,.5,1 | [red:blue:0.5]\n.5,0,.5,1 | green',1024,512,.05)
        check.assert_called_once()
        self.assertIn('REGION 2',report)
        self.assertEqual(len(n),1)
        self.assertNotIn('mask',n[0][1])
        for sigma in self.sigmas:
            maps=[d['mask']*d['strength'] for _,d in p if active(d,float(sigma))]
            torch.testing.assert_close(sum(maps),torch.ones((1,32,64)))

    def test_edit_latent_refs_once_and_both_branches(self):
        clip,vae=MockClip(),MockVAE()
        comfy=types.ModuleType('comfy'); utils=types.ModuleType('comfy.utils'); comfy.utils=utils
        image=torch.zeros(1,64,64,3)
        with patch.dict(sys.modules,{'comfy':comfy,'comfy.utils':utils}),patch.object(m,'ksampler_sigmas',return_value=self.sigmas),patch.object(m,'verify_native_bias'):
            p,n,report=m.MOSSAdvancedEditPromptEncode().encode(None,clip,'[(red:2):blue:0.5] BREAK coat','bad',4,'euler','simple',1,1,'log',vae,image,'ai-toolkit',0,image_2=image)
        self.assertEqual(vae.calls,2)
        self.assertEqual(len(p),2)
        self.assertIn('2 latent refs | 0 Qwen vision refs',report)
        refs=p[0][1]['reference_latents']
        self.assertTrue(all(d['reference_latents'] is refs for _,d in p+n))
        self.assertTrue(all(d['reference_latents_method']=='index_timestep_zero_isolated' for _,d in p+n))
        self.assertGreater(float(p[0][1]['context_attention_bias'].max()),0)
        self.assertNotIn('context_attention_bias',p[1][1])

    def test_edit_vision_bias_and_cache(self):
        clip=MockClip(); phrase=weighted('(猫:2) and (coat:0.5)'); vision=[torch.zeros(1,32,32,3)]
        with patch.object(m,'vision_token_count',return_value=4):
            cache={}
            a=m.encode_vision_chunk(clip,phrase,vision,cache,1,'log',.5)
            b=m.encode_vision_chunk(clip,weighted('(猫:3) and (coat:0.5)'),vision,cache,1,'log',.5)
        self.assertEqual(clip.calls,1)
        self.assertEqual(a[1]['context_attention_bias'].shape,a[0].shape[:2])
        self.assertLess(float(a[1]['context_attention_bias'].min()),0)
        self.assertGreater(float(b[1]['context_attention_bias'].max()),float(a[1]['context_attention_bias'].max()))

    def test_reject_batched_ref(self):
        comfy=types.ModuleType('comfy'); utils=types.ModuleType('comfy.utils'); comfy.utils=utils
        with patch.dict(sys.modules,{'comfy':comfy,'comfy.utils':utils}):
            with self.assertRaises(ValueError): m.prepare_references(MockVAE(),[torch.zeros(2,64,64,3)],'Moss-Image-Edit',1)


if __name__=='__main__': unittest.main()
