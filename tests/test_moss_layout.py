"""Layout regression tests using CPU tensors and the bundled workflow."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import torch

from test_moss_advanced_prompt import FakeClip, MOSSAdvancedPromptEncode, branches, schedule, describe

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = json.loads((ROOT / 'workflows/07_MOSS_T2I_AdvancedPrompt.json').read_text(encoding='utf-8'))
GRAPH = WORKFLOW['definitions']['subgraphs'][0]
TOP = next(n for n in WORKFLOW['nodes'] if n['type'] == GRAPH['id'])
EXAMPLE = TOP['widgets_values_named']['positive']


def resolve(prompt, steps):
    result = []
    for a, b, p in schedule(prompt, steps):
        (branch,) = branches(p)
        (chunk,) = branch.chunks
        result.append((a, b, chunk))
    return result


class LayoutTests(unittest.TestCase):
    def test_workflow(self):
        original = json.loads(EXAMPLE)
        phases = resolve(EXAMPLE, 25)
        self.assertEqual([(a,b) for a,b,_ in phases], [(0,12),(12,25)])
        for (_, _, chunk), color in zip(phases, ('green','blue')):
            layout = json.loads(chunk.text)
            self.assertEqual(layout['items'][1]['caption'], f'Round {color} vase')
            self.assertEqual(layout['items'][0]['caption'], 'Tall red glaze vase')
            for i in range(2):
                self.assertEqual(layout['items'][i]['bbox'], original['items'][i]['bbox'])
            expected = [1.] * len(chunk.text)
            for phrase, weight in [('red glaze',1.3), ('soft side lighting',1.15)]:
                start = chunk.text.index(phrase)
                expected[start:start+len(phrase)] = [weight]*len(phrase)
            self.assertEqual(tuple(expected), chunk.weights)
        self.assertIn('blue', describe(EXAMPLE,25))

    def test_independent_schedules_and_literal_text(self):
        obj = json.loads(EXAMPLE)
        obj['summary']['caption'] = '[day:night:1]'
        obj['items'][0]['caption'] = '(猫:2) AND CAT BREAK [a:b:2]'
        obj['items'][1].update(label='text', text='[x|y] (sale:2) "猫"\n\\',
                              caption='[small:large:3] "font"')
        obj['extra'] = {'caption':'[x|y]', 'flags':[True,False,None]}
        phases = resolve(json.dumps(obj),4)
        self.assertEqual(len(phases),4)
        for i, (_, _, chunk) in enumerate(phases):
            actual = json.loads(chunk.text)
            self.assertEqual(len(chunk.weights),len(chunk.text))
            self.assertEqual(actual['extra'], obj['extra'])
            self.assertEqual(actual['summary']['caption'], 'day' if i==0 else 'night')
            self.assertEqual(actual['items'][0]['caption'], '猫 AND CAT BREAK ' + ('a' if i<2 else 'b'))
            self.assertEqual(actual['items'][1]['text'],obj['items'][1]['text'])
            self.assertEqual(actual['items'][1]['caption'], ('small' if i<3 else 'large')+' "font"')
            self.assertEqual(chunk.weights.count(2.),1)

    def test_same_text_different_bias(self):
        obj = json.loads(EXAMPLE)
        obj['summary']['caption'] = 'Studio'
        obj['items'] = obj['items'][:1]
        obj['items'][0]['caption'] = '(青い陶器:[1:2:0.5])'
        clip = FakeClip()
        with patch('moss_advanced_test.nodes.ksampler_sigmas', return_value=torch.linspace(1,0,5)), \
             patch('moss_advanced_test.nodes.verify_native_bias'), \
             patch.object(clip,'tokenize',wraps=clip.tokenize) as tokenizer:
            pos, _, report = MOSSAdvancedPromptEncode().encode(
                None,clip,json.dumps(obj),'bad',4,'euler','simple',1,1,'log')
        self.assertEqual(clip.calls,2)  # one layout and one negative
        self.assertEqual(json.loads(tokenizer.call_args_list[0].args[0])['items'][0]['caption'],'青い陶器')
        self.assertNotIn('context_attention_bias',pos[0][1])
        self.assertGreater(pos[1][1]['context_attention_bias'].max().item(),0)
        self.assertIn('(青い陶器:2)', report)

    def test_escapes_and_invalid_layout(self):
        obj = json.loads(EXAMPLE)
        obj['summary']['caption'] = '(A\n"B":2) ' + r'\[literal\]'
        chunk = resolve(json.dumps(obj),1)[0][2]
        self.assertEqual(json.loads(chunk.text)['summary']['caption'], 'A\n"B" [literal]')
        self.assertEqual(chunk.weights.count(2.),len(r'A\n\"B\"'))
        for bad in (EXAMPLE[:-1], '{"summary":{},"items":false}', '{"items":[{}],"summary":{"caption":"ok"}}'):
            with self.assertRaisesRegex(ValueError,'MOSS'):
                schedule(bad,4)

    def test_subgraph(self):
        nodes = {n['id']:n for n in GRAPH['nodes']}
        links = {l['id']:l for l in GRAPH['links']}
        self.assertEqual(len(links), len(GRAPH['links']))
        for i,l in links.items():
            src, dst = l['origin_id'], l['target_id']
            a, b = l['origin_slot'], l['target_slot']
            if src == -10:
                self.assertIn(i,GRAPH['inputs'][a]['linkIds'])
                self.assertEqual(TOP['inputs'][a]['name'],GRAPH['inputs'][a]['name'])
            else:
                self.assertIn(i,nodes[src]['outputs'][a]['links'])
            if dst == -20:
                self.assertIn(i,GRAPH['outputs'][b]['linkIds'])
            else:
                self.assertEqual(i,nodes[dst]['inputs'][b]['link'])
        speed = next(n for n in nodes.values() if n['type']=='SpectrumApplyMOSSImage')
        toggle = links[speed['inputs'][1]['link']]['origin_slot']
        self.assertEqual(TOP['inputs'][toggle]['name'],'speedups')
        self.assertIs(TOP['widgets_values'][toggle],True)
        self.assertIs(speed['widgets_values'][-1],True)
        for n in nodes.values():
            if n['type'] in ('KSampler','MOSSAdvancedPromptEncode'):
                self.assertEqual(links[n['inputs'][0]['link']]['origin_id'], speed['id'])
            if n['type']=='MOSSAdvancedPromptEncode':
                self.assertEqual(EXAMPLE,n['widgets_values'][0])

    def test_speed_toggle_with_and_without_sage(self):
        import runpy
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        lookup = Mock()
        modules = {
            'einops': SimpleNamespace(rearrange=None),
            'comfy': SimpleNamespace(model_management=None),
            'comfy.conds': SimpleNamespace(CONDConstant=object),
            'comfy.ldm.flux.layers': SimpleNamespace(timestep_embedding=None),
            'comfy.ldm.krea2.model': SimpleNamespace(SingleStreamDiT=object),
            'comfy.ldm.moss_image.model': SimpleNamespace(MOSSImage=object,modulated_rms_norm=None),
            'comfy.ldm.modules': SimpleNamespace(attention=SimpleNamespace(get_attention_function=lookup)),
            'comfy.patcher_extension': SimpleNamespace(WrappersMP=SimpleNamespace(
                SAMPLER_SAMPLE=1, DIFFUSION_MODEL=2, CALC_COND_BATCH=3))
        }
        with patch.dict(sys.modules, modules):
            node = runpy.run_path(str(ROOT/'spectrum_moss_krea/spectrum.py'))['ApplyMoss']()
            widget = next(n for n in GRAPH['nodes'] if n['type']=='SpectrumApplyMOSSImage')
            fields = node.INPUT_TYPES()
            names = list(fields['required'])[1:] + list(fields['optional'])
            kwargs = dict(zip(names, widget['widgets_values'], strict=True))
            self.assertTrue(kwargs['prefer_sage'])
            original = Mock()
            self.assertIs(node.apply(original,**dict(kwargs,enabled=False))[0],original)
            original.clone.assert_not_called()
            lookup.assert_not_called()
            for sage in (None, object()):
                lookup.return_value = sage
                model = Mock()
                (result,) = node.apply(model,**kwargs)
                self.assertIs(result,model.clone.return_value)
                self.assertEqual(result.add_wrapper_with_key.call_count,3)
                lookup.assert_called_with('sage',None)
                if sage is None:
                    result.set_model_optimized_attention.assert_not_called()
                else:
                    result.set_model_optimized_attention.assert_called_once_with(sage)
                model.set_model_optimized_attention.assert_not_called()
