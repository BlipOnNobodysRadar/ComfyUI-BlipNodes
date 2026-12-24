from .syntax import schedule, branches, describe
from .encoding import ksampler_sigmas, verify_native_bias, encode_schedule


class MOSSAdvancedPromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers
        return {'required':{
            'model':('MODEL',), 'clip':('CLIP',),
            'positive':('STRING',{'multiline':True,'dynamicPrompts':False,'default':''}),
            'negative':('STRING',{'multiline':True,'dynamicPrompts':False,'default':'worst quality, bad anatomy, watermark, jpeg artifact'}),
            'steps':('INT',{'default':25,'min':1,'max':10000,'step':1}),
            'sampler_name':(comfy.samplers.KSampler.SAMPLERS,{'default':'er_sde'}),
            'scheduler':(comfy.samplers.KSampler.SCHEDULERS,{'default':'simple'}),
            'denoise':('FLOAT',{'default':1.0,'min':0.01,'max':1.0,'step':0.01}),
            'weight_strength':('FLOAT',{'default':1.0,'min':0.0,'max':4.0,'step':0.05}),
            'weight_mapping':(['log','linear'],{'default':'log'}),
        }}
    RETURN_TYPES=('CONDITIONING','CONDITIONING','STRING')
    RETURN_NAMES=('positive','negative','schedule_preview')
    FUNCTION='encode'
    CATEGORY='conditioning/moss_image'
    DESCRIPTION='Use plain text or native MOSS layout JSON. Schedule and weight phrases in summary.caption and items[].caption. Match model, steps, sampler, scheduler and denoise to the KSampler.'

    def encode(self,model,clip,positive,negative,steps,sampler_name,scheduler,denoise,weight_strength,weight_mapping):
        pos=[(a,b,branches(p)) for a,b,p in schedule(positive,steps)]
        neg=[(a,b,branches(p)) for a,b,p in schedule(negative,steps)]
        if weight_strength and any(w!=1 for _,_,bs in pos+neg for branch in bs for chunk in branch.chunks for w in chunk.weights):
            verify_native_bias(model)
        sigmas=ksampler_sigmas(model,steps,sampler_name,scheduler,denoise)
        cache={}
        p=encode_schedule(clip,pos,steps,sigmas,weight_strength,weight_mapping,cache)
        n=encode_schedule(clip,neg,steps,sigmas,weight_strength,weight_mapping,cache)
        report='POSITIVE (outer sampling steps)\n'+describe(positive,steps)+'\n\nNEGATIVE\n'+describe(negative,steps)
        return (p,n,report)


class MOSSAdvancedPromptPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'text':('STRING',{'multiline':True,'dynamicPrompts':False,'default':''}),
            'steps':('INT',{'default':25,'min':1,'max':10000,'step':1}),
        }}
    RETURN_TYPES=('STRING',)
    RETURN_NAMES=('schedule',)
    FUNCTION='preview'
    CATEGORY='conditioning/moss_image'
    DESCRIPTION='Resolve scheduling and validate weights without loading any model.'
    def preview(self,text,steps): return (describe(text,steps),)

NODE_CLASS_MAPPINGS={'MOSSAdvancedPromptEncode':MOSSAdvancedPromptEncode,'MOSSAdvancedPromptPreview':MOSSAdvancedPromptPreview}
NODE_DISPLAY_NAME_MAPPINGS={'MOSSAdvancedPromptEncode':'MOSS: Advanced Prompt Encode','MOSSAdvancedPromptPreview':'MOSS: Advanced Prompt Preview'}
