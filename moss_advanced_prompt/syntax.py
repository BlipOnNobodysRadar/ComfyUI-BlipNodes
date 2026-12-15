"""Independent Forge-style syntax parser. Standard library only."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
import json
import math
import re
import unicodedata

NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
TIMING = re.compile(NUMBER.pattern + r"%?")
ESCAPES = set(r"\[]():|#\"ABC")
OPS = re.compile(r"(?<!\S)(AND|CAT|BREAK)(?!\S)")


def escaped(s, i):
    return s[i] == "\\" and i + 1 < len(s) and s[i+1] in ESCAPES


def quoted_end(s, i):
    j = i + 1
    while j < len(s):
        if s[j] == "\\" and j + 1 < len(s):
            j += 2
        elif s[j] == '"':
            return j
        else:
            j += 1
    return None


def group_end(s, i):
    stack = ["]" if s[i] == "[" else ")"]
    j = i + 1
    while j < len(s):
        c = s[j]
        if escaped(s, j):
            j += 2; continue
        if c == '"':
            k = quoted_end(s, j)
            if k is not None:
                j = k + 1; continue
        if c in "[(":
            stack.append("]" if c == "[" else ")")
        elif c == stack[-1]:
            stack.pop()
            if not stack:
                return j
        j += 1
    return None


def top_positions(s):
    i = 0
    while i < len(s):
        if escaped(s, i):
            i += 2; continue
        if s[i] == '"':
            j = quoted_end(s, i)
            if j is not None:
                i = j + 1; continue
        if s[i] in "[(":
            j = group_end(s, i)
            if j is not None:
                i = j + 1; continue
        yield i
        i += 1


def split_top(s, sep):
    cuts = [i for i in top_positions(s) if s[i] == sep]
    start = 0; result = []
    for i in cuts:
        result.append(s[start:i]); start = i+1
    result.append(s[start:]); return result


def split_ops(s):
    positions = set(top_positions(s))
    parts = []; start = 0
    for m in OPS.finditer(s):
        if m.start() in positions:
            parts.append((s[start:m.start()], m.group(1)))
            start = m.end()
    parts.append((s[start:], None)); return parts


def timing(value, steps, interval=False):
    v = value.strip()
    if not TIMING.fullmatch(v):
        raise ValueError(f"Invalid schedule boundary {value!r}")
    try:
        percent = v.endswith('%')
        x = Decimal(v[:-1] if percent else v)
        if not x.is_finite() or x < 0:
            raise ValueError(f"Schedule boundary must be nonnegative: {value}")
        # 1 and 1.0 mean one step. 100% explicitly means the full run.
        if percent:
            x = x * steps / 100
        elif x < 1:
            x *= steps
        # Avoid converting enormous decimal values to huge integers.
        if x > steps:
            n = steps + 1 if interval else steps
        else:
            n = int(x.to_integral_value(rounding=ROUND_FLOOR))
        if interval:
            if Decimal(v.rstrip('%')) == 0:
                raise ValueError("Alternation interval must be positive")
            return max(1,n)
        return n
    except InvalidOperation as e:
        raise ValueError(f"Invalid schedule boundary {value!r}") from e


@dataclass(frozen=True)
class Literal:
    s: str
    def at(self, i): return self.s

@dataclass(frozen=True)
class Join:
    parts: tuple
    def at(self, i): return ''.join(x.at(i) for x in self.parts)

@dataclass(frozen=True)
class Switch:
    phases: tuple  # exclusive end iteration, expression; final phase uses None
    def at(self, i):
        for end, expr in self.phases:
            if end is None or i < end:
                return expr.at(i)
        return ''

@dataclass(frozen=True)
class Alternate:
    options: tuple
    interval: int
    def at(self, i): return self.options[(i // self.interval) % len(self.options)].at(i)


def compile_prompt(s, steps):
    parts = []; buf = []; i = 0
    def flush():
        if buf:
            parts.append(Literal(''.join(buf))); buf.clear()
    while i < len(s):
        c = s[i]
        if escaped(s, i):
            buf.append(s[i:i+2]); i += 2; continue
        if c == '"':
            j = quoted_end(s,i)
            if j is not None:
                buf.append(s[i:j+1]); i=j+1; continue
        if c in '([':
            j = group_end(s,i)
            if j is not None:
                inner = s[i+1:j]; flush()
                if c == '[':
                    parts.append(compile_square(inner,steps))
                else:
                    parts.append(Join((Literal('('),compile_prompt(inner,steps),Literal(')'))))
                i=j+1; continue
        buf.append(c); i+=1
    flush(); return Join(tuple(parts))


def compile_square(s, steps):
    fields = split_top(s, ':')
    if fields[0] == 'SEQ' and len(fields)>1:
        seq=fields[1:]
        if len(seq)%2: raise ValueError('SEQ expects [SEQ:prompt:end:prompt:end]')
        phases=[]; prev=0
        for a,b in zip(seq[::2],seq[1::2]):
            end=timing(b,steps)
            if end<prev: raise ValueError('SEQ boundaries must be nondecreasing')
            phases.append((end,compile_prompt(a,steps))); prev=end
        return Switch(tuple(phases)+((None,Literal('')),))
    # A colon ending an alternation specifies its interval. A colon inside a nested group is ignored.
    raw_opts = split_top(s,'|')
    if len(raw_opts)>1:
        interval=1  # Forge default, not Prompt Control's 10% default
        last=split_top(raw_opts[-1],':')
        if len(last)>1 and TIMING.fullmatch(last[-1].strip()):
            interval=timing(last[-1],steps,interval=True)
            raw_opts[-1]=':'.join(last[:-1])
        return Alternate(tuple(compile_prompt(x,steps) for x in raw_opts),interval)
    if len(fields)>1:
        bounds=split_top(fields[-1],',')
        if len(bounds) in (1,2) and all(TIMING.fullmatch(b.strip()) for b in bounds):
            start=timing(bounds[0],steps); body=fields[:-1]
            if len(bounds)==1:
                if len(body)==1: before,after='',body[0]
                elif len(body)==2: before,after=body
                else: raise ValueError('Use [before:after:time] or [before:during:after:start,end]')
                return Switch(((start,compile_prompt(before,steps)),(None,compile_prompt(after,steps))))
            end=timing(bounds[1],steps)
            if end<start: raise ValueError('Schedule range ends before it starts')
            if len(body)==1: before,during,after='',body[0],''
            elif len(body)==2: before,during,after='',body[0],body[1]
            elif len(body)==3: before,during,after=body
            else: raise ValueError('Invalid range schedule')
            return Switch(((start,compile_prompt(before,steps)),(end,compile_prompt(during,steps)),(None,compile_prompt(after,steps))))
    # Non-schedule bracket expression: conventional de-emphasis, processed later.
    return Join((Literal('['),compile_prompt(s,steps),Literal(']')))


def normalize_prompt(s): return unicodedata.normalize('NFC',s)


def schedule(text, steps):
    if not 1 <= steps <= 10000: raise ValueError('steps must be in 1..10000')
    if len(text)>100000: raise ValueError('Prompt too long (100,000 characters max)')
    try:
        layout = _layout(text)
        if layout is not None:
            return _layout_schedule(layout, steps)
        tree=compile_prompt(normalize_prompt(text),steps)
        out=[]
        for i in range(steps):
            v=tree.at(i).strip()
            if out and out[-1][2]==v: out[-1]=(out[-1][0],i+1,v)
            else: out.append((i,i+1,v))
        return out
    except RecursionError as e:
        raise ValueError('Prompt nesting is too deep') from e


@dataclass(frozen=True)
class WeightedText:
    text: str
    # Per-Unicode-character weights, parallel to text.
    weights: tuple


def weighted(s, *, trim=True):
    out=[]; ws=[]
    def emit(t,w):
        out.extend(t); ws.extend([w]*len(t))
    def parse(sub,w):
        i=0
        while i<len(sub):
            c=sub[i]
            if escaped(sub,i):
                emit(sub[i+1],w); i+=2; continue
            if c=='"':
                j=quoted_end(sub,i)
                if j is not None:
                    # Keep quotes and literal content; only unescape supported escapes.
                    q=sub[i:j+1]; k=0
                    while k<len(q):
                        if escaped(q,k): emit(q[k+1],w); k+=2
                        else: emit(q[k],w); k+=1
                    i=j+1; continue
            if c in '([':
                j=group_end(sub,i)
                if j is not None:
                    inside=sub[i+1:j]; mult=1.1 if c=='(' else 1/1.1
                    if c=='(':
                        fields=split_top(inside,':')
                        if len(fields)>1 and NUMBER.fullmatch(fields[-1].strip()):
                            mult=float(fields[-1]); inside=':'.join(fields[:-1])
                            if not math.isfinite(mult) or mult<0:
                                raise ValueError('MOSS attention-bias weights must be finite and >= 0; negative subtraction is not supported')
                    if not math.isfinite(w*mult): raise ValueError('Nested weight is too large')
                    parse(inside,w*mult); i=j+1; continue
            emit(c,w); i+=1
    parse(s,1.0)
    t=''.join(out)
    if not trim:
        return WeightedText(t, tuple(ws))
    left=len(t)-len(t.lstrip()); right=len(t.rstrip())
    return WeightedText(t[left:right],tuple(ws[left:right]))


@dataclass(frozen=True)
class Branch:
    chunks: tuple
    strength: float = 1.0


def _layout(text):
    if not text.lstrip().startswith('{'):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        if re.search(r'"(?:summary|items|bbox_format|bbox_coord_space)"\s*:', text):
            raise ValueError(f"Invalid MOSS layout JSON: {exc}") from exc
        return None
    if 'items' not in obj and 'summary' not in obj:
        return None
    if not isinstance(obj.get('summary'), dict) or not isinstance(obj.get('items'), list):
        raise ValueError("MOSS layout requires a summary object and an items array")
    for entry in [obj['summary'], *obj['items']]:
        if not isinstance(entry, dict) or not isinstance(entry.get('caption'), str):
            raise ValueError("MOSS summary and each item require a string caption")
    return obj


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _layout_schedule(obj, steps):
    # Only compile decoded captions. Combine their change points before serializing
    # so a large static layout costs one serialization, even for long runs.
    changes = {}
    for entry in [obj['summary'], *obj['items']]:
        tree = compile_prompt(normalize_prompt(entry['caption']), steps)
        previous = None
        for i in range(steps):
            value = tree.at(i)
            if value != previous:
                changes.setdefault(i, []).append((entry, value))
                previous = value
    boundaries = sorted(changes) + [steps]
    result = []
    for start, end in zip(boundaries, boundaries[1:]):
        for entry, value in changes[start]:
            entry['caption'] = value
        result.append((start, end, _dump(obj)))
    return result


def _weighted_layout(obj):
    # Keep JSON punctuation and non-caption fields neutral. Escaping a quote,
    # newline or backslash expands one caption character into several characters.
    parts, weights = [], []

    def emit(text, weight=1.0):
        parts.append(text)
        weights.extend([weight] * len(text))

    def render(value):
        if isinstance(value, WeightedText):
            emit('"')
            for char, weight in zip(value.text, value.weights):
                emit(_dump(char)[1:-1] if char in '"\\' or ord(char) < 32 else char, weight)
            emit('"')
        elif isinstance(value, dict):
            emit('{')
            for i, (key, child) in enumerate(value.items()):
                if i:
                    emit(',')
                emit(_dump(key) + ':')
                render(child)
            emit('}')
        elif isinstance(value, list):
            emit('[')
            for i, child in enumerate(value):
                if i:
                    emit(',')
                render(child)
            emit(']')
        else:
            emit(_dump(value))

    for entry in [obj['summary'], *obj['items']]:
        entry['caption'] = weighted(entry['caption'], trim=False)
    render(obj)
    return WeightedText(''.join(parts), tuple(weights))


def branches(s):
    # Inline LoRAs are not silently treated as text.
    if re.search(r'<lora(?:ctl)?:',s,re.I):
        raise ValueError('Inline LoRA tags are not supported; use a normal ComfyUI LoRA loader')
    layout = _layout(s)
    if layout is not None:
        return (Branch((_weighted_layout(layout),)),)
    raw=split_ops(s); groups=[]; chunk=[]
    has_and=any(op=='AND' for _,op in raw)
    for text,op in raw:
        strength=1.0
        if has_and and op in ('AND',None):
            fields=split_top(text,':')
            if len(fields)>1 and NUMBER.fullmatch(fields[-1].strip()):
                strength=float(fields[-1]); text=':'.join(fields[:-1])
                if not math.isfinite(strength) or strength<0:
                    raise ValueError('AND strength must be finite and nonnegative')
        chunk.append(weighted(text))
        if op in ('AND',None):
            # Ignore empty CAT/BREAK chunks, but preserve an entirely empty prompt.
            chunks=tuple(x for x in chunk if x.text) or (WeightedText('',()),)
            if strength>0: groups.append(Branch(chunks,strength))
            chunk=[]
    if not groups: raise ValueError('All AND branches have zero strength')
    return tuple(groups)


def describe(text,steps):
    lines=[]
    for a,b,p in schedule(text,steps):
        # Validate weighting/operators before the expensive encode.
        branches(p)
        lines.append(f'{a+1:>4}–{b:<4} | {p or "(empty)"}')
    return '\n'.join(lines)
