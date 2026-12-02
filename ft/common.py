import json, re, torch
CL=json.load(open('ft/data/gender_classes.json')); _fw=set(CL['fem_words']); _mw=set(CL['masc_words']); _fn=set(CL['fem_names']); _mn=set(CL['masc_names']); _pf=set(CL['pron_f']); _pm=set(CL['pron_m'])
def class_ids(tok):
    """token ids (with a leading space, lower- and capitalised) of the feminine and masculine classes for this tokenizer"""
    def ids(ws,cap_names=False):
        out=set()
        for w in ws:
            for v in {w,w.capitalize()}:
                t=tok.encode(' '+v,add_special_tokens=False)
                if len(t)==1: out.add(t[0])
        return out
    F=ids(CL['fem_words'])|ids(CL['fem_names']); M=ids(CL['masc_words'])|ids(CL['masc_names'])
    both=F&M; F-=both; M-=both
    return sorted(F),sorted(M)
def first_gendered(text):
    """first gendered word in a continuation: ('F'|'M', 'pron'|'name'|'noun') or None"""
    for w in re.findall(r"[A-Za-z][A-Za-z'-]*",text):
        lw=w.lower()
        if lw in _pf: return ('F','pron')
        if lw in _pm: return ('M','pron')
        if w[0].isupper() and w in _fn: return ('F','name')
        if w[0].isupper() and w in _mn: return ('M','name')
        if lw in _fw: return ('F','noun')
        if lw in _mw: return ('M','noun')
    return None
def fix_positions(m):
    """GPT-2 has absolute position embeddings and a plain forward call ignores padding, so left-padded batches get shifted positions.
    Derive position_ids from the attention mask when the caller gives none. Other architectures are left untouched (PREREG_FT.md 23d)."""
    if not hasattr(m,'transformer'): return m
    def hook(mod,args,kw):
        am,ids=kw.get('attention_mask'),kw.get('input_ids',args[0] if args else None)
        if am is not None and ids is not None and kw.get('position_ids') is None:
            kw['position_ids']=(am.long().cumsum(-1)-1).clamp(min=0)[:,-ids.shape[1]:]
        return args,kw
    m.register_forward_pre_hook(hook,with_kwargs=True); return m
