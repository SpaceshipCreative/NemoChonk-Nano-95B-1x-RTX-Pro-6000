#!/usr/bin/env python3
"""Real service tests, not a general accuracy benchmark. Do not run generated code."""
import json, urllib.request as u, os, time, sys, random, math, statistics as st
from pathlib import Path
from nemo_abctl import idle,model,detail,name,ab
label=sys.argv[1]; dest=ab/(label+'-longqa.json'); assert not dest.exists() and idle()
assert detail(name)['Config']['Labels'].get('nemo.study')==label
base='http://127.0.0.1:30000/v1/chat/completions'
def send(prompt,**opts):
    payload=dict(model=model,messages=[dict(role='user',content=prompt)],temperature=1.0,top_p=1.0,min_p=.005,reasoning_effort='low',max_tokens=2048,seed=42,**opts)
    r=u.Request(base,json.dumps(payload).encode(),{'Content-Type':'application/json'});t=time.monotonic()
    try:
        with u.urlopen(r,timeout=180) as res: obj=json.load(res)
    except u.HTTPError as ex:raise ValueError(ex.read()[:450]) from ex
    ch=obj['choices'][0];us=obj['usage']; return ch['message'],{'input':us['prompt_tokens'],'out':us['completion_tokens'],'cached':(us.get('prompt_tokens_details') or {}).get('cached_tokens',0),'end':ch['finish_reason'],'elapsed':round(time.monotonic()-t,3)}
rows=[]
def save(kind,ok,stats,detail):
    row=dict(test=kind,ok=ok,**stats,detail=detail);print(row,flush=True);rows.append(row);dest.write_text(json.dumps(rows,indent=2))
for n in [1700,5600]:
    r=random.Random(n+788); titles=['ash','gum','oak','beech','hazel','spruce','linden','pear','maple'];entries=[];keys={}
    for i in range(n):
        key=f'{r.choice(titles)}-{100000+i}';code=f'{r.choice(titles)}-{r.randrange(100000,999999)}';entries.append(f'Depot {key} assigned container {code}.');keys[i]=(key,code)
    indices=[n//19,n//2,n-57];wanted=[keys[i][0] for i in indices];ans=[keys[i][1] for i in indices]
    pre='Audit batch %d. You are given a ledger of depot and container assignments. Use only this ledger to answer the question below.\n'%n
    question='\nReturn only a compact JSON array of the three assigned container identifiers for these depots in exactly this order: '+', '.join(wanted)+'. Do not include any markdown.'
    msg,stats=send(pre+'\n'.join(entries)+question);text=(msg.get('content') or '').strip()
    try:ok=json.loads(text)==ans
    except ValueError:ok=False
    save(f'ledger-{n}',ok,stats,{'actual':text[:128],'expected':ans})
tool={'type':'function','function':{'name':'lookup_shipment','description':'Find a shipment by depot and number.','parameters':{'type':'object','properties':{'depot':{'type':'string'},'shipment':{'type':'integer'}},'required':['depot','shipment'],'additionalProperties':False}}}
msg,stats=send('Use the lookup_shipment tool exactly once to check shipment 470119 for depot maple-381. Do not invent the result.',tools=[tool],tool_choice='auto')
calls=msg.get('tool_calls') or [];fn=calls[0]['function'] if calls else {};args=fn.get('arguments','{}');
try:ok=len(calls)==1 and fn['name']=='lookup_shipment' and json.loads(args)==dict(depot='maple-381',shipment=470119)
except (ValueError,TypeError):ok=False
save('tool',ok,stats,fn)
assert all(x['input']<262144 for x in rows)
print('long QA + tool',sum(r['ok'] for r in rows),'/',len(rows),flush=True)
