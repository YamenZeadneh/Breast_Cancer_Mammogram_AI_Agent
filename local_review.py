"""Local-only, OpenAI-compatible DeepSeek adapter. No proxy, redirects or remote fallback."""
import http.client,json,re,os

class Offline(Exception):pass

import atexit,subprocess,socket,secrets,time,threading
from pathlib import Path
BASE=Path(__file__).resolve().parent/'.local-ai'
NAME='DeepSeek-R1-Distill-Qwen-7B'
_lock=threading.Lock()
_key=secrets.token_hex(32)
_proc=None
_port=None
_closed=False

def stop():
    global _closed
    _closed=True
    if _proc and _proc.poll() is None:
        _proc.terminate()
        try:_proc.wait(timeout=4)
        except subprocess.TimeoutExpired:_proc.kill()

atexit.register(stop)

def start():
    global _proc,_port
    with _lock:
        if _closed:raise Offline('Session closed.')
        if _proc and _proc.poll() is None:return
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            _port=sock.getsockname()[1]
        weights=BASE/'r1.gguf'
        if not weights.exists() or weights.stat().st_size!=4683073504:
            raise Offline('Local weights missing or incomplete.')
        env=dict(os.environ,TEMP=str(BASE),TMP=str(BASE),HF_HOME=str(BASE/'cache'),LLAMA_CACHE=str(BASE/'cache'))
        _proc=subprocess.Popen([str(BASE/'runtime/llama-server.exe'),'-m',str(weights),
            '--host','127.0.0.1','--port',str(_port),'--api-key',_key,'--alias',NAME,
            '--offline','--no-webui','--log-disable','--reasoning-budget','0','--reasoning-format','deepseek',
            '-c','4096','-np','1','-t','4','-ngl','0'],cwd=BASE,env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for _ in range(240):
            if _closed or _proc.poll() is not None:raise Offline('Local AI stopped during startup.')
            try:
                if any(r.get('id')==NAME for r in request('models')['data']):return
            except (OSError,Offline,ValueError):pass
            time.sleep(.25)
        _proc.terminate()
        raise Offline('Local AI took too long to load.')

def request(path,payload=None):
    port=_port
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=240 if payload else 3)
    try:
        conn.request('POST' if payload else 'GET','/v1/'+path,
                     json.dumps(payload).encode() if payload else None,{'Content-Type':'application/json','Authorization':'Bearer '+_key})
        response=conn.getresponse()
        if response.status!=200:raise Offline('Local server unavailable. Check its configuration.')
        return json.loads(response.read(1000000))
    finally:conn.close()

def model():
    start()
    return NAME

def context(parts):
    lines=[]
    for title,items in parts:
        if title in ('Examination','Findings by view','Impression','Limitations'):
            lines.extend(x.split('   /   Age')[0] for x in items if not x.startswith('Test case:'))
    return '\n'.join(lines)

def answer(summary,history,question=None):
    name=model()
    prompt=('Assist a radiologist with a preliminary research review. You have only the text below, no images. '
            'Preserve the supplied impression, uncertainty, side and view. Never invent findings, measurements, '
            'risk, BI-RADS, diagnosis or treatment. Say when information is unavailable. No technical details. '
            'Use plain text. Respond in the language of the question.\n'+summary)
    arabic=bool(question and re.search(r'[\u0600-\u06ff]',question))
    if arabic:
        summary=summary.replace('Right breast','الثدي الأيمن').replace('Left breast','الثدي الأيسر')
        prompt=('أنت مساعد لطبيب الأشعة. أجب بالعربية الفصحى المختصرة فقط، دون حروف صينية. '
                'استخدم نص الفحص فقط، ولا تضف تشخيصا أو قياسات أو علاجا. حافظ على عدم اليقين. '
                'إذا لم تتوفر الإجابة فقل ذلك. المصطلحات: Right breast = الثدي الأيمن، Left breast = الثدي الأيسر، '
                'possible calcifications = تكلسات محتملة، possible mass = كتلة محتملة.\n'+summary)
    messages=[{'role':'system','content':prompt}]
    if question:
        if arabic and len(history)==2 and history[0]['content']=='Summarize this exam.':history=[]
        if len(question)>1000:raise Offline('Please shorten your question.')
        recent=[]
        for turn in reversed(history[-8:]):
            if sum(len(x['content']) for x in recent)+len(turn['content'])>2000:break
            recent.insert(0,turn)
        if recent and recent[0]['role']=='assistant':recent.pop(0)
        messages.extend(recent)
    messages.append({'role':'user','content':question or 'Draft a concise English impression for physician review. Two sentences maximum. No heading.'})
    result=request('chat/completions',dict(model=name,messages=messages,stream=False,temperature=0.1,max_tokens=512))
    choice=result['choices'][0]
    text=choice['message']['content'].split('</think>')[-1].strip()
    if re.search(r'[㐀-鿿]',text) or (arabic and not re.search(r'[\u0600-\u06ff]',text)):
        raise Offline('Language mismatch. Please rephrase your question.')
    if choice.get('finish_reason')!='stop' or not text or '<think>' in text or len(text)>(5000 if question else 550):
        raise Offline('Incomplete local response. Please retry.')
    return text

def review_training(metrics):
    """Read-only advisory step. Never pass test scores, labels, or source paths."""
    fields=('epoch','train_loss','validation_loss','validation_accuracy')
    epochs=[{k:float(row[k]) for k in fields} for row in metrics['selection_history']]
    if not epochs:
        raise ValueError('Missing validation history')
    data=dict(epochs=epochs,selected_epoch=int(metrics['best_epoch']))
    messages=[
        dict(role='system',content='Review a computer vision training run. Use only supplied training and validation data. Never infer test performance, patient findings or clinical suitability. Do not output commands.'),
        dict(role='user',content='Summarize convergence, signs of overfitting and one next validation experiment in English. Cite observed epochs. Under 150 words.\n'+json.dumps(data,allow_nan=False))]
    name=model()
    result=request('chat/completions',dict(model=name,messages=messages,stream=False,temperature=0.1,max_tokens=512))
    choice=result['choices'][0]
    text=choice['message']['content'].split('</think>')[-1].strip()
    if choice.get('finish_reason')!='stop' or not text or '<think>' in text:
        raise Offline('No complete review.')
    return name,text
