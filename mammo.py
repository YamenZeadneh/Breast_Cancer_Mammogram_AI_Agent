import os, sys, csv, tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

root = Path(__file__).resolve().parent

sys.path.insert(0,str(root/'python files'))
os.chdir(root)
sys.dont_write_bytecode=True
pool=ThreadPoolExecutor(1)
chat_pool=ThreadPoolExecutor(1)
out=root/'processed Dataset'
with (out/'cv_input.csv').open(encoding='utf-8-sig') as f:
    rows={r['ID']:r for r in csv.DictReader(f)}

import subprocess,json,tempfile
import mammo_inputs as inputs
os.environ['MAMMO_DEVICE']='cpu'
if '--score' in sys.argv and sys.argv[2]=='signals':
    print(json.dumps(inputs.signals(sys.argv[3:])))
    sys.exit(0)
if __name__=='__main__' and '--score' in sys.argv:
    import predict_breast
    print(json.dumps([float(x) for x in predict_breast.score(sys.argv[3:],profile=sys.argv[2])]))
    sys.exit(0)

def predict(files,profile):
    cmd=[str(Path(sys.executable).with_name('python.exe')),str(Path(__file__).resolve()),'--score',profile,*map(str,files)]
    proc=subprocess.run(cmd,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        raise RuntimeError('Could not run the model. Check the image format and try again.')
    return json.loads(proc.stdout.splitlines()[-1])

import mammo_report as reports, local_review as local
from tkinter import messagebox

def compare(paths,side):
    with tempfile.TemporaryDirectory(dir=root,prefix='.mammo-work-') as tmp:
        prepared,notes=inputs.prepare(paths,side,Path(tmp))
        checks=notes+reports.inspect_inputs(prepared)
        scores={name:predict(prepared,name.lower()) for name in ('Hybrid','Blend')}
        return scores,[inputs.projection(p) for p in paths],predict(prepared,'signals')
def export_pdf():
    if not current:return
    try:
        folder=root/'Reports'
        folder.mkdir(exist_ok=True)
        target=folder/reports.datetime.now().strftime('Mammo-%Y%m%d-%H%M%S-%f.pdf')
        reports.pdf(target,*current)
        messagebox.showinfo('PDF saved',f'Saved locally without images:\n{target}')
    except Exception as exc:
        messagebox.showerror('Export failed',str(exc))

navy='#11263a'
teal='#08766f'
paper='#eef3f6'
app=tk.Tk()
app.title('Mammo | DeepSeek R1 7B')
app.geometry('1140x760')
app.minsize(850,630)
app.configure(bg=paper)
def label(parent,text,size=12,color=navy,bold=False,**kw):
    w=tk.Label(parent,text=text,font=('Segoe UI',size,'bold' if bold else 'normal'),
               bg=parent['bg'],fg=color,**kw)
    w.pack(fill='x',pady=2)
    return w
def button(parent,title,action,bg=teal):
    w=tk.Button(parent,text=title,command=action,bg=bg,fg='white',activebackground='#185268',
                activeforeground='white',font=('Segoe UI',12,'bold'),relief='flat',cursor='hand2',pady=6)
    w.pack(fill='x',pady=3)
    return w
bar=tk.Frame(app,bg=navy,padx=24,pady=10)
bar.pack(fill='x')
label(bar,'MAMMO   /   RESEARCH',15,'#79e0cd',True).pack(side='left')
label(bar,'Mammogram analysis',17,'white',True).pack(side='right')
new=button(bar,'New exam',lambda:clear_case(),'#405b70')
new.pack(side='right',padx=20)
label(app,'For research only   •   Not a final diagnosis',11).pack(side='bottom',pady=10)
side=tk.Frame(app,bg='white',padx=20,pady=10,width=372)
side.pack(side='right',fill='y',padx=(0,18),pady=(18,0))
side.pack_propagate(False)
panel=tk.Frame(app,bg='#091521')
panel.pack(fill='both',expand=True,padx=18,pady=(18,0))
status=tk.Frame(panel,bg=panel['bg'])
status.pack(fill='x',padx=12,pady=8)

caption=label(status,'',12,'white',True)
label(status,'Images are processed locally and never displayed here.',10,'#a7c7d8',wraplength=360)
label(side,'Exam details',15,navy,True,anchor='w')
fields=tk.Frame(side,bg='white')
fields.pack(fill='x')
def field(title,width):
    group=tk.Frame(fields,bg='white')
    group.pack(side='right',expand=True,fill='x',padx=3)
    label(group,title,10,navy,True,anchor='w')
    value=tk.StringVar()
    box=tk.Entry(group,textvariable=value,width=width,font=('Segoe UI',13),justify='left',bg=paper,relief='flat')
    box.pack(fill='x',ipady=2)
    value.trace_add('write',lambda *_:reset())
    return box,value

age,years_var=field('Age in years (optional)',9)
laterality=tk.StringVar()
side_text=label(side,'Side: automatic',11,teal,True,anchor='w')
error=label(side,'',10,'#ac4831',wraplength=330)
tk.Frame(side,bg=paper,height=2).pack(fill='x')
label(side,'Mammograms',14,navy,True,anchor='w')
pick=button(side,'Open DICOM or PNG',lambda:browse())
label(side,'1 or 2 DICOM mammograms or processed PNGs',9)
label(side,'Optional research dataset image ID',10,teal,anchor='w')
lookup=tk.Frame(side,bg='white')
lookup.pack(fill='x')
show=button(lookup,'Load views',lambda:select(),navy)
show.pack(side='right',padx=5)
entry=tk.Entry(lookup,font=('Segoe UI',13),width=10,justify='center',bg=paper,relief='flat')
entry.pack(side='left',expand=True,fill='x',ipady=2)
number=tk.StringVar()
entry.configure(textvariable=number)
files=[]
busy=False
def valid():

    years=age.get().strip()

    if years and not (years.isdecimal() and len(years)<=3 and 1<=int(years)<=120):
        error.config(text='Enter an age from 1 to 120 or leave it blank.')
        return
    error.config(text='')
    return True
def reset(*args):
    global generation
    generation+=1
    history.clear()
    current.clear()
    question.delete(0,'end')
    transcript.config(state='normal')
    transcript.delete('1.0','end')
    transcript.config(state='disabled')
    send.config(state='normal')
    draft.config(state='disabled')
    if files:tabs.select(report)
    connection.config(text='Ask a question without uploading files.')
    export.config(state='disabled')
    display([])
    error.config(text='')
    if not files:
        caption.config(text='DeepSeek R1 7B')
        laterality.set('')
        side_text.config(text='Side: automatic')
    result.config(text='Ready to analyze' if files else 'Waiting for files',fg=teal)
    details.config(text='')
    run.config(state='normal' if files else 'disabled')
def load(paths,title):
    global files
    files=[]
    reset()
    try:
        if not 1<=len(paths)<=2 or len(set(paths))!=len(paths):raise ValueError
        for path in paths:
            with path.open('rb') as stream:
                if stream.read(8)!=b'\x89PNG\r\n\x1a\n':
                    inputs.header(path)
                    continue
            with Image.open(path) as img:
                if img.format!='PNG' or img.mode not in ('I;16','I'):raise ValueError
                img.verify()
        laterality.set(inputs.detect(paths))
        side_text.config(text='Side: '+{'R':'Right','L':'Left','':'Unknown'}[laterality.get()])
        files=list(paths)
        caption.config(text=f"{len(files)} {'file' if len(files)==1 else 'files'} selected")
        reset()
    except (OSError,ValueError,SyntaxError,Image.DecompressionBombError) as exc:
        result.config(text='Could not open images',fg='#ac4831')
        details.config(text=str(exc) if isinstance(exc,ValueError) and str(exc) else 'Choose 1 or 2 MG DICOM files or 16-bit PNGs.')
def select(event=None):
    if busy:return
    if not valid():return
    key=entry.get().strip()
    r=rows.get(str(int(key))) if key.isdecimal() and len(key)<10 else None
    if not r:
        load([],'')
        result.config(text='Image ID not found')
        details.config(text='Try image 12.')
        return
    group=[out/t['processed_image'] for t in rows.values() if t['patient_id']==r['patient_id'] and t['laterality']==r['laterality']]
    load(group,'Right breast' if r['laterality']=='R' else 'Left breast')
def browse():
    if not valid():return
    chosen=filedialog.askopenfilenames(initialdir=root/'test',filetypes=[('DICOM','*.dcm *.dicom'),('Processed PNG','*.png'),('All files','*')])
    if chosen:
        entry.delete(0,'end')
        paths=[Path(p) for p in chosen]
        load(paths,'Local files')
entry.bind('<Return>',select)

def analyze():
    global busy
    if busy or not files or not valid():return
    reset()
    send.config(state='disabled')
    busy=True
    for w in controls:w.config(state='disabled')
    result.config(text='Analyzing images…',fg=teal)
    details.config(text='Preparing your report...')
    progress.start()
    future=pool.submit(compare,tuple(files),laterality.get())
    def finish():
        global busy
        if not future.done():
            app.after(120,finish)
            return
        busy=False
        progress.stop()
        for w in controls:w.config(state='normal')
        progress.configure(value=0)
        try:
            scores,views,signals=future.result()
            parts=reports.sections({'R':'Right','L':'Left','':'Unknown'}[laterality.get()],age.get().strip(),scores,views,signals)
            heading='Preliminary mammography review'
            result.config(text=heading,fg=navy)
            details.config(text='Research only. Requires radiologist review.')
            if all(p.resolve().parent==root/'test' and p.stem.startswith('case_') and p.stem[5:].isdigit() for p in files):
                parts[0][1].insert(0,'Test case: '+', '.join(p.stem for p in files))

            display(parts)
            current.extend([heading,parts])
            export.config(state='normal')
            consult(False)
        except Exception as exc:
            send.config(state='normal')
            result.config(text='Analysis failed',fg='#ac4831')
            details.config(text=str(exc)[:95])
    finish()
run=button(side,'Analyze images',analyze)
controls=[show,pick,entry,run,new,age]
progress=ttk.Progressbar(side,mode='indeterminate',length=240)
progress.pack(fill='x',pady=2)
label(side,'',10,teal)
tabs=ttk.Notebook(panel)
tabs.pack(fill='both',expand=True,padx=12,pady=(0,12))
report=tk.Frame(tabs,bg='white',pady=3)
tabs.add(report,text='  Exam report  ')
chat=tk.Frame(tabs,bg='white',padx=12,pady=5)
tabs.insert(0,chat,text='  Ask DeepSeek  ')
result=label(report,'',12,teal,True)
details=label(report,'',11,wraplength=430)
current=[]
export=button(report,'Save PDF report',export_pdf,navy)
export.pack(side='bottom',padx=12)
from tkinter.scrolledtext import ScrolledText
body=ScrolledText(report,wrap='word',font=('Segoe UI',10),fg=navy,relief='flat',padx=14,height=4,width=24)
body.pack(fill='both',expand=True)
body.tag_configure('section',foreground=teal,font=('Segoe UI',11,'bold'),spacing1=8,spacing3=3)
def display(parts):
    body.config(state='normal')
    body.delete('1.0','end')
    for title,lines in parts or [('Analysis report',['Choose one or two files. Breast side is detected automatically.','Review the findings and impression, then save the report.'])]:
        body.insert('end',title+'\n','section')
        body.insert('end','\n'.join(lines)+'\n')
    body.yview_moveto(0)
    body.config(state='disabled')
generation=0
history=[]
connection=label(chat,'',10,teal,True,wraplength=370)
draft=button(chat,'Connect and draft impression',lambda:consult(False),navy)
composer=tk.Frame(chat,bg='white')
composer.pack(side='bottom',fill='x')
question=tk.Entry(composer,font=('Segoe UI',12),bg=paper,relief='flat',width=12)
question.pack(side='left',expand=True,fill='x',ipady=7)
send=button(composer,'Send',lambda:consult(True))
send.pack(side='right',padx=4)
question.bind('<Return>',lambda event:consult(True))
label(chat,'Local session only. Verify all replies against the original study.',9,wraplength=360).pack(side='bottom')
transcript=ScrolledText(chat,wrap='word',font=('Segoe UI',11),fg=navy,bg=paper,relief='flat',padx=10,pady=8,height=3,width=20)
transcript.pack(fill='both',expand=True)
transcript.tag_configure('speaker',foreground=teal,font=('Segoe UI',10,'bold'))
def append_turn(who,text):
    transcript.config(state='normal')
    transcript.insert('end',who+'\n','speaker')
    transcript.insert('end',text+'\n\n')
    transcript.see('end')
    transcript.config(state='disabled')

def consult(is_chat):
    if busy or (not current and not is_chat) or (is_chat and str(send['state'])=='disabled'):return
    q=question.get().strip() if is_chat else None
    if is_chat and not q:return
    token=generation
    send.config(state='disabled')
    draft.config(state='disabled')
    connection.config(text='Waiting for local DeepSeek...')
    if not q:details.config(text='Checking local DeepSeek availability...')
    summary=local.context(current[1]) if current else 'No exam loaded. Answer general questions only. Do not infer patient findings.'
    future=chat_pool.submit(local.answer,summary,list(history),q)
    def complete():
        if token!=generation:return
        if not future.done():
            app.after(100,complete)
            return
        send.config(state='normal')
        draft.config(state='normal' if current else 'disabled')
        try:
            reply=future.result()
        except Exception as exc:
            connection.config(text=str(exc) if isinstance(exc,local.Offline) else 'Local DeepSeek unavailable. Check the server and retry.')
            if not q:details.config(text='Local report only. DeepSeek unavailable.')
            return
        connection.config(text='DeepSeek R1 7B  /  Local session',fg=teal)
        if q:
            append_turn('Physician',q)
            if question.get().strip()==q:question.delete(0,'end')
            history.extend([dict(role='user',content=q),dict(role='assistant',content=reply)])
        else:
            parts=current[1]
            parts[:]=[p for p in parts if p[0]!='DeepSeek draft for review']
            parts.insert(1,('DeepSeek draft for review',[reply]))
            details.config(text='Draft for verification by a radiologist.')
            display(parts)
            history[:]=[dict(role='user',content='Summarize this exam.'),dict(role='assistant',content=reply)]
        append_turn('DeepSeek  /  Unverified draft',reply)
        tabs.select(chat)
        question.focus_set()
    complete()

def invalidate(*args):
    files.clear()
    reset()
def clear_case():
    number.set('')

    years_var.set('')
    laterality.set('')
    tabs.select(chat)
    question.focus_set()
    token=generation
    connection.config(text='Checking local DeepSeek...')
    check=chat_pool.submit(local.model)
    def status_check():
        if token!=generation or history or str(send['state'])=='disabled':return
        if not check.done():
            app.after(100,status_check)
            return
        if check.exception():
            connection.config(text='DeepSeek R1 7B is offline. Retry by sending a message.',fg='#ac4831')
        else:
            connection.config(text='DeepSeek is ready. Ask a question without uploading files.',fg=teal)
    status_check()
number.trace_add('write',invalidate)
clear_case()
if '--offline-test' in sys.argv:
    import time
    limit=time.monotonic()+9
    while 'Checking' in connection['text'] and time.monotonic()<limit:app.update()
    app.update()
    print(tabs.select(),connection['text'],flush=True)
    assert tabs.select()==str(chat) and send.winfo_ismapped() and question.winfo_ismapped() and 'offline' in connection['text']
    app.destroy()
elif '--chat-test' in sys.argv:
    import time
    current.extend(['Test',[('Examination',['Test case: case_08','Right breast   /   Age 55']),('Impression',['Indeterminate.'])]])
    def wait_reply():
        limit=time.monotonic()+240
        while str(draft['state'])=='disabled' and time.monotonic()<limit:app.update()
    consult(False)
    wait_reply()
    assert len(history)==2,connection['text']
    print(history[-1]['content'],flush=True)
    question.insert(0,'Which side?')
    send.invoke()
    wait_reply()
    assert len(history)==4 and history[-1]['content'] in transcript.get('1.0','end')
    print(history[-1]['content'],flush=True)
    new.invoke()
    assert not history and not current and not transcript.get('1.0','end').strip()
    print('Chat and reset passed')
    app.destroy()
elif '--test' in sys.argv:
    tabs.select(report)
    app.geometry('880x650')
    app.update()
    for w in (age,pick,entry,show,run,result,details,new):
        assert w.winfo_ismapped() and w.winfo_rooty()+w.winfo_height()<=app.winfo_rooty()+app.winfo_height(), w
    years_var.set('150')
    number.set('12')
    show.invoke()
    assert error['text'] and not files
    years_var.set('')
    show.invoke()
    app.update()
    assert len(files)==2 and caption['text']=='2 files selected'
    assert not any(isinstance(w,tk.Canvas) for w in panel.winfo_children())
    if '--dicom' in sys.argv:
        filedialog.askopenfilenames=lambda **kw: (str(root/'test/case_08.dcm'),)
        pick.invoke()
        assert laterality.get()=='R' or laterality.get()=='L'
        assert files
    run.invoke()
    while busy:app.update()
    app.update()
    print(result['text'],details['text'],current,flush=True)
    assert current and export['state']=='normal'
    assert not any(x in str(current) for x in ('Hybrid','Blend','Threshold','Map peak','Score','pixels'))
    if '--dicom' in sys.argv:assert 'case_08' in str(current) and 'MLO' in str(current) and 'calcifications' in str(current)
    if '--live' in sys.argv:
        import time
        def wait_chat():
            end=time.monotonic()+250
            while str(send['state'])=='disabled' and time.monotonic()<end:
                app.update()
                time.sleep(.04)
        wait_chat()
        assert history,connection['text']
        print(history[-1]['content'],flush=True)
        question.insert(0,'ما الجهة التي تم فحصها؟ أجب بالعربية بكلمتين فقط.')
        send.invoke()
        wait_chat()
        assert len(history)==4,connection['text']
        print(history[-1]['content'],flush=True)
    reports.pdf(root/'mammo_test_output.pdf',*current)
    new.invoke()
    assert not current and not files and export['state']=='disabled'
    pool.shutdown()
    app.destroy()
else:
    app.protocol('WM_DELETE_WINDOW',lambda: (local.stop(),app.destroy()))
    app.mainloop()
