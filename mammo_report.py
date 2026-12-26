from datetime import datetime
from pathlib import Path
import math,sys,hashlib
from PIL import Image

def inspect_inputs(paths):
    checks=[]
    seen=set()
    for i,path in enumerate(paths,1):
        with Image.open(path) as im:
            if im.format!='PNG' or im.mode not in ('I;16','I'):
                raise ValueError('Expected a processed 16-bit grayscale PNG.')
            lo,hi=im.getextrema()
            if lo==hi:
                raise ValueError(f'File {i} has uniform pixels. Choose another file.')
            key=(im.size, hashlib.sha256(im.tobytes()).digest())
            if key in seen:
                raise ValueError('Duplicate views. Choose distinct images.')
            seen.add(key)
            checks.append(f'File {i}   /   {im.width} x {im.height} px   /   Pixel range {lo} to {hi}')
    return checks

def sections(side,age,scores,views,signals):
    if not all(math.isfinite(x) for pair in scores.values() for x in pair):
        raise ValueError('The examination could not be assessed.')
    positive=[score>=cut for score,cut in scores.values()]
    if all(positive):
        impression='The automated review flagged possible malignancy. This finding requires radiologist confirmation.'
    elif any(positive):
        impression='Indeterminate. The automated assessments disagree on whether the images suggest malignancy.'
    else:
        impression='The automated review did not flag malignancy. This does not exclude cancer.'
    findings=[]
    for i,(view,signals_here) in enumerate(zip(views,signals),1):
        name={'CC':'Craniocaudal (CC)','MLO':'Mediolateral oblique (MLO)'}.get(view,f'View {i} (projection unknown)')
        items=[]
        if 'Mass' in signals_here:items.append('a mass')
        if 'Calcification' in signals_here:items.append('calcifications')
        phrase='Possible '+' and '.join(items)+'.' if items else 'No mass or calcifications flagged.'
        findings.append(f'{name}: {phrase}')
    exam=(side+' breast' if side!='Unknown' else 'Side unknown')+'   /   '+('Single view' if len(views)==1 else 'Two views')
    if age:exam+=f'   /   Age {int(age)}'
    return [('Examination',[exam,'No prior examinations were compared.']),
            ('Findings by view',findings),
            ('Impression',[impression]),
            ('Limitations',['Only the submitted views were assessed. Breast density, lesion location, size and histologic type were not established.']),
            ('Radiologist review',['Review the original mammograms and available prior studies. No BI-RADS category or management recommendation has been assigned.'])]
def pdf(path,heading,parts):
    sys.path.insert(0,str(Path(__file__).resolve().parent/'.mammo_lib'))
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.utils import simpleSplit
    from io import BytesIO
    buf=BytesIO()
    c=Canvas(buf,pagesize=(595,842))
    c.setTitle('Mammo | Research report')
    def line(x,y,text,size,color,bold=False):
        c.setFillColorRGB(*color)
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
        c.drawString(x,y,text)
    navy=(.06,.15,.23)
    teal=(.025,.42,.39)
    c.setFillColorRGB(*navy)
    c.rect(0,721,595,121,fill=1,stroke=0)
    line(42,801,'MAMMO    /    PRELIMINARY REVIEW',11,(.48,.9,.82),True)
    line(42,755,heading,22,(1,1,1),True)
    y=682
    def footer():
        line(42,30,'RESEARCH ONLY    /    NOT A FINAL DIAGNOSIS',9,teal,True)
        line(515,30,f'Page {c.getPageNumber()}',9,teal)
    for title,lines in parts:
        wrapped=[simpleSplit(item,'Helvetica',11,506) for item in lines]
        needed=24+sum(17*len(t)+4 for t in wrapped)
        if y-min(needed,620)<54:
            footer()
            c.showPage()
            line(42,798,'MAMMO    /    PRELIMINARY REVIEW',11,teal,True)
            y=755
        line(42,y,title,14,teal,True)
        y-=24
        for item in wrapped:
            for text in item:
                if y<56:
                    footer()
                    c.showPage()
                    line(42,798,title+' (continued)',14,teal,True)
                    y=765
                line(42,y,text,11,navy)
                y-=17
            y-=4
        y-=17
    footer()
    c.save()
    Path(path).write_bytes(buf.getvalue())
