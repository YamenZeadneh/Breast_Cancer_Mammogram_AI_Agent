"""Local mammography input and research localization. No image rendering."""
import csv,json,math
from pathlib import Path
import numpy as np
import pydicom
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'processed Dataset'

def header(path):
    try:
        ds=pydicom.dcmread(path,stop_before_pixels=True,force=True)
        if ds.get('Modality')!='MG' or not ds.get('SOPClassUID'):
            raise ValueError
        if int(ds.get('NumberOfFrames',1))!=1 or ds.get('SamplesPerPixel')!=1 or ds.get('PhotometricInterpretation') not in ('MONOCHROME1','MONOCHROME2'):
            raise ValueError
        if not 0<ds.Rows*ds.Columns<=100000000:raise ValueError
        return ds
    except Exception:
        raise ValueError('Use a single-frame grayscale mammography DICOM (MG).') from None

import re

def dicom_info(ds):
    sides={str(ds.get(tag)).strip().upper() for tag in ('ImageLaterality','Laterality') if ds.get(tag)}
    patient=str(ds.get('PatientID',''))
    study=str(ds.get('StudyInstanceUID',''))
    view=str(ds.get('ViewPosition','')).strip().upper()
    # CBIS-DDSM uses view-specific identifiers even for one patient.
    match=re.fullmatch(r'(?:(?:Calc|Mass)-(?:Training|Test)_)?(P_[0-9]{5})_(LEFT|RIGHT)_(CC|MLO)(?:\.dcm)?',patient,re.I)
    if match:
        patient=match[1].upper()
        study=''
        sides.add(match[2][0].upper())
        view=view or match[3].upper()
    if len(sides)>1 or sides-{'L','R'}:
        raise ValueError('Conflicting or unsupported DICOM laterality.')
    return next(iter(sides),''),patient,study,view

def detect(paths):
    sides=[]
    for p in paths:
        with p.open('rb') as stream:png=stream.read(8)==b'\x89PNG\r\n\x1a\n'
        if png:
            match=re.fullmatch(r'([LR])-(CC|MLO)',p.parent.name) if p.resolve().is_relative_to(OUT) else None
            sides.append(match[1] if match else '')
        else:
            sides.append(dicom_info(header(p))[0])
    if len(set(sides))>1 or (len(paths)>1 and not all(sides)):
        raise ValueError('Sides differ or cannot be verified. Analyze each file separately.')
    return sides[0]

def prepare(paths,side,folder):
    import image_processing
    result=[]
    notes=[]
    patients=set()
    studies=set()
    views=set()
    for i,path in enumerate(paths,1):
        with path.open('rb') as f: png=f.read(8)==b'\x89PNG\r\n\x1a\n'
        if png:
            result.append(path)
            continue
        ds=header(path)
        detected,patient,study,view=dicom_info(ds)
        if detected!=side:raise ValueError('DICOM side changed. Reload files.')
        if patient:patients.add(patient)
        if study:studies.add(study)
        if len(patients)>1 or len(studies)>1:
            raise ValueError('Select views from one patient and study.')
        if len(paths)>1 and not patient and not study:
            raise ValueError('Cannot verify patient. Analyze each file separately.')
        if view in ('CC','MLO'):
            if view in views:raise ValueError('Select distinct views of one breast.')
            views.add(view)
        else:view='view unspecified'
        source={'L':'Left','R':'Right','':'side unknown'}[detected]
        notes.append(f'File {i}: DICOM MG, {view}, {ds.Columns} x {ds.Rows} px, {source}.')
        try:
            full=pydicom.dcmread(path,force=True)
            raw=full.pixel_array
            if raw.shape!=(ds.Rows,ds.Columns) or raw.min()==raw.max():raise ValueError
            # Same proportional downsampling and polarity as cbis_pipeline.prepare.
            pixels=raw.astype(np.float32)
            pad=ds.get('PixelPaddingValue')
            if pad is not None:
                a,b=sorted([pad,ds.get('PixelPaddingRangeLimit',pad)])
                pixels[(raw>=a)&(raw<=b)]=np.nan
                if not np.isfinite(pixels).any() or np.nanmin(pixels)==np.nanmax(pixels):raise ValueError
                pixels[np.isnan(pixels)]=np.nanmax(pixels) if ds.PhotometricInterpretation=='MONOCHROME1' else np.nanmin(pixels)
            image=Image.fromarray(pixels)
            image.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            x=np.asarray(image)
            if ds.PhotometricInterpretation=='MONOCHROME1':x=-x
            target=folder/f'view{i}.png'
            image_processing.prepare_image(x).save(target)
            result.append(target)
            del full,raw,pixels,image
        except Exception:
            raise ValueError(f'File {i}: unreadable DICOM pixels, unsupported compression or no contrast.') from None
    if notes and len(notes)!=len(paths):raise ValueError('Choose DICOM files or processed PNGs separately.')
    return result,notes

def location(x,y):
    return f"{['upper','middle','lower'][min(2,int(y*3))]} {['left','center','right'][min(2,int(x*3))]} (x {x:.0%}, y {y:.0%})"

def signals(paths):
    import torch, train_computer_vision as cv
    torch.set_num_threads(4)
    state=torch.load(cv.MODEL,map_location='cpu',weights_only=True)
    names=state['categories']
    net=cv.build_model(len(names))
    net.load_state_dict(state['state_dict'])
    net.eval()
    results=[]
    with torch.inference_mode():
        for path in paths:
            pixels,_,_=cv.read_png(path,state['image_size'])
            _,_,logits=net(torch.from_numpy(pixels).float().unsqueeze(0))
            results.append([name for name,v in zip(names,logits[0].sigmoid().tolist())
                            if v>=state['test_metrics']['threshold']])
    return results

def projection(path):
    with path.open('rb') as stream:
        if stream.read(8)!=b'\x89PNG\r\n\x1a\n':
            return dicom_info(header(path))[3]
    return path.parent.name.split('-')[-1] if path.resolve().is_relative_to(OUT) else ''
