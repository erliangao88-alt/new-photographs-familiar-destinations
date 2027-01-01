"""Place native RGB observations next to the unchanged reference and verify H.264."""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ['VUSFA_ROOT'])
OUT = Path(os.environ.get('VUSFA_MOVIE_OUTPUT', HERE.parent/'video_export'))
ROUTES = HERE/'routes'
FREEZE = json.loads((HERE/'freeze.json').read_bytes())
CAT = json.loads((ROOT/'experiments/four_room_single/assets/catalog.json').read_bytes())
FONTS = Path(os.getenv('WINDIR', 'C:/Windows'))/'Fonts'
FFMPEG = os.getenv('VUSFA_FFMPEG') or shutil.which('ffmpeg')
if not FFMPEG:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
HIDDEN = getattr(subprocess,'CREATE_NO_WINDOW',0)
WIDTH,HEIGHT,FPS=1024,704,4
ROOMS = [('Kitchen','厨房'),('Living room','客厅'),('Bedroom','卧室'),('Bathroom','浴室')]
LABELS = ('柜子','窗户正面','棕色木门','置物架','凳子','扶手椅','餐桌','阳台玻璃门',None,'电视',
          '放着笔记本电脑的床','白门','书桌','卧室窗户','高斗柜','浴缸与浴帘','金属架','立柱洗手盆','浴室小窗','白色壁架')
ACTIONS = ('向前  Forward','后退  Backward','左转  Left','右转  Right','主动停车  STOP')
BG,FG,ACC,MUTED,OK='#101b28','#f2f5f7','#58e1d0','#a9bccc','#9fea90'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')


@lru_cache(maxsize=32)
def font(size,bold):
    key='VUSFA_FONT_BOLD' if bold else 'VUSFA_FONT'
    return ImageFont.truetype(os.getenv(key,str(FONTS/('msyhbd.ttc' if bold else 'msyh.ttc'))),size)


def text(draw,xy,value,sz,color=FG,bold=False,limit=None):
    f=font(sz,bold)
    if limit:
        while draw.textlength(value,font=f)>limit and sz>11:
            sz-=1
            f=font(sz,bold)
        assert draw.textlength(value,font=f)<=limit
    draw.text(xy,value,fill=color,font=f)


def frame_base(goal, row):
    canvas=Image.new('RGB',(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(canvas)
    idx=row['goal_index']
    assert idx in FREEZE['evaluation_reference_indices'] and LABELS[idx]
    room,cn=ROOMS[idx//5]
    text(d,(42,20),f"G{idx:02d}    {cn} · {LABELS[idx]}",27,FG,True,475)
    text(d,(534,22),f"{room}   /   {row['goal_label']}",24,MUTED,True,448)
    d.line((42,74,982,74),fill='#33475c',width=2)
    text(d,(42,88),'机器人视角   /   Robot view',21,ACC,True)
    text(d,(534,88),'目标照片   /   Goal image',21,MUTED,True)
    canvas.paste(Image.fromarray(goal).resize((448,448),Image.Resampling.BICUBIC),(534,132))
    subtitle={'registered':'Actor · audit replay','supplemental':'Actor · extra trial',
              'mean_control':'Latent means · control','mean_supplemental':'Latent means · extra trial'}[row['source']]
    text(d,(42,662),f"VUSFA   /   Single frame   /   R2500   /   {subtitle}",17,MUTED,False,448)
    return canvas


def render(base, index, count, rgb, actions, distance, bearing):
    v=base.copy()
    v.paste(Image.fromarray(rgb).resize((448,448),Image.Resampling.BICUBIC),(42,132))
    d=ImageDraw.Draw(v)
    d.rectangle((42,597,981,601), fill='#33475c')
    if index:
        d.rectangle((42,597,42+round(939*index/count),601),fill=OK if index==count else ACC)
    text(d,(42,619),f"{index:03d} / {count:03d}",23,FG,True)
    caption=ACTIONS[actions[index-1]] if index else '起点  Start'
    text(d,(213,619),caption,23,OK if index==count else ACC,True,270)
    text(d,(534,619),f"起点 {distance[0]:.2f} m     当前 {distance[index]:.2f} m     Δ {bearing[index]:.0f}°",22,FG,False,450)
    text(d,(534,662),'Walkable distance · start / now   +   heading error',16,MUTED,False,448)
    return v


def encode(path,rgb,goal,actions,dist,bear,row):
    frames=len(rgb)+2*(FPS-1)
    base=frame_base(goal,row)
    args=[FFMPEG,'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s',f'{WIDTH}x{HEIGHT}','-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
          '-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with tempfile.TemporaryFile() as e:
        with subprocess.Popen(args,stdin=subprocess.PIPE,stderr=e,stdout=subprocess.DEVNULL,creationflags=HIDDEN) as p:
            try:
                for i,cam in enumerate(rgb):
                    frame=render(base,i,len(actions),cam,actions,dist,bear).tobytes()
                    repeat=FPS if i in (0,len(actions)) else 1
                    for _ in range(repeat):p.stdin.write(frame)
            finally:
                p.stdin.close()
            if p.wait():
                e.seek(0)
                raise RuntimeError(e.read().decode(errors='replace'))
    # Compare *every* decoded left and right tile to its native RGB frame at source resolution.
    maes=[]
    for x,originals in ((42,rgb),(534,[goal]*len(rgb))):
        args=[FFMPEG,'-nostdin','-loglevel','error','-xerror','-threads','1','-i',str(path),'-vf',
              f'crop=448:448:{x}:132,scale=224:224:flags=bicubic','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
        data=subprocess.run(args,check=True,stdout=subprocess.PIPE,creationflags=HIDDEN).stdout
        pred=np.frombuffer(data,dtype=np.uint8).reshape(-1,224,224,3)
        assert len(pred)==frames
        indices=[0]*(FPS-1)+list(range(len(rgb)))+[len(rgb)-1]*(FPS-1)
        scores=[float(np.abs(pred[i].astype(np.int16)-originals[j].astype(np.int16)).mean()) for i,j in enumerate(indices)]
        assert max(scores)<12,(path,max(scores))
        maes.append(round(max(scores),4))
    return dict(file_sha256=sha(path),bytes=path.stat().st_size, coded_frames=frames,duration_s=frames/FPS,
                fps=FPS,resolution=[WIDTH,HEIGHT],max_camera_mae=maes[0],max_reference_mae=maes[1])


def publish(meta):
    row=json.loads(meta.read_bytes())
    i,s,j=row['goal_index'],row['scene'],row['local_goal_index']
    rec=CAT['rooms'][s]
    assert CAT['room_order'][i//5]==s and i%5==j and rec['goal_pose_indices'][j]==row['goal_node']
    assert row['model_sha256']==FREEZE['model_sha256'] and row['checkpoint_round']==2500
    assert row['terminal']=='successful_STOP'
    assert row['goal_label']==rec['labels'][j]
    slug=f'{i:02d}-'+re.sub('[^a-z0-9]+','-',row['goal_label'].lower()).strip('-')
    p=meta.with_suffix('.npz')
    movie=OUT/'movies'/(slug+'.mp4')
    track=OUT/'tracking'/(slug+'.npz')
    ref=OUT/'reference'/(slug+'.png')
    receipt=HERE/'receipts'/(slug+'.json')
    route_hash=sha(p)
    if receipt.exists():
        old=json.loads(receipt.read_bytes())
        if old['route_sha256']==route_hash and old['encoder_sha256']==sha(__file__) and all(
            q.exists() and sha(q)==old[k] for q,k in [(movie,'file_sha256'),(track,'tracking_sha256'),(ref,'reference_sha256')]):
            return old
    with np.load(p,allow_pickle=False) as d:
        camera=d['rgb'];actions=d['actions'];dist=d['distance_m'];bearing=d['heading_error_deg']
        pos=d['poses']; goal=d['goal_pose'];pic=d['goal_rgb']
        assert len(camera)==len(actions)+1==len(pos)==len(dist)==len(bearing)
        assert 1<len(actions)<=500 and actions[-1]==4 and (actions[:-1]<4).all()
        assert np.array_equal(camera[-2],camera[-1]) and np.array_equal(pos[-2],pos[-1])
        assert dist[-1]<=1. and bearing[-1]<25. and dist[0]>1
        assert len({hashlib.sha256(x.tobytes()).hexdigest() for x in camera})>=4
        assert np.allclose(goal,rec['targets'][j]['pose'],rtol=0,atol=1.e-4)
        assert hashlib.sha256(pic.tobytes()).hexdigest()==rec['targets'][j]['rgb_sha256']
        Image.fromarray(pic).save(ref)
        np.savez_compressed(track,**{k:d[k] for k in ['poses','actions','distance_m','heading_error_deg','node_ids','goal_pose']})
        row.update(movie=movie.relative_to(OUT).as_posix(),tracking=track.relative_to(OUT).as_posix(),
                   reference=ref.relative_to(OUT).as_posix(),tracking_sha256=sha(track),reference_sha256=sha(ref),
                   route_sha256=route_hash,encoder_sha256=sha(__file__),start_pose=pos[0].tolist(),stop_pose=pos[-1].tolist(),
                   goal_pose=goal.tolist(),start_camera_sha256=hashlib.sha256(camera[0].tobytes()).hexdigest(),
                   stop_camera_sha256=hashlib.sha256(camera[-1].tobytes()).hexdigest(),target_camera_sha256=hashlib.sha256(pic.tobytes()).hexdigest(),
                   label_zh=LABELS[i],room_zh=ROOMS[i//5][1],room_en=ROOMS[i//5][0])
        row.update(encode(movie,camera,pic,actions,dist,bearing,row))
    write(receipt,row)
    print('verified',slug,row['duration_s'],row['max_camera_mae'],row['max_reference_mae'],flush=True)
    return row


def main():
    for p in [OUT/'reference',OUT/'movies',OUT/'tracking',OUT/'geometry',OUT/'recorder',HERE/'receipts']:
        p.mkdir(parents=True,exist_ok=True)
    rows=[publish(m) for m in sorted(ROUTES.glob('goal_*.json'))]
    write(OUT/'clips.json',rows)
    for scene,rec in CAT['rooms'].items():
        f=Path(rec['anchors'])/(scene+'.field.npz')
        assert sha(f)==rec['field_sha256']
        shutil.copyfile(f,OUT/'geometry'/f.name)
        table=np.load(ROOT/'experiments/four_room_single/assets'/(scene+'.distances.npy'))
        poses=np.load(Path(rec['anchors'])/(scene+'.poses.npy'))
        assert sha(Path(rec['anchors'])/(scene+'.poses.npy'))==rec['pose_sha256']
        local=[gid%5 for gid in FREEZE['evaluation_reference_indices'] if CAT['room_order'][gid//5]==scene]
        np.savez_compressed(OUT/'geometry'/(scene+'.starts.npz'),poses=poses,
                            goal_nodes=np.array(rec['goal_pose_indices'])[local],distances=table[:,local])
    for n in ('record.py','isolated_renderer.py','encode.py','search.py','freeze.json','supplemental_attempts.jsonl'):
        if (HERE/n).is_file():shutil.copyfile(HERE/n,OUT/'recorder'/n)
    with (OUT/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        names=['goal_index','scene','goal_label','label_zh','source','trial','start_distance_m','maximum_standard_distance_m','start_euclidean_m',
               'walked_m','steps','end_distance_m','end_heading_error_deg','seed','start_node','goal_node','movie','file_sha256']
        writer=csv.DictWriter(f,fieldnames=names,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    print('total',len(rows),flush=True)

if __name__=='__main__':
    main()
