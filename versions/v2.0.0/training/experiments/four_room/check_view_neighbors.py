"""Review every one-cardinal-step neighboring image at the goal heading."""
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from build_catalog import ASSETS, PROJECT, REVIEW, FrozenResNet50, sha256


def main():
    torch.set_num_threads(4)
    vision=FrozenResNet50(PROJECT/"assets/vision/candidate_keras_v02_notop.h5")
    catalog_file=ASSETS/"catalog.json"
    catalog=json.loads(catalog_file.read_bytes())
    results={}
    for name, room in catalog["rooms"].items():
        from pathlib import Path
        rgb=np.load(Path(room["anchors"])/(name+".rgb.npy"),mmap_mode="r")
        ids=np.array(room["goal_pose_indices"])
        with np.load(room["cardinal"]) as f:
            neighbor_cells=f["transitions"][:,0].reshape(-1,4)//4
        centers=torch.nn.functional.normalize(vision(rgb[ids]))
        neighbors=[]
        for j,i in enumerate(ids):
            cells=sorted(set(neighbor_cells[i//24])-{i//24})
            if not cells:
                raise ValueError(f"{name} goal {i} lacks a reachable adjacent position")
            neighbors.append([int(c*24+i%24) for c in cells])
        sheet=Image.new("RGB",(5*180,30+(1+max(map(len,neighbors)))*202),"#f4f1e7")
        draw=ImageDraw.Draw(sheet)
        draw.text((5,7),name+" | Reference first; distinct reachable positions one grid move away, same heading.",fill="black")
        checks=[]
        for j,ids_j in enumerate(neighbors):
            for row,k in enumerate([ids[j],*ids_j]):
                x,y=j*180,30+202*row
                sheet.paste(Image.fromarray(rgb[k]).resize((180,180)),(x,y))
                draw.text((x+3,y+182),f'{room["labels"][j]} | {k}',fill="black")
            features=torch.nn.functional.normalize(vision(rgb[ids_j]))
            similarity=(features@centers.T).numpy()
            checks.append(dict(goal=int(ids[j]),neighbors=ids_j,
                               own_cosine=similarity[:,j].tolist(),
                               nearest_goal_slot=similarity.argmax(1).tolist(),
                               own_nearest_count=int((similarity.argmax(1)==j).sum())))
        sheet.save(REVIEW/(name+"-translations.jpg"),quality=92)
        results[name]=checks
    (REVIEW/"translations.json").write_text(json.dumps(dict(catalog_sha256=sha256(catalog_file),rooms=results),
                                                      indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
