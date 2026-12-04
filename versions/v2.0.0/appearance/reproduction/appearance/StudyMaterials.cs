using System;
using UnityEngine;
using UnityStandardAssets.Characters.FirstPerson;

public static class StudyMaterials {
    // renderer.materials instances preserve textures, normal maps, shading and authored alpha.
    public static void Apply(BaseFPSAgentController agent, SimObjPhysics target, float r, float g, float b) {
        int slots = 0;
        foreach (var renderer in target.GetComponentsInChildren<Renderer>(true)) {
            if (renderer.GetComponentInParent<SimObjPhysics>() != target) continue;
            if (!(renderer is MeshRenderer || renderer is SkinnedMeshRenderer)) continue;
            foreach (var material in renderer.materials) {
                if (!material.HasProperty("_Color")) continue;
                material.SetColor("_Color", new Color(r,g,b,material.GetColor("_Color").a));
                slots++;
            }
        }
        agent.actionFinished(slots > 0, slots, slots > 0 ? null : "No _Color material slots.");
    }
    public static void PhysicsSignature(BaseFPSAgentController agent) {
        var lines=new System.Collections.Generic.List<string>();
        var f=System.Globalization.CultureInfo.InvariantCulture;
        foreach (var c in UnityEngine.Object.FindObjectsOfType<Collider>()) {
            if(!c.enabled || c.GetComponentInParent<CharacterController>()!=null) continue;
            var tr=c.transform;
            string key="";
            for (var t=tr;t!=null;t=t.parent) key=t.name+"["+t.GetSiblingIndex()+"]/"+key;
            var a=tr.localToWorldMatrix;
            string row=key+"|"+c.GetType().Name+"|"+c.isTrigger+"|"+tr.gameObject.layer;
            for(int k=0;k<16;k++) row+="|"+a[k].ToString("F5",f);
            var b=c.bounds;
            for(int k=0;k<3;k++) row+="|"+b.center[k].ToString("F5",f)+"|"+b.size[k].ToString("F5",f);
            var mesh=c as MeshCollider;
            if(mesh!=null && mesh.sharedMesh!=null) row+="|"+mesh.sharedMesh.name+"|"+mesh.sharedMesh.vertexCount+"|"+mesh.convex;
            lines.Add(row);
        }
        lines.Sort(StringComparer.Ordinal);
        byte[] utf=System.Text.Encoding.UTF8.GetBytes(string.Join("\n",lines.ToArray()));
        using (var sha=System.Security.Cryptography.SHA256.Create()) {
            agent.actionFinished(true,lines.Count.ToString()+"|"+BitConverter.ToString(sha.ComputeHash(utf)).Replace("-","").ToLowerInvariant());
        }
    }
#if STUDY_AUDIT
    // Diagnostic-only action. Each primitive below is the same native LoCoBot method
    // invoked by a separate action request. Fixed-layout physics is explicitly off.
    public static void CardinalSweep(LocobotFPSAgentController agent, Vector3[] centers) {
        var rows=new System.Collections.Generic.List<float>();
        var turn=new ServerAction { degrees=90f };
        foreach (var center in centers) {
            for (int h=0; h<4; h++) {
                for(int action=0; action<4; action++) {
                    agent.agentState=AgentState.Processing;
                    agent.Teleport(position:center,rotation:new Vector3(0,h*90,0),horizon:0);
                    if (!agent.lastActionSuccess) throw new InvalidOperationException("Audit teleport failed");
                    agent.agentState=AgentState.Processing;
                    if(action==0) agent.MoveAhead(0.25f);
                    else if(action==1) agent.MoveBack(0.25f);
                    else if(action==2) agent.RotateLeft(turn);
                    else agent.RotateRight(turn);
                    var v=agent.transform.position;
                    rows.Add(v.x); rows.Add(v.y); rows.Add(v.z); rows.Add(agent.transform.rotation.eulerAngles.y);
                }
            }
        }
        agent.agentState=AgentState.Processing;
        agent.actionFinished(true,rows.ToArray());
    }
#endif
}

